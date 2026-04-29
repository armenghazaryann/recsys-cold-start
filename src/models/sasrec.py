import torch
import torch.nn as nn


class SASRec(nn.Module):
    """Self-Attentive Sequential Recommendation (Kang & McAuley, 2018)."""

    def __init__(self, num_items, hidden_dim=50, maxlen=50,
                 n_blocks=2, n_heads=1, dropout=0.2):
        super().__init__()
        self.num_items = num_items
        self.maxlen = maxlen
        self.hidden_dim = hidden_dim

        # 0 = padding token
        self.item_emb = nn.Embedding(num_items + 1, hidden_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(maxlen, hidden_dim)
        self.emb_dropout = nn.Dropout(dropout)

        self.attn_norms = nn.ModuleList()
        self.attn_layers = nn.ModuleList()
        self.ffn_norms = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()

        for _ in range(n_blocks):
            self.attn_norms.append(nn.LayerNorm(hidden_dim))
            self.attn_layers.append(
                nn.MultiheadAttention(
                    hidden_dim, n_heads, dropout=dropout, batch_first=True
                )
            )
            self.ffn_norms.append(nn.LayerNorm(hidden_dim))
            self.ffn_layers.append(
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.Dropout(dropout),
                )
            )

        self.final_norm = nn.LayerNorm(hidden_dim)

        # Pre-compute masks/positions as buffers (move with model, no recomputation)
        self.register_buffer(
            'causal_mask',
            torch.triu(torch.ones(maxlen, maxlen), diagonal=1).bool()
        )
        self.register_buffer('positions', torch.arange(maxlen))

    def forward(self, seq):
        """
        Args:
            seq: (batch, maxlen) 1-indexed item IDs, 0 = padding.
        Returns:
            (batch, maxlen, hidden_dim) hidden states.
        """
        x = self.item_emb(seq)
        x = x + self.pos_emb(self.positions)
        x = self.emb_dropout(x)

        pad_mask = (~(seq == 0)).unsqueeze(-1).float()

        x = x * pad_mask  # zero out padding embeddings

        for i in range(len(self.attn_layers)):
            # Self-attention with post-norm: x = LN(x + SA(x))
            attn_out, _ = self.attn_layers[i](
                x, x, x, attn_mask=self.causal_mask
            )
            x = self.attn_norms[i](x + attn_out)

            # FFN with post-norm: x = LN(x + FFN(x))
            x = self.ffn_norms[i](x + self.ffn_layers[i](x))

            x = x * pad_mask  # re-zero padding

        return self.final_norm(x)

    def predict(self, seq, candidates):
        """Score candidate items given input sequences.

        Args:
            seq: (batch, maxlen) input sequence.
            candidates: (batch, n_cand) 1-indexed candidate item IDs.
        Returns:
            (batch, n_cand) scores.
        """
        hidden = self.forward(seq)
        last = hidden[:, -1, :]  # (batch, d)
        cand_embs = self.item_emb(candidates)  # (batch, n_cand, d)
        return (last.unsqueeze(1) * cand_embs).sum(dim=-1)
