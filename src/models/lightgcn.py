import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn


class LightGCN(nn.Module):
    """LightGCN: Simplifying and Powering Graph Convolution Network
    for Recommendation (He et al., 2020)."""

    def __init__(self, num_users, num_items, embed_dim=64, n_layers=3):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.n_layers = n_layers

        self.user_embedding = nn.Embedding(num_users, embed_dim)
        self.item_embedding = nn.Embedding(num_items, embed_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

    def get_embeddings(self, norm_adj):
        """Full graph propagation. Returns (user_embs, item_embs)."""
        all_embs = torch.cat([self.user_embedding.weight,
                              self.item_embedding.weight])
        embs_list = [all_embs]
        for _ in range(self.n_layers):
            all_embs = torch.sparse.mm(norm_adj, all_embs)
            embs_list.append(all_embs)
        out = torch.stack(embs_list, dim=0).mean(dim=0)
        return out[: self.num_users], out[self.num_users :]


def build_norm_adj(num_users, num_items, user_ids, item_ids):
    """Build symmetric normalized adjacency D^{-1/2} A D^{-1/2}.

    A = [[0, R], [R^T, 0]] where R is the user-item interaction matrix.
    Returns a sparse torch.FloatTensor.
    """
    n = num_users + num_items
    row = np.concatenate([user_ids, item_ids + num_users])
    col = np.concatenate([item_ids + num_users, user_ids])
    data = np.ones(len(row), dtype=np.float32)
    adj = sp.coo_matrix((data, (row, col)), shape=(n, n))

    degree = np.array(adj.sum(axis=1)).flatten()
    d_inv_sqrt = np.where(degree > 0, np.power(degree, -0.5), 0.0)
    norm = sp.diags(d_inv_sqrt) @ adj @ sp.diags(d_inv_sqrt)
    norm = norm.tocoo()

    indices = torch.LongTensor(np.stack([norm.row, norm.col]))
    values = torch.FloatTensor(norm.data)
    return torch.sparse_coo_tensor(indices, values, torch.Size([n, n])).coalesce()
