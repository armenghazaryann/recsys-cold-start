# Analysis of the Cold Start User Phase in the Recommendation System

Official implementation for the IEEE paper comparing sequential and collaborative filtering recommendation approaches across user interaction history lengths.

## Overview

This repository implements and evaluates three recommendation models on two benchmark datasets, analyzing how recommendation quality varies with the length of user interaction history:

- **SASRec** (Kang & McAuley, 2018) — Self-Attentive Sequential Recommendation
- **LightGCN** (He et al., 2020) — Light Graph Convolution Network
- **BPR-MF** (Rendle et al., 2009) — Matrix Factorization with Bayesian Personalized Ranking

Users are split into four groups by interaction history length (N=3, N=5, N=10, Full) to study how each paradigm performs under varying data availability.

## Results

Evaluation protocol: 1 positive + 100 randomly sampled negatives, ranked by the model. Metrics: HR@10 and NDCG@10.

### ML-1M

| Model | | N=3 | N=5 | N=10 | Full |
|--------|---------|--------|--------|--------|--------|
| BPR-MF | HR@10 | 0.7119 | 0.7103 | 0.7103 | 0.6457 |
| | NDCG@10 | 0.4887 | 0.4800 | 0.4687 | 0.3896 |
| LightGCN | HR@10 | 0.6937 | 0.7202 | 0.7219 | 0.6767 |
| | NDCG@10 | 0.4750 | 0.4726 | 0.4694 | 0.4067 |
| SASRec | HR@10 | **0.7599** | **0.7947** | **0.7599** | **0.8046** |
| | NDCG@10 | **0.5280** | **0.5396** | **0.5246** | **0.5764** |

### Yelp2018

| Model | | N=3 | N=5 | N=10 | Full |
|--------|---------|--------|--------|--------|--------|
| BPR-MF | HR@10 | **0.8768** | 0.8876 | 0.8868 | 0.8758 |
| | NDCG@10 | **0.5975** | 0.6148 | 0.6174 | 0.5980 |
| LightGCN | HR@10 | 0.8319 | 0.8717 | **0.8815** | 0.8764 |
| | NDCG@10 | 0.5933 | 0.6238 | **0.6373** | 0.6190 |
| SASRec | HR@10 | 0.8630 | **0.8797** | 0.8944 | **0.9010** |
| | NDCG@10 | 0.5785 | **0.5990** | 0.6237 | **0.6221** |

## Project Structure

```
.
├── src/
│   ├── data_processor.py      # Data loading, filtering, splitting, negative sampling
│   └── models/
│       ├── sasrec.py           # SASRec model (causal self-attention)
│       └── lightgcn.py         # LightGCN model (graph convolution + adjacency builder)
├── notebooks/
│   ├── sasrec_ml.ipynb         # SASRec training & evaluation on ML-1M
│   ├── sasrec_yelp.ipynb       # SASRec training & evaluation on Yelp2018
│   ├── lightgcn_ml.ipynb       # LightGCN training & evaluation on ML-1M
│   ├── lightgcn_yelp.ipynb     # LightGCN training & evaluation on Yelp2018
│   ├── mfbpr_ml.ipynb          # BPR-MF training & evaluation on ML-1M
│   ├── mfbpr_yelp.ipynb        # BPR-MF training & evaluation on Yelp2018
│   └── visualizations.ipynb    # IEEE-style figures
├── data/
│   └── processed/              # Processed train/val/test splits + negative samples
│       ├── ml-1m/
│       └── yelp2018/
├── results/                    # Test results and training logs (JSON)
├── figures/                    # Generated PDF figures
├── paper/                      # LaTeX and PDF versions of paper
└── requirements.txt
```

## Setup

### Requirements

- Python 3.12.7
- CUDA-capable GPU (recommended)

```bash
pip install -r requirements.txt
```

Key dependencies: PyTorch, NumPy, pandas, matplotlib, scipy, tqdm.

### Raw Data Download

The processed data is included in this repository. To reproduce from scratch, download the raw datasets:

**ML-1M:**
1. Download from [GroupLens](https://grouplens.org/datasets/movielens/1m/)
2. Extract to `data/raw/ml-1m/` (should contain `ratings.dat`)

**Yelp2018:**
1. Download the [Yelp Open Dataset](https://www.yelp.com/dataset)
2. Extract to `data/raw/yelp_dataset/` (should contain `yelp_academic_dataset_review.json`)

Then run the data processing pipeline:

```bash
python -m src.data_processor
```

This applies 11-core filtering, chronological train/val/test splitting, user group assignment (N=3, N=5, N=10, Full), and pre-samples 100 negatives per evaluation instance.

## Data Processing Pipeline

1. Load raw interactions as implicit feedback (timestamps preserved)
2. Date filtering (Yelp only: interactions up to 2018-12-31)
3. Deduplicate (user, item) pairs, keeping earliest interaction
4. Iterative 11-core filtering (users and items with < 11 interactions removed)
5. Remap IDs to contiguous 0-based integers
6. Randomly assign users to groups: 10% N=10, 10% N=5, 10% N=3, 70% Full
7. Truncate interaction history for N-groups; split last item as test, second-to-last as validation (Full group only)
8. Generate 100 negative samples per evaluation instance

### Dataset Statistics

| | ML-1M | Yelp2018 |
|---|---|---|
| Users | 6,040 | 52,936 |
| Items | 3,233 | 34,687 |
| Interactions | 998,269 | 1,552,091 |
| Train interactions | 701,724 | 1,111,604 |

## Reproduction

Each model has a dedicated notebook per dataset. Run them from the `notebooks/` directory:

1. Open a notebook (e.g., `sasrec_ml.ipynb`)
2. Run all cells sequentially
3. Training uses early stopping with patience-based checkpointing
4. Test results are saved to `results/`

### Hyperparameters

**SASRec:** hidden_dim=50, n_blocks=2, n_heads=1, maxlen=200, dropout=0.2, lr=0.001, batch_size=128, BCE loss, Adam optimizer, mixed precision (AMP).

**LightGCN:** embed_dim=64, n_layers=3, lr=0.001, weight_decay=1e-4, batch_size=1024, BPR loss, Adam optimizer.

**BPR-MF:** embed_dim=64, lr=0.001, weight_decay=1e-4, batch_size=1024, BPR loss, Adam optimizer. Equivalent to LightGCN with K=0 graph convolution layers.

## Evaluation Protocol

Each test instance consists of 1 ground-truth positive item and 100 pre-sampled negative items (items the user never interacted with). The model ranks all 101 candidates, and we compute:

- **HR@10** (Hit Rate): whether the positive item appears in the top 10
- **NDCG@10** (Normalized Discounted Cumulative Gain): position-aware ranking quality

Negatives are pre-sampled and fixed across all models to ensure fair comparison.



## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
