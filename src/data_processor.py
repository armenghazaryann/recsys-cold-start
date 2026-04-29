"""
Data processor for ML-1M and Yelp2018 recommendation datasets.

Pipeline per dataset:
1. Load raw data as implicit interactions (user, item, timestamp)
2. Date filtering (Yelp only: <= 2018-12-31 23:59:59)
3. Deduplicate (user, item) pairs keeping earliest interaction
4. Iterative 11-core filtering
5. Remap IDs to contiguous 0-based integers
6. Split users into groups (3x10% truncated + 70% full)
7. Generate 100 negative samples per val/test instance
8. Save processed data

Usage: python -m src.data_processor
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
NUM_NEGATIVES = 100
MIN_INTERACTIONS = 11


# ── Data loading ──────────────────────────────────────────────────────────────


def load_ml1m() -> pd.DataFrame:
    """Load ML-1M ratings (UserID::MovieID::Rating::Timestamp) as implicit feedback."""
    path = RAW_DIR / "ml-1m" / "ratings.dat"
    df = pd.read_csv(
        path,
        sep="::",
        header=None,
        names=["user_id", "item_id", "rating", "timestamp"],
        engine="python",
    )
    df = df[["user_id", "item_id", "timestamp"]]
    df = df.sort_values("timestamp", kind="mergesort")
    df = df.drop_duplicates(subset=["user_id", "item_id"], keep="first")
    return df.reset_index(drop=True)


def load_yelp2018() -> pd.DataFrame:
    """Load Yelp reviews as implicit feedback, keeping only dates <= 2018-12-31 23:59:59."""
    path = RAW_DIR / "yelp_dataset" / "yelp_academic_dataset_review.json"
    cutoff = "2018-12-31 23:59:59"

    print("  Reading Yelp JSON line by line...")
    users, items, dates = [], [], []
    with open(path, "r") as f:
        for line in f:
            obj = json.loads(line)
            if obj["date"] <= cutoff:
                users.append(obj["user_id"])
                items.append(obj["business_id"])
                dates.append(obj["date"])

    print(f"  Kept {len(users):,} reviews after date filter")
    df = pd.DataFrame({"user_id": users, "item_id": items, "date": dates})
    del users, items, dates

    df["timestamp"] = pd.to_datetime(df["date"]).astype(np.int64) // 10**9
    df = df.drop(columns=["date"])
    df = df.sort_values("timestamp", kind="mergesort")
    df = df.drop_duplicates(subset=["user_id", "item_id"], keep="first")
    return df.reset_index(drop=True)


# ── Filtering & remapping ────────────────────────────────────────────────────


def core_filter(df: pd.DataFrame, min_count: int = MIN_INTERACTIONS) -> pd.DataFrame:
    """Iteratively remove users and items with fewer than min_count interactions."""
    iteration = 0
    while True:
        prev_len = len(df)
        item_counts = df["item_id"].value_counts()
        df = df[df["item_id"].isin(item_counts.index[item_counts >= min_count])]
        user_counts = df["user_id"].value_counts()
        df = df[df["user_id"].isin(user_counts.index[user_counts >= min_count])]
        iteration += 1
        if len(df) == prev_len:
            break
    print(f"  {min_count}-core filtering converged in {iteration} iterations")
    return df.reset_index(drop=True)


def remap_ids(df: pd.DataFrame):
    """Remap user/item IDs to contiguous 0-based int32.

    Returns (df, num_users, num_items).
    """
    unique_users = sorted(df["user_id"].unique())
    unique_items = sorted(df["item_id"].unique())
    user_map = {uid: i for i, uid in enumerate(unique_users)}
    item_map = {iid: i for i, iid in enumerate(unique_items)}

    df = df.copy()
    df["user_id"] = df["user_id"].map(user_map).astype(np.int32)
    df["item_id"] = df["item_id"].map(item_map).astype(np.int32)
    return df, len(unique_users), len(unique_items)


# ── Splitting ─────────────────────────────────────────────────────────────────


def split_and_truncate(df: pd.DataFrame, seed: int = SEED):
    """Randomly assign users to four groups and build train/val/test splits.

    Groups (by user):
      n10 (10%): keep last 11 items -> 10 train + 1 test
      n5  (10%): keep last  6 items ->  5 train + 1 test
      n3  (10%): keep last  4 items ->  3 train + 1 test
      full(70%): keep all   items   -> rest train + 1 val + 1 test

    Returns (train_df, val_df, dict of test DataFrames).
    Rows within each user are in chronological order.
    """
    rng = np.random.RandomState(seed)
    users = df["user_id"].unique().copy()
    rng.shuffle(users)

    n = len(users)
    n10 = n // 10

    # Assign each user to a group
    groups = {}
    for u in users[:n10]:
        groups[u] = "n10"
    for u in users[n10 : 2 * n10]:
        groups[u] = "n5"
    for u in users[2 * n10 : 3 * n10]:
        groups[u] = "n3"
    for u in users[3 * n10 :]:
        groups[u] = "full"

    print(f"  Group sizes: n10={n10}, n5={n10}, n3={n10}, full={n - 3 * n10}")

    # Sort chronologically within each user
    df = df.sort_values(["user_id", "timestamp"], kind="mergesort").reset_index(
        drop=True
    )
    df["group"] = df["user_id"].map(groups)

    # Reverse position within each user (0 = last interaction)
    df["rpos"] = df.groupby("user_id").cumcount(ascending=False)

    # Truncate: keep only the last N items for truncated groups
    trunc = {"n10": 11, "n5": 6, "n3": 4}
    keep = df["group"] == "full"
    for grp, limit in trunc.items():
        keep = keep | ((df["group"] == grp) & (df["rpos"] < limit))
    df = df[keep].copy()

    # Recompute reverse position after truncation
    df = df.sort_values(["user_id", "timestamp"], kind="mergesort").reset_index(
        drop=True
    )
    df["rpos"] = df.groupby("user_id").cumcount(ascending=False)

    # Assign splits
    is_test = df["rpos"] == 0
    is_val = (df["group"] == "full") & (df["rpos"] == 1)
    is_train = ~is_test & ~is_val

    cols = ["user_id", "item_id"]
    train_df = df.loc[is_train, cols].reset_index(drop=True)
    val_df = df.loc[is_val, cols].reset_index(drop=True)

    test_dfs = {}
    for grp in ["n10", "n5", "n3"]:
        test_dfs[f"test_{grp}"] = (
            df.loc[is_test & (df["group"] == grp), cols].reset_index(drop=True)
        )
    test_dfs["test_full"] = df.loc[
        is_test & (df["group"] == "full"), cols
    ].reset_index(drop=True)

    return train_df, val_df, test_dfs


# ── Negative sampling ────────────────────────────────────────────────────────


def generate_negatives(
    eval_df: pd.DataFrame,
    user_all_items: dict,
    num_items: int,
    num_neg: int = NUM_NEGATIVES,
    seed: int = SEED,
) -> np.ndarray:
    """Sample num_neg uniform random negatives per eval user.

    Negatives are items the user has never interacted with (across ALL splits).
    Returns array of shape (len(eval_df), num_neg), dtype int32.
    """
    rng = np.random.RandomState(seed)
    users = eval_df["user_id"].values
    negatives = np.empty((len(users), num_neg), dtype=np.int32)
    mask = np.ones(num_items, dtype=bool)

    for i, uid in enumerate(users):
        pos = list(user_all_items[uid])
        mask[pos] = False
        neg_pool = np.nonzero(mask)[0]
        negatives[i] = rng.choice(neg_pool, size=num_neg, replace=False)
        mask[pos] = True  # reset
    return negatives


# ── Main pipeline ─────────────────────────────────────────────────────────────


def process_dataset(name: str, df: pd.DataFrame):
    """Run the full processing pipeline for one dataset and save results."""
    print(f"\n{'=' * 60}")
    print(f" {name}")
    print(f"{'=' * 60}")
    print(
        f"Raw: {len(df):,} interactions, "
        f"{df['user_id'].nunique():,} users, {df['item_id'].nunique():,} items"
    )

    # 11-core filtering
    df = core_filter(df, MIN_INTERACTIONS)
    num_interactions = len(df)
    print(
        f"  After filtering: {num_interactions:,} interactions, "
        f"{df['user_id'].nunique():,} users, {df['item_id'].nunique():,} items"
    )

    # Remap IDs
    df, num_users, num_items = remap_ids(df)
    print(f"  Remapped: users [0..{num_users - 1}], items [0..{num_items - 1}]")

    # User -> all interacted items (before truncation, for negative sampling)
    user_all_items = df.groupby("user_id")["item_id"].agg(set).to_dict()

    # Split and truncate
    train_df, val_df, test_dfs = split_and_truncate(df)
    del df

    print("\n  Split sizes:")
    print(f"    train:      {len(train_df):,} interactions")
    print(f"    val:        {len(val_df):,} users")
    for tname, tdf in test_dfs.items():
        print(f"    {tname:11s}: {len(tdf):,} users")

    # Negative sampling (different seed per eval set for independence)
    print(f"\n  Generating {NUM_NEGATIVES} negatives per eval instance...")
    neg_seeds = {
        "val": SEED,
        "test_n3": SEED + 1,
        "test_n5": SEED + 2,
        "test_n10": SEED + 3,
        "test_full": SEED + 4,
    }

    val_neg = generate_negatives(
        val_df, user_all_items, num_items, seed=neg_seeds["val"]
    )
    test_negs = {}
    for tname, tdf in test_dfs.items():
        test_negs[tname] = generate_negatives(
            tdf, user_all_items, num_items, seed=neg_seeds[tname]
        )
    del user_all_items

    # ── Save ──────────────────────────────────────────────────────────────────
    out_dir = PROCESSED_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    np.save(out_dir / "val_negative.npy", val_neg)

    for tname, tdf in test_dfs.items():
        tdf.to_csv(out_dir / f"{tname}.csv", index=False)
        np.save(out_dir / f"{tname}_negative.npy", test_negs[tname])

    # Stats
    stats = {
        "num_users": num_users,
        "num_items": num_items,
        "num_interactions_after_filter": num_interactions,
        "train_interactions": len(train_df),
        "val_users": len(val_df),
    }
    for tname, tdf in test_dfs.items():
        stats[f"{tname}_users"] = len(tdf)

    with open(out_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n  Saved to {out_dir}/")


def main():
    print("=" * 60)
    print(" Data Processing Pipeline")
    print("=" * 60)
    print(
        f"Seed: {SEED}, Min interactions: {MIN_INTERACTIONS}, "
        f"Num negatives: {NUM_NEGATIVES}"
    )

    # ML-1M
    print("\nLoading ML-1M...")
    ml1m_df = load_ml1m()
    process_dataset("ml-1m", ml1m_df)
    del ml1m_df

    # Yelp2018
    print("\nLoading Yelp2018...")
    yelp_df = load_yelp2018()
    process_dataset("yelp2018", yelp_df)
    del yelp_df

    print("\n" + "=" * 60)
    print(" Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
