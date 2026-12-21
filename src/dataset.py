"""The spectra dataset: one parquet in, train / val / test splits, batches out.

    data = SpectraDataset("data/spectra.parquet")
    for lams, values, target, grains in data.get("train", noise="mult_add", shuffle=True):
        ...   # tensors [B, L] µm, [B, L] reflectance, [B, K] proportions, [B, K] µm (NaN = unknown)

Splits. The spectra are shuffled one by one and split 80 / 10 / 10 into train / val / test. The
split is rebuilt from SEED every time, so train and test always see the same one.

Batches. Spectra come at several resolutions (466, 477, ... up to 9601 channels). Self-attention
needs equal-length rows, so every batch holds spectra of one length, and long spectra get small
batches (self-attention memory grows as B·L²).
"""

import json

import numpy as np
import pyarrow.parquet as pq
import torch

from src.config import SEED

BATCH_SIZE = 724
ATTN_BUDGET = 300_000_000     # rows per batch are capped at ATTN_BUDGET // L²

TEST_FRAC = 0.1               # fractions of all spectra
VAL_FRAC = 0.1

# mult_add noise: R -> R·(1 + ε_mult) + ε_add. Per spectrum σ0 ~ N(0, SIGMA0_MAX) and
# a ~ N(0, ADD_MAX); per channel ε_mult ~ N(0, 1)·σ0·sqrt(λ / LAM_REF) (grows to the red) and
# ε_add ~ N(0, 1)·a·median(R).
SIGMA0_MAX = 0.04
ADD_MAX = 0.04
LAM_REF = 0.9                 # µm


def mixture_id(target, components) -> str:
    """Component-set id: sorted present-component names joined by '+'."""
    return "+".join(sorted(components[i] for i in np.nonzero(target)[0]))


def mult_add_noise(values, lams, rng):
    """values, lams [B, L] -> noised values [B, L] float32."""
    b = values.shape[0]
    sig0 = rng.normal(0.0, SIGMA0_MAX, (b, 1))
    eps_mult = rng.standard_normal(values.shape) * sig0 * np.sqrt(lams / LAM_REF)
    a = rng.normal(0.0, ADD_MAX, (b, 1))
    eps_add = rng.standard_normal(values.shape) * a * np.median(values, axis=1, keepdims=True)
    return (values * (1.0 + eps_mult) + eps_add).astype(np.float32)


class SpectraDataset:
    """Every spectrum of a parquet file (columns lams, values, target, grains), split three ways.

    ``components`` names the target / grains columns; it comes from the parquet's schema metadata
    (written by src/data_utils/store.py).
    """

    def __init__(self, path):
        metadata = pq.read_schema(path).metadata or {}
        if b"components" not in metadata:
            raise ValueError(f"{path} has no 'components' metadata; regenerate it with "
                             f"src.data_utils.training_data_generator")
        self.components = json.loads(metadata[b"components"])
        k = len(self.components)
        table = pq.read_table(path, columns=["lams", "values", "target", "grains"])
        cols = {}
        for name in table.column_names:
            arr = table.column(name).combine_chunks()
            cols[name] = arr.values.to_numpy(zero_copy_only=False), arr.offsets.to_numpy()
        self.lams, offsets = cols["lams"]
        self.values, self.offsets = cols["values"]
        assert np.array_equal(offsets, self.offsets), "lams and values differ in length"
        self.lengths = np.diff(self.offsets)
        self.target = cols["target"][0].reshape(-1, k)
        self.grains = cols["grains"][0].reshape(-1, k)
        self.splits = self.make_splits()
        self.rng = np.random.default_rng(SEED)
        print(f"{path}: " + " | ".join(f"{s} {len(r):,}" for s, r in self.splits.items()))

    def make_splits(self):
        """{"train", "val", "test"} -> row indices, rebuilt from SEED."""
        rows = np.random.default_rng(SEED).permutation(len(self.target))
        n_val, n_test = round(VAL_FRAC * len(rows)), round(TEST_FRAC * len(rows))
        return {"train": np.sort(rows[n_val + n_test:]), "val": np.sort(rows[:n_val]),
                "test": np.sort(rows[n_val:n_val + n_test])}

    def get(self, split, noise="none", shuffle=False):
        """Batches of one split, as (lams, values, target, grains) tensors.

        split: "train", "val" or "test". noise: "none" or "mult_add" (a fresh draw every
        call). shuffle: new spectrum and batch order every call; otherwise the same order every time.
        """
        if noise not in ("none", "mult_add"):
            raise ValueError(f"noise must be 'none' or 'mult_add', got {noise!r}")
        rows = self.splits[split]
        lengths = self.lengths[rows]
        batches = []
        for length in np.unique(lengths):
            bucket = rows[lengths == length]
            if shuffle:
                bucket = self.rng.permutation(bucket)
            size = max(1, min(BATCH_SIZE, ATTN_BUDGET // int(length) ** 2))
            batches += [bucket[i:i + size] for i in range(0, len(bucket), size)]
        if shuffle:
            batches = [batches[i] for i in self.rng.permutation(len(batches))]

        for batch in batches:
            idx = self.offsets[batch, None] + np.arange(self.lengths[batch[0]])   # [B, L]
            lams, values = self.lams[idx], self.values[idx]
            if noise == "mult_add":
                values = mult_add_noise(values, lams, self.rng)
            yield (torch.from_numpy(lams), torch.from_numpy(values),
                   torch.from_numpy(self.target[batch]), torch.from_numpy(self.grains[batch]))
