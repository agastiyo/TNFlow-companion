"""The spectra dataset: one parquet in, train / val / test splits, batches out.

    data = SpectraDataset("data/train/synthetic_spectra.parquet")
    for lams, values, target, grains in data.get("train", noise="mult_add", shuffle=True):
        ...   # tensors [B, L] µm, [B, L] reflectance, [B, K] proportions, [B, K] µm (NaN = unknown)

Splits. Each spectrum's split is stored in the parquet's ``split`` column, decided once by the
generator (src/data_utils/training_data_generator.py, SPLITS). Nothing is re-split here, so training
and testing always use the same split.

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

# mult_add noise: R -> R·(1 + ε_mult) + ε_add. Per spectrum σ0 ~ N(0, SIGMA0_MAX) and
# a ~ N(0, ADD_MAX); per channel ε_mult ~ N(0, 1)·σ0·sqrt(λ / LAM_REF) (grows to the red) and
# ε_add ~ N(0, 1)·a·median(R).
SIGMA0_MAX = 0.04
ADD_MAX = 0.04
LAM_REF = 0.9                 # µm


def mult_add_noise(values, lams, rng):
    """values, lams [B, L] -> noised values [B, L] float32."""
    b = values.shape[0]
    sig0 = rng.normal(0.0, SIGMA0_MAX, (b, 1))
    eps_mult = rng.standard_normal(values.shape) * sig0 * np.sqrt(lams / LAM_REF)
    a = rng.normal(0.0, ADD_MAX, (b, 1))
    eps_add = rng.standard_normal(values.shape) * a * np.median(values, axis=1, keepdims=True)
    return (values * (1.0 + eps_mult) + eps_add).astype(np.float32)


class SpectraDataset:
    """Every spectrum of a parquet file (columns split, lams, values, target, grains).

    ``components`` names the target / grains columns and ``splits`` maps each split name to its
    rows; both come from the parquet, as written by src/data_utils/training_data_generator.py.
    """

    def __init__(self, path):
        metadata = pq.read_schema(path).metadata or {}
        if b"components" not in metadata:
            raise ValueError(f"{path} has no 'components' metadata; regenerate it with "
                             f"src.data_utils.training_data_generator")
        self.components = json.loads(metadata[b"components"])
        k = len(self.components)
        if "split" not in pq.read_schema(path).names:
            raise ValueError(f"{path} has no 'split' column; regenerate it with "
                             f"src.data_utils.training_data_generator")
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
        split = pq.read_table(path, columns=["split"]).column("split").to_numpy(zero_copy_only=False)
        self.splits = {name: np.nonzero(split == name)[0] for name in ("train", "val", "test")}
        self.rng = np.random.default_rng(SEED)
        print(f"{path}: " + " | ".join(f"{s} {len(r):,}" for s, r in self.splits.items()))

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
