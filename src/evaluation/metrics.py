"""The metrics training and testing report: Top-N accuracy, TV distance, grain error, PIT.

    comp = model.composition.sample(context, 100)      # [S, B, K] composition draws
    correct = top_n_correct(comp, target)               # [B] bool

Top-N accuracy is the share of spectra whose N highest-ranked components are exactly the N components
present (N differs per spectrum). Components are ranked by ``detection_score``: how often a draw
contains them, with mean abundance only breaking ties. A posterior mode is scored as a single draw, which
ranks its components by proportion.
"""

import torch

from src.evaluation.posterior import detection_score


def top_n_correct(comp_draws, target):
    """comp_draws [S, B, K], target [B, K] -> [B] bool: are the top N components the N present?"""
    present = target > 0
    n = present.sum(dim=1, keepdim=True)                               # [B, 1]
    ranks = detection_score(comp_draws, dim=0).argsort(dim=1, descending=True).argsort(dim=1)
    return ((ranks < n) == present).all(dim=1)


def tv_distance(a, b):
    """a, b [K] compositions -> total-variation distance: 0 = identical, 1 = nothing in common."""
    return float(0.5 * (a - b).abs().sum())


def grain_dex(pred, truth):
    """pred, truth [K] µm (NaN = no grain) -> mean |Δlog10| over the components that have both; NaN if none."""
    both = torch.isfinite(pred) & torch.isfinite(truth)
    return float((pred[both].log10() - truth[both].log10()).abs().mean())


def pit(draws, truth):
    """draws [S], truth scalar -> share of draws strictly below the truth; Uniform(0, 1) when calibrated."""
    return float((draws < truth).to(draws.dtype).mean())
