"""The metrics training and testing report: precision, recall, TV distance, grain error, PIT.

A component is present in a composition when its proportion exceeds PRESENT_THRESH, and detected in a set of
posterior draws when more than half of them contain it.
"""

import torch

from src.model.grain_flow import PRESENT_THRESH


def detected(comp_draws):
    """comp_draws [S, ..., K] -> [..., K] bool: is the component in more than half of the draws?"""
    return (comp_draws > PRESENT_THRESH).float().mean(dim=0) > 0.5


def precision_recall(found, target):
    """found [..., K] bool, true proportions target [..., K] -> two [...] tensors: the share of the found components
    that are present (0 if none is found), and the share of the present components that are found."""
    present = target > 0
    hits = (found & present).sum(dim=-1)
    return hits / found.sum(dim=-1).clamp(min=1), hits / present.sum(dim=-1)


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


def composition_pits(comp, target, rng):
    """Draws comp [S, K], truth target [K] -> [K] PIT of each component's proportion, present or absent.

    Proportions up to PRESENT_THRESH count as absent: they are set to 0 and the draw is renormalised. Draws that
    then equal the truth (both 0, or both 1) count as below it with a random weight, one per component, which
    keeps the PIT uniform when calibrated despite the ties."""
    comp = comp.where(comp > PRESENT_THRESH, torch.zeros_like(comp))
    comp = comp / comp.sum(dim=1, keepdim=True)
    ties = (comp == target).to(comp.dtype).mean(dim=0)
    return [pit(comp[:, c], target[c]) + rng.random() * float(ties[c]) for c in range(len(target))]
