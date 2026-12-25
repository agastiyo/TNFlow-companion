"""Score a checkpoint on the test split. Edit the settings below, then run from the project root:

    python -m src.test

Every test spectrum (clean) gets N_SAMPLES posterior draws, and a Gaussian mixture splits the draws into
modes, each a complete solution (composition and grain sizes). Reported for the 1st, 2nd and 3rd mode by
weight, and for the best mode (the one closest to the true composition):

    Top-N accuracy   are the mode's N largest components exactly the N present?
    TV distance      how far the mode's composition is from the truth (0 = identical, 1 = disjoint)
    grain dex        mean |Δlog10 grain size| over the true components the mode contains

A spectrum counts towards the 2nd or 3rd mode only if it has one. Also reported, for all draws:

    PIT histograms   where the truth falls in each present component's marginal, for the composition and
                     for log10 grain; flat when calibrated, U-shaped when overconfident

Writes results/<checkpoint>_<timestamp>/: metrics.json, modes.parquet (one row per mode), pits.parquet
(one row per scored component) and pit_histograms.png.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # torch and scikit-learn can deadlock on macOS otherwise

import json  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.config import PROJECT_ROOT, SEED  # noqa: E402
from src.dataset import SpectraDataset  # noqa: E402
from src.evaluation.metrics import grain_dex, pit, top_n_correct, tv_distance  # noqa: E402
from src.evaluation.posterior import grain_draws, modes  # noqa: E402
from src.model.tnflow import load  # noqa: E402

# --- settings ------------------------------------------------------------------------------
CHECKPOINT = "checkpoints/tnflow_synthetic_spectra_20261224-020505.pt"   # the file src.train wrote
DATASET = "data/train/synthetic_spectra.parquet"
N_SAMPLES = 500                     # posterior draws per spectrum
PIT_BINS = 10
# -------------------------------------------------------------------------------------------

RESULTS_DIR = PROJECT_ROOT / "results"


def score_modes(comp, grain, target, true_grains):
    """Draws comp, grain [S, K] and truth [K] -> one record per mode, heaviest first."""
    return [dict(mode=rank, weight=m["weight"], n_present=int((target > 0).sum()),
                 top_n=bool(top_n_correct(m["composition"][None, None], target[None])),
                 tv=tv_distance(m["composition"], target),
                 grain_dex=grain_dex(m["grain_um"], true_grains))
            for rank, m in enumerate(modes(comp, grain), 1)]


def score_pits(comp, grain, target, true_grains):
    """Draws comp, grain [S, K] and truth [K] -> one PIT record per present component: its composition,
    and its log10 grain where the truth is known and some draws contain the component."""
    present = target > 0
    pits = [dict(kind="comp", component=c, truth=float(target[c]), pit=pit(comp[:, c], target[c]))
            for c in present.nonzero().flatten().tolist()]
    known = present & torch.isfinite(true_grains) & (true_grains > 0)
    for c in known.nonzero().flatten().tolist():
        g = grain_draws(grain, c)
        if g.numel():
            pits.append(dict(kind="grain", component=c, truth=float(true_grains[c]),
                             pit=pit(torch.log10(g), torch.log10(true_grains[c]))))
    return pits


def mode_table(m):
    """modes.parquet rows -> {"mode 1", "mode 2", "mode 3", "best mode": summary over their spectra}."""
    groups = {f"mode {r}": m[m["mode"] == r] for r in (1, 2, 3)}
    groups["best mode"] = m.loc[m.groupby("query")["tv"].idxmin()]
    return {name: dict(n_spectra=len(g), weight=g["weight"].mean(), top_n=g["top_n"].mean(),
                       tv=g["tv"].mean(), tv_std=g["tv"].std(),
                       grain_dex=g["grain_dex"].mean(), grain_dex_std=g["grain_dex"].std())
            for name, g in groups.items() if len(g)}


def text_hist(u, width=40):
    """PIT values -> lines of a text histogram."""
    if len(u) == 0:
        return ["    (nothing scored)"]
    counts, _ = np.histogram(np.asarray(u), bins=PIT_BINS, range=(0.0, 1.0))
    peak = max(int(counts.max()), 1)
    lines = [f"    [{b / PIT_BINS:.1f},{(b + 1) / PIT_BINS:.1f}) {counts[b]:6d} "
             + "#" * int(round(width * counts[b] / peak)) for b in range(PIT_BINS)]
    return lines + [f"    (flat ≈ {len(u) / PIT_BINS:.0f} per bin; U-shape = overconfident)"]


def pit_figure(by_kind, path):
    """{title: PIT values} -> one histogram panel each, against the flat (calibrated) line."""
    fig, axes = plt.subplots(1, len(by_kind), figsize=(3.8 * len(by_kind), 3.0), squeeze=False)
    for ax, (title, u) in zip(axes[0], by_kind.items()):
        u = np.asarray(u)
        counts, edges = np.histogram(u, bins=PIT_BINS, range=(0.0, 1.0))
        ax.stairs(counts / max(len(u), 1), edges, color="#4C72B0", linewidth=1.5)
        ax.axhline(1.0 / PIT_BINS, color="red", ls="--", lw=1.0)
        ax.set_title(f"{title} (n = {len(u):,})", fontsize=10)
        ax.set_xlabel("PIT value")
    axes[0, 0].set_ylabel("Frequency")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load(PROJECT_ROOT / CHECKPOINT, device)
    data = SpectraDataset(PROJECT_ROOT / DATASET)
    if data.components != model.components:
        raise ValueError(f"{DATASET} components {data.components} differ from "
                         f"{CHECKPOINT} components {model.components}")

    mode_rows, pit_rows = [], []
    done, n = 0, len(data.splits["test"])
    for lams, values, target, grains in data.get("test", noise="none", shuffle=False):
        for i in range(len(values)):
            comp, grain = (x.cpu() for x in model.sample(lams[i], values[i], N_SAMPLES, seed=SEED))
            mode_rows += [dict(query=done, **r) for r in score_modes(comp, grain, target[i], grains[i])]
            pit_rows += [dict(query=done, **r) for r in score_pits(comp, grain, target[i], grains[i])]
            done += 1
            print(f"  test {done}/{n}", end="\r")
    m, p = pd.DataFrame(mode_rows), pd.DataFrame(pit_rows)
    comp_pit, grain_pit = p.loc[p["kind"] == "comp", "pit"], p.loc[p["kind"] == "grain", "pit"]
    table = mode_table(m)

    line = "=" * 78
    print(f"\n{line}\nTest split: {n:,} spectra, {N_SAMPLES} draws each\n{line}")
    print(f"  {'':10s} {'spectra':>8s} {'weight':>7s} {'Top-N':>7s} {'TV distance':>17s} {'grain dex':>17s}")
    for name, r in table.items():
        print(f"  {name:10s} {r['n_spectra']:8,} {r['weight']:7.2f} {r['top_n']:7.1%} "
              f"{r['tv']:8.3f} ± {r['tv_std']:.3f}  {r['grain_dex']:8.3f} ± {r['grain_dex_std']:.3f}")
    for title, u in (("composition, present components", comp_pit), ("grain (log10 µm)", grain_pit)):
        print(f"\n  PIT histogram: {title}")
        print("\n".join(text_hist(u)))
    print(line)

    out = RESULTS_DIR / f"{Path(CHECKPOINT).stem}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    m.to_parquet(out / "modes.parquet")
    p.to_parquet(out / "pits.parquet")
    (out / "metrics.json").write_text(json.dumps(
        {"checkpoint": CHECKPOINT, "dataset": DATASET, "n_samples": N_SAMPLES, "noise": "none",
         "n_spectra": n, "modes": table, "n_comp_pits": len(comp_pit), "n_grain_pits": len(grain_pit)},
        indent=1))
    pit_figure({"Composition": comp_pit, "Grain (log µm)": grain_pit}, out / "pit_histograms.png")
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
