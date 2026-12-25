"""Score a checkpoint on the test split. Edit the settings below, then run from the project root:

    python -m src.test

Every test spectrum (clean, unshuffled) gets N_SAMPLES posterior draws. Reported:

    Top-N accuracy   share of spectra whose N highest-ranked components are exactly the N present
    PIT histograms   calibration: where the truth falls in each present component's marginal, for the
                     composition and for log10 grain; flat when calibrated, U-shaped when overconfident
    sharpness        mean distance between two composition draws (lower = tighter posterior)

Writes results/<checkpoint>_<timestamp>/: metrics.json, queries.parquet (one row per spectrum),
pits.parquet (one row per scored component) and pit_histograms.png.
"""

import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.config import PROJECT_ROOT, SEED  # noqa: E402
from src.dataset import SpectraDataset  # noqa: E402
from src.evaluation.metrics import pit, sharpness, top_n_correct  # noqa: E402
from src.evaluation.posterior import grain_draws  # noqa: E402
from src.model.tnflow import load  # noqa: E402

# --- settings ------------------------------------------------------------------------------
CHECKPOINT = "checkpoints/tnflow_synthetic_spectra_20261224-020505.pt"   # the file src.train wrote
DATASET = "data/train/synthetic_spectra.parquet"
N_SAMPLES = 500                     # posterior draws per spectrum
PIT_BINS = 10
# -------------------------------------------------------------------------------------------

RESULTS_DIR = PROJECT_ROOT / "results"


def score(model, lams, values, target, true_grains):
    """One labelled spectrum -> (query record, list of PIT rows). Inputs are CPU tensors."""
    device = next(model.parameters()).device
    target, true_grains = target.to(device), true_grains.to(device)
    comp, grain = model.sample(lams, values, N_SAMPLES, seed=SEED)

    record = dict(n_present=int((target > 0).sum()),
                  top_n=bool(top_n_correct(comp.unsqueeze(1), target.unsqueeze(0))[0]),
                  sharpness=sharpness(comp))

    # PIT of the truth under each present component's marginal, and under its log-grain marginal
    # where the truth is known and some draws contain the component
    present = target > 0
    pits = [dict(kind="comp", component=c, truth=float(target[c]), pit=pit(comp[:, c], target[c]))
            for c in present.nonzero().flatten().tolist()]
    known = present & torch.isfinite(true_grains) & (true_grains > 0)
    for c in known.nonzero().flatten().tolist():
        g = grain_draws(grain, c)
        if g.numel():
            pits.append(dict(kind="grain", component=c, truth=float(true_grains[c]),
                             pit=pit(torch.log10(g), torch.log10(true_grains[c]))))
    return record, pits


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

    records, pit_rows = [], []
    n = len(data.splits["test"])
    for lams, values, target, grains in data.get("test", noise="none", shuffle=False):
        for i in range(len(values)):
            record, rows = score(model, lams[i], values[i], target[i], grains[i])
            pit_rows += [dict(query=len(records), **r) for r in rows]
            records.append(dict(query=len(records), **record))
            print(f"  test {len(records)}/{n}", end="\r")
    q = pd.DataFrame(records)
    p = pd.DataFrame(pit_rows, columns=["query", "kind", "component", "truth", "pit"])
    comp_pit, grain_pit = p.loc[p["kind"] == "comp", "pit"], p.loc[p["kind"] == "grain", "pit"]

    metrics = {"n_spectra": len(q), "top_n_accuracy": float(q["top_n"].mean()),
               "top_n_accuracy_by_n_present": {int(k): float(v) for k, v in
                                               q.groupby("n_present")["top_n"].mean().items()},
               "sharpness": float(q["sharpness"].mean()), "sharpness_std": float(q["sharpness"].std()),
               "n_comp_pits": len(comp_pit), "n_grain_pits": len(grain_pit)}

    line = "=" * 66
    print(f"\n{line}\nTest split: {metrics['n_spectra']:,} spectra, {N_SAMPLES} draws each\n{line}")
    print(f"  Top-N accuracy : {metrics['top_n_accuracy']:6.1%}")
    for k, v in metrics["top_n_accuracy_by_n_present"].items():
        print(f"    N = {k}        : {v:6.1%}")
    print(f"  sharpness      : {metrics['sharpness']:.4f} ± {metrics['sharpness_std']:.4f}")
    for title, u in (("composition, present components", comp_pit), ("grain (log10 µm)", grain_pit)):
        print(f"\n  PIT histogram: {title}")
        print("\n".join(text_hist(u)))
    print(line)

    out = RESULTS_DIR / f"{Path(CHECKPOINT).stem}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    q.to_parquet(out / "queries.parquet")
    p.to_parquet(out / "pits.parquet")
    (out / "metrics.json").write_text(json.dumps(
        {"checkpoint": CHECKPOINT, "dataset": DATASET, "n_samples": N_SAMPLES, "noise": "none",
         "metrics": metrics}, indent=1))
    pit_figure({"Composition": comp_pit, "Grain (log µm)": grain_pit}, out / "pit_histograms.png")
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
