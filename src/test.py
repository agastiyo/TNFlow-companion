"""Score a checkpoint on the test split. Edit the settings below, then run from the project root:

    python -m src.test

Every test spectrum (clean) gets N_SAMPLES posterior draws, and a Gaussian mixture splits the draws into
modes, each a complete solution (composition and grain sizes). Reported for the 1st, 2nd and 3rd mode by
weight, and for the best mode (the one closest to the true composition):

  Did we get the right components? (found = over 1% of the mode's composition)
    precision        share of the components found that are present
    recall           share of the components present that are found
  Did we get the right numbers for each component?
    TV distance      how far the mode's composition is from the truth (0 = identical, 1 = disjoint)
    grain dex        mean |Δlog10 grain size| over the true components the mode contains

Each is the mean over the spectra with its 95% confidence interval: how well the test set pins down the mean, not
how much single spectra vary. A spectrum counts towards the 2nd or 3rd mode only if it has one.

Two breakdowns of the 1st mode:

  Does it get worse with more components?   TV distance by number of components present
  Which components does it get wrong?       by proportion (LEVELS), pooled over all spectra:
    recall           share of the components truly at that level that are found
    error            mean |Δ proportion| of the components truly at that level, found or not
    precision        share of the components the mode puts at that level that are present

Reported for all draws:

  Are the posteriors calibrated? (PIT: where the truth falls in the marginal; flat when calibrated,
  U-shaped when overconfident)
    composition PIT  the components detected (in over half of the draws), whether really present or not. Choosing
                     them by the truth instead would skew the PIT even for a perfect posterior
    grain PIT        log10 grain of the present components that some draws contain

Writes results/<checkpoint>_<timestamp>/: metrics.json, modes.parquet (one row per mode),
components.parquet (the 1st mode: one row per component present or found), pits.parquet (one row per scored
component) and pit_histograms.png.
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
from src.evaluation.metrics import composition_pits, detected, grain_dex, pit, precision_recall, tv_distance  # noqa: E402
from src.evaluation.posterior import grain_draws, modes  # noqa: E402
from src.model.grain_flow import PRESENT_THRESH  # noqa: E402
from src.model.tnflow import load  # noqa: E402

# --- settings ------------------------------------------------------------------------------
CHECKPOINT = "checkpoints/tnflow_synthetic_spectra_20261224-213905.pt"   # the file src.train wrote
DATASET = "data/train/synthetic_spectra.parquet"
N_SAMPLES = 500                     # posterior draws per spectrum
PIT_BINS = 10
LEVELS = (0, 0.02, 0.05, 0.1, 0.25, 0.5, 1)   # edges of the proportion levels
# -------------------------------------------------------------------------------------------

RESULTS_DIR = PROJECT_ROOT / "results"
SCORES = {"precision": "precision", "recall": "recall", "tv": "TV distance", "grain_dex": "grain dex"}   # column: heading


def score_modes(solutions, target, true_grains):
    """The modes of one spectrum and its truth [K] -> one record per mode, heaviest first."""
    records = []
    for rank, m in enumerate(solutions, 1):
        precision, recall = precision_recall(m["composition"] > PRESENT_THRESH, target)
        records.append(dict(mode=rank, weight=m["weight"], n_present=int((target > 0).sum()),
                            precision=float(precision), recall=float(recall), tv=tv_distance(m["composition"], target),
                            grain_dex=grain_dex(m["grain_um"], true_grains)))
    return records


def score_components(composition, found, target):
    """One answer (proportions and found [K]) and its truth [K] -> one record per component present or found."""
    return [dict(component=c, truth=float(target[c]), answer=float(composition[c]), found=bool(found[c]))
            for c in (found | (target > 0)).nonzero().flatten().tolist()]


def score_pits(comp, grain, target, true_grains, rng):
    """Draws comp, grain [S, K] and truth [K] -> PIT records: the composition of every detected component, right or
    wrong, and the log10 grain of every present one whose truth is known and that some draws contain. rng breaks
    composition ties."""
    present = target > 0
    comp_pits = composition_pits(comp, target, rng)
    pits = [dict(kind="comp", component=c, truth=float(target[c]), pit=comp_pits[c])
            for c in detected(comp).nonzero().flatten().tolist()]
    known = present & torch.isfinite(true_grains) & (true_grains > 0)
    for c in known.nonzero().flatten().tolist():
        g = grain_draws(grain, c)
        if g.numel():
            pits.append(dict(kind="grain", component=c, truth=float(true_grains[c]),
                             pit=pit(torch.log10(g), torch.log10(true_grains[c]))))
    return pits


def mean_ci(x):
    """Per-spectrum scores -> their mean and its 95% confidence interval (normal approximation; NaNs skipped)."""
    mean, half = float(x.mean()), 1.96 * float(x.sem())
    return dict(mean=mean, ci95=[mean - half, mean + half])


def mode_table(m):
    """modes.parquet rows -> {"mode 1", "mode 2", "mode 3", "best mode": summary over their spectra}."""
    groups = {f"mode {r}": m[m["mode"] == r] for r in (1, 2, 3)}
    groups["best mode"] = m.loc[m.groupby("query")["tv"].idxmin()]
    return {name: dict(n_spectra=len(g), weight=float(g["weight"].mean()), **{k: mean_ci(g[k]) for k in SCORES})
            for name, g in groups.items() if len(g)}


def tv_by_size(scores):
    """Rows with n_present and tv -> mean TV distance for each number of components."""
    return scores.groupby("n_present")["tv"].mean()


def by_proportion(c):
    """components.parquet rows -> one row per proportion level: recall and error of the components truly at that
    level, precision of the components the answer puts there."""
    names = [f"{100 * max(a, PRESENT_THRESH):g}-{100 * b:g}%" for a, b in zip(LEVELS, LEVELS[1:])]
    present, found = c[c["truth"] > 0], c[c["found"]]
    true_level = pd.cut(present["truth"], LEVELS, labels=names, include_lowest=True)
    answer_level = pd.cut(found["answer"].clip(0, 1), LEVELS, labels=names, include_lowest=True)
    error = (present["answer"] - present["truth"]).abs()
    return pd.DataFrame({
        "n_present": present.groupby(true_level, observed=False).size(),
        "recall": present["found"].groupby(true_level, observed=False).mean(),
        "error": error.groupby(true_level, observed=False).mean(),
        "n_found": found.groupby(answer_level, observed=False).size(),
        "precision": (found["truth"] > 0).groupby(answer_level, observed=False).mean()}).rename_axis("proportion")


def text_hist(u, width=40):
    """PIT values -> lines of a text histogram."""
    if len(u) == 0:
        return ["    (nothing scored)"]
    counts, _ = np.histogram(np.asarray(u), bins=PIT_BINS, range=(0.0, 1.0))
    peak = max(int(counts.max()), 1)
    lines = [f"    [{b / PIT_BINS:.1f},{(b + 1) / PIT_BINS:.1f}) {counts[b]:6d} "
             + "#" * int(round(width * counts[b] / peak)) for b in range(PIT_BINS)]
    return lines + [f"    (flat ≈ {len(u) / PIT_BINS:.0f} per bin; U-shape = overconfident)"]


def pit_panels(p):
    """pits.parquet rows -> {panel title: PIT values}."""
    return {"Composition, detected": p.loc[p["kind"] == "comp", "pit"],
            "Grain size, present": p.loc[p["kind"] == "grain", "pit"]}


def pit_figure(series, path):
    """{name: pit_panels(...)} -> one histogram panel per PIT, against the flat (calibrated) line. The first series
    is drawn as bars, a second one as an outline."""
    (name, panels), *others = series.items()
    edges = np.linspace(0, 1, PIT_BINS + 1)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.8 * len(panels), 3.0), squeeze=False, sharey=True)
    for ax, title in zip(axes[0], panels):
        def share(u):
            return np.histogram(u, bins=edges)[0] / max(len(u), 1)
        ax.bar(edges[:-1], share(panels[title]), width=1 / PIT_BINS, align="edge", color="#4C72B0",
               edgecolor="white", linewidth=1.0, label=name)
        for other, other_panels in others:
            ax.stairs(share(other_panels[title]), edges, color="#D55E00", linewidth=1.8, label=other)
        ax.axhline(1.0 / PIT_BINS, color="black", ls="--", lw=1.0, label="calibrated")
        ax.set_xlim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("PIT value")
    axes[0, 0].set_ylabel("Share of values")
    axes[0, 0].margins(y=0.3)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def score_cells(summary):
    """One row's summary -> {heading: "mean [95% CI of the mean]"} for every score."""
    return {heading: "{:.3f} [{:.3f}, {:.3f}]".format(summary[k]["mean"], *summary[k]["ci95"])
            for k, heading in SCORES.items()}


def print_breakdowns(sizes, levels, title="By proportion"):
    print("\n  TV distance by number of components present")
    print(sizes.round(3).to_string())
    print(f"\n  {title}")
    print(levels.round(3).to_string())


def print_scores(table):
    """{row name: summary} -> one printed line each."""
    print("  mean [95% CI of the mean]")
    print(f"  {'':15s} {'spectra':>7s}" + "".join(f"{h:>22s}" for h in SCORES.values()))
    for name, r in table.items():
        print(f"  {name:15s} {r['n_spectra']:7,}" + "".join(f"{c:>22s}" for c in score_cells(r).values()))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load(PROJECT_ROOT / CHECKPOINT, device)
    data = SpectraDataset(PROJECT_ROOT / DATASET)
    if data.components != model.components:
        raise ValueError(f"{DATASET} components {data.components} differ from "
                         f"{CHECKPOINT} components {model.components}")

    mode_rows, component_rows, pit_rows = [], [], []
    rng = np.random.default_rng(SEED)
    done, n = 0, len(data.splits["test"])
    for lams, values, target, grains in data.get("test", noise="none", shuffle=False):
        for i in range(len(values)):
            comp, grain = (x.cpu() for x in model.sample(lams[i], values[i], N_SAMPLES, seed=SEED))
            solutions = modes(comp, grain)
            first = solutions[0]["composition"]
            mode_rows += [dict(query=done, **r) for r in score_modes(solutions, target[i], grains[i])]
            component_rows += [dict(query=done, **r)
                               for r in score_components(first, first > PRESENT_THRESH, target[i])]
            pit_rows += [dict(query=done, **r) for r in score_pits(comp, grain, target[i], grains[i], rng)]
            done += 1
            print(f"  test {done}/{n}", end="\r")
    m, c, p = pd.DataFrame(mode_rows), pd.DataFrame(component_rows), pd.DataFrame(pit_rows)
    pits = pit_panels(p)
    table = mode_table(m)
    sizes, levels = tv_by_size(m[m["mode"] == 1]), by_proportion(c)

    line = "=" * 114
    print(f"\n{line}\nTest split: {n:,} spectra, {N_SAMPLES} draws each\n{line}")
    print_scores(table)
    print("  mean weight: " + ", ".join(f"{name} {r['weight']:.2f}" for name, r in table.items()))
    print_breakdowns(sizes, levels)
    for title, u in pits.items():
        print(f"\n  PIT histogram: {title}")
        print("\n".join(text_hist(u)))
    print(line)

    out = RESULTS_DIR / f"{Path(CHECKPOINT).stem}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    m.to_parquet(out / "modes.parquet")
    c.to_parquet(out / "components.parquet")
    p.to_parquet(out / "pits.parquet")
    (out / "metrics.json").write_text(json.dumps(
        {"checkpoint": CHECKPOINT, "dataset": DATASET, "n_samples": N_SAMPLES, "noise": "none",
         "n_spectra": n, "modes": table, "mode_1_tv_by_size": sizes.to_dict(),
         "mode_1_by_proportion": json.loads(levels.to_json(orient="index")),
         "n_pits": {title: len(u) for title, u in pits.items()}},
        indent=1))
    pit_figure({"TNFlow": pits}, out / "pit_histograms.png")
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
