"""Score the lookup baseline on the test split and set it against TNFlow. Run from the project root, after
src.test and src.baseline.train:

    python -m src.baseline.test

Same clean spectra, metrics and PIT as src.test, for two versions of the lookup (src/baseline/lookup.py):
  nearest match    power 1, the true likelihood: in effect, the closest training spectrum. No PIT, as it has next
                   to no spread
  smoothed lookup  the power src.baseline.train chose

The lookup's draws are a few training spectra, too few to split into modes, so its one answer comes from all
draws: the components in more than half of them (precision, recall), the mean composition (TV distance) and each
found component's mean log10 grain size (grain dex).

Writes results/<baseline>_<timestamp>/:
  poster_table.csv                nearest match, smoothed lookup and TNFlow's mode 1: mean of every metric (the
                                  95% CIs are printed and in the metrics.json files)
  tv_by_size.csv, .png            the same three: TV distance by number of components present
  recall_by_proportion.csv, .png  the same three: share of the components found, by true proportion
  pit_histograms.png              TNFlow's PIT (bars) and the smoothed lookup's (outline)
  metrics.json, scores.parquet (one row per spectrum and version), components.parquet (one row per component
  present or found), pits.parquet (one row per scored component)
"""

import json
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.baseline.lookup import Lookup
from src.config import PROJECT_ROOT, SEED
from src.dataset import SpectraDataset
from src.evaluation.metrics import detected, grain_dex, precision_recall, tv_distance
from src.test import (RESULTS_DIR, SCORES, by_proportion, mean_ci, pit_figure, pit_panels, print_breakdowns,
                      print_scores, score_cells, score_components, score_pits, tv_by_size)

# --- settings ------------------------------------------------------------------------------
BASELINE = None              # the file src.baseline.train wrote, e.g. "checkpoints/baseline_....json"; None: newest
TNFLOW_RESULTS = None        # the folder src.test wrote, e.g. "results/tnflow_..."; None: newest
N_SAMPLES = 500              # posterior draws per spectrum
CHUNK = 128                  # spectra scored at once; lower it if the GPU runs out of memory
# -------------------------------------------------------------------------------------------

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
TNFLOW = "TNFlow, mode 1"
COLORS = {TNFLOW: "#4C72B0", "smoothed lookup": "#D55E00", "nearest match": "#7F7F7F"}   # as in pit_figure


def find(setting, folder, pattern, script):
    """The path a setting names or, for None, the newest match by the timestamp that ends its name."""
    if setting:
        return PROJECT_ROOT / setting
    matches = sorted(folder.glob(pattern), key=lambda path: path.stem[-15:])
    if not matches:
        raise FileNotFoundError(f"no {folder / pattern}: run {script} first")
    return matches[-1]


def score_draws(comp, grain, target, true_grains):
    """Draws comp, grain [S, K] and truth [K] -> the metrics of their one answer."""
    found = detected(comp)
    precision, recall = precision_recall(found, target)
    mean_grain = (10 ** grain.log10().nanmean(dim=0)).masked_fill(~found, float("nan"))
    return dict(precision=float(precision), recall=float(recall), tv=tv_distance(comp.mean(dim=0), target),
                grain_dex=grain_dex(mean_grain, true_grains))


def line_figure(table, ylabel, path):
    """Table with one column per method -> one line per method over the table's rows."""
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    x = range(len(table))
    for method, color in COLORS.items():
        ax.plot(x, table[method], color=color, linewidth=2, marker="o", markersize=5, label=method)
    ax.set_xticks(x, table.index)
    ax.set_xlabel(table.index.name)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline_path = find(BASELINE, CHECKPOINT_DIR, "baseline_*.json", "src.baseline.train")
    tnflow_path = find(TNFLOW_RESULTS, RESULTS_DIR, "tnflow_*", "src.test")
    print(f"baseline: {baseline_path}\nTNFlow:   {tnflow_path}")
    baseline = json.loads(baseline_path.read_text())
    tnflow = json.loads((tnflow_path / "metrics.json").read_text())
    data = SpectraDataset(PROJECT_ROOT / baseline["dataset"])
    n = len(data.splits["test"])
    if not (tnflow_path / "components.parquet").exists():
        raise ValueError(f"{tnflow_path} predates the current metrics: rerun src.test")
    if (tnflow["dataset"], tnflow["n_spectra"]) != (baseline["dataset"], n):
        raise ValueError(f"{tnflow_path} was scored on another test split")

    lookup = Lookup(data, device)
    powers = {"nearest match": 1, "smoothed lookup": baseline["power"]}
    score_rows, component_rows, pit_rows = [], [], []
    draw_rng, tie_rng = torch.Generator(device).manual_seed(SEED), np.random.default_rng(SEED)
    done = 0
    for batch in data.get("test", noise="none", shuffle=False):
        for lams, values, target, grains in zip(*(x.split(CHUNK) for x in batch)):
            log_l = lookup.log_likelihood(lams.to(device), values.to(device))
            for version, power in powers.items():
                weights = lookup.weights(log_l, power)
                comp, grain = (x.cpu() for x in lookup.sample(weights, N_SAMPLES, draw_rng))
                for i in range(len(values)):
                    draws = comp[:, i], grain[:, i], target[i], grains[i]
                    row = dict(query=done + i, version=version)
                    score_rows.append(dict(**row, n_present=int((target[i] > 0).sum()), **score_draws(*draws)))
                    component_rows += [dict(**row, **r) for r in score_components(
                        comp[:, i].mean(dim=0), detected(comp[:, i]), target[i])]
                    if version == "smoothed lookup":
                        pit_rows += [dict(query=done + i, **r) for r in score_pits(*draws, tie_rng)]
            done += len(values)
            print(f"  test {done}/{n}", end="\r")
    s, c, p = pd.DataFrame(score_rows), pd.DataFrame(component_rows), pd.DataFrame(pit_rows)
    versions = {v: dict(power=power, n_spectra=n, **{k: mean_ci(s.loc[s["version"] == v, k]) for k in SCORES})
                for v, power in powers.items()}
    table = {**versions, TNFLOW: tnflow["modes"]["mode 1"]}
    m = pd.read_parquet(tnflow_path / "modes.parquet")
    components = {**dict(list(c.groupby("version"))), TNFLOW: pd.read_parquet(tnflow_path / "components.parquet")}
    scores = {**dict(list(s.groupby("version"))), TNFLOW: m[m["mode"] == 1]}
    sizes = pd.DataFrame({name: tv_by_size(scores[name]) for name in table}).rename_axis("components present")
    recall = pd.DataFrame({name: by_proportion(components[name])["recall"] for name in table})
    recall = recall.rename_axis("true proportion")

    print(f"\nTest split: {n:,} spectra. Lookup of {len(lookup.target):,} training spectra, smoothed with power "
          f"{baseline['power']:g}")
    print_scores(table)
    print(f"  TNFlow's best mode, for the text: TV distance {score_cells(tnflow['modes']['best mode'])['TV distance']}")
    print_breakdowns(sizes, recall, "Share of the components found, by true proportion")

    out = RESULTS_DIR / f"{baseline_path.stem}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    poster = {name: {heading: r[k]["mean"] for k, heading in SCORES.items()} for name, r in table.items()}
    pd.DataFrame(poster).T.round(3).to_csv(out / "poster_table.csv")
    sizes.round(3).to_csv(out / "tv_by_size.csv")
    recall.round(3).to_csv(out / "recall_by_proportion.csv")
    line_figure(sizes, "TV distance", out / "tv_by_size.png")
    line_figure(recall, "Share found", out / "recall_by_proportion.png")
    s.to_parquet(out / "scores.parquet")
    c.to_parquet(out / "components.parquet")
    p.to_parquet(out / "pits.parquet")
    (out / "metrics.json").write_text(json.dumps(
        {"baseline": baseline_path.name, "tnflow_results": tnflow_path.name, "dataset": baseline["dataset"],
         "n_samples": N_SAMPLES, "noise": "none", "versions": versions}, indent=1))
    pit_figure({"TNFlow": pit_panels(pd.read_parquet(tnflow_path / "pits.parquet")),
                "smoothed lookup": pit_panels(p)}, out / "pit_histograms.png")
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
