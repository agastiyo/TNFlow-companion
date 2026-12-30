"""Choose the lookup baseline's power on the val split. Edit the settings below, then run from the project root:

    python -m src.baseline.train

The lookup itself has nothing to train: it is the train split (src/baseline/lookup.py). Every power is scored on
every val spectrum (clean, as in testing), and the one whose mean composition has the lowest TV distance to the
truth wins. Calibration plays no part in the choice, so the test PIT stays a fair check of it.

Writes checkpoints/baseline_<dataset>_<timestamp>.json: the chosen power and every power's scores.
"""

import json
from datetime import datetime
from pathlib import Path

import torch

from src.baseline.lookup import Lookup
from src.config import PROJECT_ROOT
from src.dataset import SpectraDataset
from src.evaluation.metrics import precision_recall
from src.model.grain_flow import PRESENT_THRESH

# --- settings ------------------------------------------------------------------------------
DATASET = "data/train/synthetic_spectra.parquet"
POWERS = (1, 0.3, 0.1, 0.05, 0.03, 0.02, 0.015, 0.01, 0.007, 0.005, 0.003, 0.002, 0.001)
CHUNK = 128                         # spectra scored at once; lower it if the GPU runs out of memory
# -------------------------------------------------------------------------------------------

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = SpectraDataset(PROJECT_ROOT / DATASET)
    lookup = Lookup(data, device)
    composition = lookup.target.double()
    contains = (lookup.target > PRESENT_THRESH).double()

    keys = ("tv", "precision", "recall")
    totals = torch.zeros(len(POWERS), len(keys), dtype=torch.float64)
    done, n = 0, len(data.splits["val"])
    for batch in data.get("val", noise="none", shuffle=False):
        for lams, values, target, _ in zip(*(x.to(device).split(CHUNK) for x in batch)):
            log_l = lookup.log_likelihood(lams, values)
            for i, power in enumerate(POWERS):
                weights = lookup.weights(log_l, power)
                tv = 0.5 * (weights @ composition - target).abs().sum(dim=1)
                scores = tv, *precision_recall(weights @ contains > 0.5, target)
                totals[i] += torch.stack([s.double().sum() for s in scores]).cpu()
            done += len(values)
            print(f"  val {done}/{n}", end="\r")
    scores = [dict(power=p, **dict(zip(keys, row))) for p, row in zip(POWERS, (totals / n).tolist())]
    best = min(scores, key=lambda s: s["tv"])

    print(f"\n  {'power':>7s} {'TV distance':>12s} {'precision':>10s} {'recall':>7s}")
    for s in scores:
        print(f"  {s['power']:7g} {s['tv']:12.4f} {s['precision']:10.1%} {s['recall']:7.1%}"
              + ("  <- best" if s is best else ""))
    if best["power"] in (min(POWERS), max(POWERS)):
        print("  the best power is at the edge of POWERS: widen the range")

    path = CHECKPOINT_DIR / f"baseline_{Path(DATASET).stem}_{datetime.now():%Y%m%d-%H%M%S}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"power": best["power"], "dataset": DATASET, "n_val": n, "scores": scores}, indent=1))
    print(f"baseline -> {path}")


if __name__ == "__main__":
    main()
