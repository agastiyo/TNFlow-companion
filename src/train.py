"""Train TNFlow. Edit the settings below, then run from the project root:

    python -m src.train

Every epoch trains on the train split (shuffled, freshly noised), scores the val split (noised,
unshuffled), and steps the learning rate on the val loss. The loss is the composition NLL plus the
grain NLL. Each epoch reports, for train and val, the average loss, precision and recall. A
component counts as found when more than half of N_SAMPLES composition draws contain it: src.test scores the
posterior modes instead, but fitting them takes ~0.1 s per spectrum, hours per epoch.

Two files per run, both named tnflow_<dataset>_<timestamp>:
    checkpoints/<name>.pt    rewritten every epoch: the best-val weights so far and the six curves
    checkpoints/<name>.log   everything the run prints, verbatim (the in-place batch counter excepted)
"""

import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from src.config import PROJECT_ROOT, SEED
from src.dataset import SpectraDataset
from src.evaluation.metrics import detected, precision_recall
from src.model.tnflow import TNFlow

# --- settings ------------------------------------------------------------------------------
START_CHECKPOINT = None             # a checkpoint to start from, or None for a fresh model
DATASET = "data/train/synthetic_spectra.parquet"
NOISE = "mult_add"
EPOCHS = 1000
LR = 1e-3
LR_FACTOR = 0.5                     # ReduceLROnPlateau on the val loss
LR_PATIENCE = 10
MIN_LR = 1e-6
GRAD_CLIP = 5.0
N_SAMPLES = 100                     # composition draws per spectrum for precision and recall
# -------------------------------------------------------------------------------------------

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"


class Tee:
    """A text stream that writes to the terminal and to a log file."""

    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, text):
        self.terminal.write(text)
        self.log.write(text)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def run_epoch(model, data, split, device, optimizer=None):
    """One pass over a split -> (average loss, precision, recall). Trains when given an optimizer."""
    training = optimizer is not None
    model.train(training)
    n_split = len(data.splits[split])
    total, precision, recall, n = 0.0, 0.0, 0.0, 0
    with torch.set_grad_enabled(training):
        for batch in data.get(split, noise=NOISE, shuffle=training):
            lams, values, target, grains = (x.to(device) for x in batch)
            context = model.encode(lams, values)
            comp_nll, grain_nll = model.nll(context, target, grains)
            loss = comp_nll + grain_nll
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
            comp = model.composition.sample(context.detach(), N_SAMPLES)
            p, r = precision_recall(detected(comp), target)
            precision += p.sum().item()
            recall += r.sum().item()
            total += loss.item() * len(values)
            n += len(values)
            if training:
                progress(f"  {split} {n:,}/{n_split:,} | loss {total / n:8.3f}")
    progress("")
    return total / n, precision / n, recall / n


def progress(text):
    """In-place counter on the terminal only (not the log); "" clears it."""
    terminal = getattr(sys.stdout, "terminal", sys.stdout)
    terminal.write("\r" + text.ljust(60) + "\r")
    terminal.flush()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    name = f"tnflow_{Path(DATASET).stem}_{datetime.now():%Y%m%d-%H%M%S}"
    path, log_path = CHECKPOINT_DIR / f"{name}.pt", CHECKPOINT_DIR / f"{name}.log"

    terminal = sys.stdout
    with open(log_path, "w", buffering=1) as log:
        sys.stdout = Tee(terminal, log)
        try:
            train(device, path)
        finally:
            sys.stdout = terminal
    print(f"log -> {log_path}")


def train(device, path):
    print(f"TNFlow training | {datetime.now():%Y-%m-%d %H:%M:%S} | device {device}")
    print(f"dataset {DATASET} | start {START_CHECKPOINT} | noise {NOISE} | "
          f"epochs {EPOCHS} | lr {LR} (x{LR_FACTOR} after {LR_PATIENCE} flat epochs, min {MIN_LR}) | "
          f"grad clip {GRAD_CLIP} | metric draws {N_SAMPLES} | seed {SEED}")

    # dataset: its components (names and order) fix the model's K
    data = SpectraDataset(PROJECT_ROOT / DATASET)

    # model
    model = TNFlow(data.components).to(device)
    if START_CHECKPOINT:
        state = torch.load(PROJECT_ROOT / START_CHECKPOINT, map_location=device)
        if state["components"] != data.components:
            raise ValueError(f"{START_CHECKPOINT} components {state['components']} differ from "
                             f"{DATASET} components {data.components}")
        model.load_state_dict(state["model_state_dict"])
    else:
        # scale the grain flow to the train split's present components with a known grain
        rows = data.splits["train"]
        target, grains = data.target[rows], data.grains[rows]
        model.grain.set_scale(grains[(target > 0) & np.isfinite(grains)])

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=LR_FACTOR, patience=LR_PATIENCE, min_lr=MIN_LR)
    print(f"checkpoint -> {path}")

    curves = {f"{split}_{key}": [] for split in ("train", "val") for key in ("loss", "precision", "recall")}
    best_loss, best_epoch, best_state = float("inf"), None, None
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        train_scores = run_epoch(model, data, "train", device, optimizer)
        val_scores = run_epoch(model, data, "val", device)
        val_loss = val_scores[0]
        scheduler.step(val_loss)
        for key, value in zip(curves, train_scores + val_scores):
            curves[key].append(value)
        print(f"Epoch {epoch}/{EPOCHS} | "
              "train loss {:8.3f} precision {:6.1%} recall {:6.1%} | ".format(*train_scores) +
              "val loss {:8.3f} precision {:6.1%} recall {:6.1%} | ".format(*val_scores) +
              f"lr {optimizer.param_groups[0]['lr']:.1e} | {time.time() - t0:.0f}s")

        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"  new best val loss {best_loss:.3f}")
        torch.save({"model_state_dict": best_state, "components": data.components,
                    "dataset": DATASET, "epoch": best_epoch, **curves}, path)

    print(f"Done. Best val loss {best_loss:.3f} at epoch {best_epoch} -> {path}")


if __name__ == "__main__":
    main()
