"""CO2 / CO detection on JWST spectra vs. what part of the spectrum TNFlow is given.

Two experiments, each recording the share of posterior draws in which each component is present
(> PRESENT_THRESH):

1. 1995 TL8: the whole spectrum, ranges narrowing onto the CO2 / CO bands, and the whole spectrum with the
   large feature at 2.7 µm (CUT, 2.6-3.6 µm) removed.
2. Sweep: other DiSCo-TNOs spectra with strong CO2 and CO bands (SWEEP), each whole and with CUT removed.
   Plots are compact.

TNFlow normalizes reflectance at 0.9 µm (src/model/tokenizer.py) and falls back to the nearest channel when
0.9 µm is missing, so every run also passes the 0.85-0.95 µm points, used for normalization only.

Writes, into tex_files/figures/:
    detection_1995TL8_<full|lo-hi|no2.7>.png/.tex   experiment 1 (plot, bands marked / table)
    sweep_<obj>_<full|no2.7>.png/.tex               experiment 2

Run from the project root:  python -m src.evaluation.detection_windows
"""

import warnings

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import config  # noqa: E402
from src.data_utils.processing import jwst  # noqa: E402
from src.model.grain import PRESENT_THRESH  # noqa: E402
from src.model.tnflow import load  # noqa: E402

warnings.filterwarnings("ignore")

CHECKPOINT = "medium_synthetic_spectra_20261104-063943.pt"
N_SAMPLES = 5000
NORM_PAD = (0.85, 0.95)        # always passed, for the 0.9 µm normalization
MIN_SHARE = 0.01               # list components present in at least 1% of draws
BANDS = [(4.27, r"CO$_2$"), (4.39, r"$^{13}$CO$_2$"), (4.675, "CO")]
CUT = (2.6, 3.6)               # the large feature at 2.7 µm, removed in the "no2.7" runs
OBJECT = "1995TL8"
WINDOWS = [None, (2.0, 5.0), (3.0, 5.0), (4.0, 5.0)]   # None = whole spectrum
# strong CO2 and CO bands (local-continuum significance >= 9 sigma for CO2, >= 16 sigma for CO)
SWEEP = ["2004PF115", "2010VZ98", "2007JF43", "2002TC302", "2005RN43", "HUYA", "2007UK126", "2005TB190"]
OUT = config.PROJECT_ROOT / "tex_files" / "figures"
TEX_NAMES = {"CO2": r"CO$_2$", "H2O": r"H$_2$O", "N2": r"N$_2$", "CH4": r"CH$_4$", "CH3OH": r"CH$_3$OH",
             "C2H6": r"C$_2$H$_6$", "C2H4": r"C$_2$H$_4$", "C2H2": r"C$_2$H$_2$", "NH3": r"NH$_3$",
             "AC": "amorphous C", "TTH": "Titan tholin", "TrT": "Triton tholin", "IT": "ice tholin"}


def plot(lam, R, err, lo, hi, path, cut=None, compact=False):
    """Plain spectrum over [lo, hi] with BANDS marked; ``cut`` (µm range) is shaded and drawn in grey."""
    m = (lam >= lo) & (lam <= hi)
    fig, ax = plt.subplots(figsize=(3.2, 1.7) if compact else (5.2, 2.6))
    fs = 6 if compact else 7
    ax.fill_between(lam[m], R[m] - err[m], R[m] + err[m], color="0.8", lw=0)
    if cut is None:
        ax.plot(lam[m], R[m], "k", lw=0.8)
    else:
        out = (lam >= cut[0]) & (lam <= cut[1])
        ax.plot(lam[m], np.where(out, np.nan, R)[m], "k", lw=0.8)
        ax.plot(lam[m & out], R[m & out], color="0.7", lw=0.8)
        ax.axvspan(*cut, color="0.9", lw=0, zorder=0)
        ax.text(sum(cut) / 2, 0.97, "removed", transform=ax.get_xaxis_transform(), fontsize=fs, va="top",
                ha="center", color="0.4")
    last, row = -np.inf, 0
    for x, name in BANDS:
        if not lo <= x <= hi or (compact and "13" in name):   # compact plots: CO2 and CO only
            continue
        ax.axvline(x, color="tab:red", ls=":", lw=0.8)
        row = row + 1 if x - last < 0.1 * (hi - lo) else 0   # stagger labels that would collide
        ax.text(x + 0.01 * (hi - lo), 0.97 - 0.09 * row, name, transform=ax.get_xaxis_transform(), fontsize=fs,
                va="top", color="tab:red")
        last = x
    ax.set_xlim(lo, hi)
    bottom = 0.0 if R[m].min() < 0.3 * R[m].max() else ax.get_ylim()[0]   # deep bands: from zero
    top = np.nanmax(R[m] + err[m])
    ax.set_ylim(bottom, top + 0.25 * (top - bottom))                       # headroom for the band labels
    ax.set_xlabel("wavelength (µm)", fontsize=fs + 1); ax.set_ylabel("reflectance", fontsize=fs + 1)
    ax.tick_params(labelsize=fs)
    fig.tight_layout(pad=0.3 if compact else 1.08); fig.savefig(path, dpi=200); plt.close(fig)


def table(names, share, path):
    """LaTeX tabular: components present in >= MIN_SHARE of draws, most frequent first."""
    rows = [(TEX_NAMES.get(names[k], names[k]), share[k]) for k in np.argsort(-share) if share[k] >= MIN_SHARE]
    lines = [r"\begin{tabular}{lr}", r"\toprule", r"Component & Draws \\", r"\midrule"]
    lines += [f"{n} & {100 * s:.0f}\\% \\\\" for n, s in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def detect(model, lam, R, keep):
    """Share of posterior draws [K] containing each component, given the channels in ``keep``."""
    keep = (keep | (lam >= NORM_PAD[0]) & (lam <= NORM_PAD[1])) & np.isfinite(R)
    comp, _ = model.posterior(R[keep], lam[keep], seed=config.SEED).sample(N_SAMPLES)
    return (comp.numpy() > PRESENT_THRESH).mean(0)


def spectrum(obj):
    """(lam, R, err) of one JWST object."""
    names = jwst.designations()
    sample = jwst.process()[names.index(obj)]
    lam, R = np.asarray(sample.lams, float), np.asarray(sample.values, float)
    raw = np.loadtxt(next(p for p in jwst._paths() if p.name.startswith(obj + "_")))
    return lam, R, np.interp(lam, raw[:, 0], raw[:, 2])


def run(model, lam, R, err, stem, keep, lo, hi, cut=None, compact=False):
    share = detect(model, lam, R, keep)
    plot(lam, R, err, lo, hi, OUT / f"{stem}.png", cut=cut, compact=compact)
    table(model.components, share, OUT / f"{stem}.tex")
    print(f"{stem:28s} " + ", ".join(f"{model.components[k]} {100 * share[k]:.0f}%"
                                      for k in np.argsort(-share) if share[k] >= MIN_SHARE), flush=True)


def main():
    model = load(config.PROJECT_ROOT / CHECKPOINT)

    lam, R, err = spectrum(OBJECT)
    removed = (lam >= CUT[0]) & (lam <= CUT[1])
    for window in WINDOWS:
        lo, hi = window or (lam.min(), lam.max())
        stem = f"detection_{OBJECT}_" + ("full" if window is None else f"{lo:.1f}-{hi:.1f}")
        run(model, lam, R, err, stem, (lam >= lo) & (lam <= hi), lo, hi)
    run(model, lam, R, err, f"detection_{OBJECT}_no2.7", ~removed, lam.min(), lam.max(), cut=CUT)

    for obj in SWEEP:
        lam, R, err = spectrum(obj)
        removed = (lam >= CUT[0]) & (lam <= CUT[1])
        lo, hi = np.nanmin(lam), np.nanmax(lam)
        run(model, lam, R, err, f"sweep_{obj}_full", np.ones_like(removed), lo, hi, compact=True)
        run(model, lam, R, err, f"sweep_{obj}_no2.7", ~removed, lo, hi, cut=CUT, compact=True)


if __name__ == "__main__":
    main()
