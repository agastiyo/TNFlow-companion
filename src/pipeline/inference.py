"""Run TNFlow on one spectrum. From the project root:

    python -m src.pipeline.inference                 choose from a menu
    python -m src.pipeline.inference <name>          a JWST or other object, by name or part of it
    python -m src.pipeline.inference mixture         a generated spectrum of the MIXTURE below

Prints the posterior modes, proportions and grain sizes, saves a figure to results/inference/<name>.png
and opens it. Runs on the CPU. Only spectra covering the model's 0.700-5.095 µm are offered, which
leaves out Pholus and Quaoar.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # torch and scikit-learn can deadlock on macOS otherwise

import sys  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.config import PROJECT_ROOT, SEED  # noqa: E402
from src.data_utils.processing import jwst, other_objects  # noqa: E402
from src.data_utils.spectrum_sample import SpectrumSample  # noqa: E402
from src.evaluation import plots, report  # noqa: E402
from src.model.tnflow import load  # noqa: E402
from src.model.tokenizer import EDGE_TOL, GRID  # noqa: E402

# --- settings ------------------------------------------------------------------------------
CHECKPOINT = "checkpoints/tnflow_synthetic_spectra_20261224-020505.pt"
N_SAMPLES = 5000                    # posterior draws

# "mixture": component -> (proportion, grain size µm). Proportions must sum to 1. Each component uses
# its first optical-constant file.
MIXTURE = {
    "H2O": (0.6, 30.0),
    "CO2": (0.3, 20.0),
    "AC": (0.1, 10.0),
}
POROSITY = 0.5
# -------------------------------------------------------------------------------------------

OUT_DIR = PROJECT_ROOT / "results" / "inference"


def real_spectra():
    """{name: SpectrumSample} for every real spectrum that covers the model's wavelength range."""
    spectra = {}
    for source in (jwst, other_objects):
        spectra.update(zip(source.designations(), source.process()))
    return {name: s for name, s in spectra.items()
            if s.lams[0] <= GRID[0] + EDGE_TOL and s.lams[-1] >= GRID[-1] - EDGE_TOL}


def mixture_spectrum(components):
    """The MIXTURE as a labelled SpectrumSample, made with the training generator's physics."""
    from src.data_utils.training_data_generator import GRID as LAMS, load_library, shkuratov
    names = list(MIXTURE)
    proportions, grains = np.array(list(MIXTURE.values())).T
    if not set(names) <= set(components) or not np.isclose(proportions.sum(), 1.0):
        raise SystemExit(f"MIXTURE needs proportions that sum to 1, over components in {components}")
    library = load_library(names)
    n, k = (np.stack([getattr(library[c][0], a) for c in names]) for a in ("n", "k"))
    R = shkuratov(LAMS, n, k, proportions, grains, POROSITY)
    if not np.isfinite(R).all():
        raise SystemExit("this MIXTURE and POROSITY have no valid Shkuratov spectrum; change them")

    true_comp = np.zeros(len(components), dtype=np.float32)
    true_grains = np.full(len(components), np.nan, dtype=np.float32)
    rows = [components.index(c) for c in names]
    true_comp[rows], true_grains[rows] = proportions, grains
    return SpectrumSample(LAMS, R, true_comp, synthetic=True, grains=true_grains)


def choose(names):
    """Print the names in columns and ask for one, by number or by (part of) its name."""
    width = max(map(len, names)) + 7
    for i in range(0, len(names), 4):
        print("".join(f"[{j:2d}] {names[j]}".ljust(width) for j in range(i, min(i + 4, len(names)))))
    return input("Spectrum (number or name): ").strip()


def find(query, names):
    """A menu number, an exact name or a unique part of a name -> the name."""
    if query in names:
        return query
    if query.isdigit() and int(query) < len(names):
        return names[int(query)]
    matches = [n for n in names if query and query.lower() in n.lower()]
    if len(matches) == 1:
        return matches[0]
    raise SystemExit(f"{query!r} matches {', '.join(matches) or 'no spectrum'}; give one name")


def main():
    model = load(PROJECT_ROOT / CHECKPOINT)
    spectra = real_spectra()
    names = [*spectra, "mixture"]
    name = find(sys.argv[1] if len(sys.argv) > 1 else choose(names), names)
    sample = mixture_spectrum(model.components) if name == "mixture" else spectra[name]

    comp, grain = model.sample(sample.lams, sample.values, N_SAMPLES, seed=SEED)
    windows, weights = model.attention(sample.lams, sample.values)

    print(f"\n===== {name} =====\n")
    report.print_modes(comp, grain, model.components, sample.target, sample.grains)
    print()
    report.print_marginals(comp, model.components, true=sample.target, n=8)
    print()
    report.print_grains(comp, grain, model.components, true_grains=sample.grains, n=8)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.png"
    plots.summary(name, sample, windows, weights, comp, grain, model.components).savefig(path, dpi=150)
    print(f"\nfigure -> {path}")
    plt.show()


if __name__ == "__main__":
    main()
