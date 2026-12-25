"""Miscellaneous published spectra (e.g. Pholus) -> unlabelled SpectrumSamples (apply-time only)."""

import numpy as np

from src.config import DATA_DIR as DATA_ROOT
from src.data_utils.spectrum_sample import SpectrumSample

DATA_DIR = DATA_ROOT / "other_objects"


def _paths():
    return sorted(DATA_DIR.glob("*.txt"))


def designations():
    """Object designation per spectrum, index-aligned with ``process()`` (list[str])."""
    return [p.stem for p in _paths()]


def process():
    """Returns: list[SpectrumSample] (real, unlabelled: no target)."""
    samples = []
    for path in _paths():
        arr = np.loadtxt(path, comments="#", usecols=(0, 1))
        samples.append(SpectrumSample(arr[:, 0], arr[:, 1], synthetic=False))
    print(f"  other_objects: {len(samples)} samples")
    return samples
