"""SpectrumSample: a (wavelength, reflectance) spectrum + its composition target."""

import numpy as np


class SpectrumSample:
    """One spectrum and the mixture it came from.

    lams [D] µm · values [D] reflectance · synthetic bool · target [K] proportions summing to 1, or None
    when unlabelled (real spectra) · grains [K] µm per component (NaN where unknown), None with no target.
    """

    def __init__(self, lams, values, target=None, synthetic=False, grains=None):
        self.lams = np.asarray(lams, dtype=np.float32)
        self.values = np.asarray(values, dtype=np.float32)
        self.synthetic = bool(synthetic)
        assert self.lams.shape == self.values.shape, \
            f"lams ({self.lams.shape}) and values ({self.values.shape}) length mismatch"
        self.target = self.grains = None
        if target is not None:
            self.target = np.asarray(target, dtype=np.float32)
            if grains is None:
                grains = np.full(self.target.shape, np.nan, dtype=np.float32)
            self.grains = np.asarray(grains, dtype=np.float32)
            assert self.grains.shape == self.target.shape, \
                f"grains ({self.grains.shape}) and target ({self.target.shape}) length mismatch"

    @property
    def labelled(self):
        return self.target is not None

    def __repr__(self):
        kind = "synthetic" if self.synthetic else "real"
        return f"SpectrumSample({kind}, D={len(self.values)})"
