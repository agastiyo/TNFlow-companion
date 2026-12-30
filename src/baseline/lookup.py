"""The lookup baseline: a posterior made of training spectra, each weighted by its likelihood.

    lookup = Lookup(data, device)                        # holds the train split
    log_l = lookup.log_likelihood(lams, values)          # [B, N], one per input and training spectrum
    weights = lookup.weights(log_l, power)               # [B, N], each row sums to 1
    comp, grain = lookup.sample(weights, 500, rng)       # [S, B, K] each, like TNFlow's draws

Likelihood: the training noise (mult_add, src/dataset.py), so each channel is Gaussian around the training
spectrum. What TNFlow isn't told, the lookup isn't either:
  - the noise levels are averaged over their training prior
  - the overall brightness is fitted, separately for every training spectrum
As in most spectral fits, the error bars come from the observed spectrum, not from the model.

Smoothing: a training spectrum's weight is likelihood ** power. At power 1 (the true likelihood) the closest
training spectrum takes nearly all the weight; a smaller power spreads it over more of them.
src.baseline.train chooses the power.
"""

import math

import torch

from src.dataset import ADD_MAX, LAM_REF, SIGMA0_MAX

LAM_RANGE = (0.700, 5.095)    # µm: the channels TNFlow reads
N_ANGLES = 16                 # steps in the balance between multiplicative and additive noise


class Lookup:
    def __init__(self, data, device):
        rows = data.splits["train"]
        lams = torch.tensor(data.lams[data.offsets[rows[0]]:data.offsets[rows[0] + 1]])
        self.lams = lams
        self.channels = (lams >= LAM_RANGE[0] - 1e-4) & (lams <= LAM_RANGE[1] + 1e-4)
        spectra = torch.from_numpy(data.values.reshape(-1, len(lams))[rows])[:, self.channels]
        self.spectra = spectra.double().to(device)       # float32 rounding would show at power 1
        self.squares = self.spectra ** 2
        self.target = torch.from_numpy(data.target[rows]).to(device)
        self.grains = torch.from_numpy(data.grains[rows]).to(device)

    def log_likelihood(self, lams, values):
        """lams, values [B, L] on the training grid -> [B, N], up to a constant per input."""
        if not torch.allclose(lams.cpu(), self.lams.expand_as(lams)):
            raise ValueError("the lookup needs spectra on the training wavelength grid")
        y = values[:, self.channels].double()
        lam = lams[:, self.channels].double()
        median = y.median(dim=1, keepdim=True).values
        n = y.shape[1]
        # The two noise levels are half-normal: σ0 = SIGMA0_MAX·r·cos(t), a = ADD_MAX·r·sin(t), with t uniform
        # on (0, π/2) and p(r) ∝ r·exp(-r²/2).
        per_angle = []
        for i in range(N_ANGLES):
            t = (i + 0.5) / N_ANGLES * math.pi / 2
            var = (SIGMA0_MAX * math.cos(t) * y) ** 2 * lam / LAM_REF + (ADD_MAX * math.sin(t) * median) ** 2
            # χ² (for r = 1) at the best-fitting brightness
            cross, square = (y / var) @ self.spectra.T, (1 / var) @ self.squares.T
            chi2 = ((y ** 2 / var).sum(dim=1, keepdim=True) - cross ** 2 / square).clamp(min=1e-9)
            # Average over r: the integrand is a narrow peak in log r, so take its height times its width
            r2 = 2 * chi2 / (n - 2 + ((n - 2) ** 2 + 4 * chi2).sqrt())
            peak = -(n - 2) / 2 * r2.log() - chi2 / (2 * r2) - r2 / 2 - (chi2 / r2 + r2).log() / 2
            per_angle.append(peak - var.log().sum(dim=1, keepdim=True) / 2)
        return torch.stack(per_angle).logsumexp(dim=0)

    @staticmethod
    def weights(log_likelihood, power):
        """[B, N] log-likelihoods -> [B, N] weights, likelihood ** power, summing to 1 for each input."""
        return (power * log_likelihood).softmax(dim=1)

    def sample(self, weights, n_samples, rng):
        """[B, N] weights -> n_samples training spectra per input: composition, grain [S, B, K]."""
        picks = torch.multinomial(weights, n_samples, replacement=True, generator=rng).T
        return self.target[picks], self.grains[picks]
