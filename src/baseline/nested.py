"""NestedSampler: a classical baseline for TNFlow -- nested sampling of the Shkuratov forward model.

Same input and output as TNFlow (src/model/tnflow.py), so everything downstream works unchanged:

    sampler = NestedSampler(["CO2", "H2O", "CH3OH", "AC", "TTH", "CO"], n_effective=5000)
    post = sampler.posterior(spec, lams)   # runs the nested sampler once (minutes)
    comp, grain = post.sample(5000)        # (5000, K), (5000, K) tensors, like TNFlow's

Sampling   dynamic nested sampling (dynesty) with all extra live points spent on the posterior,
           run until the weighted samples hold ``n_effective`` effectively independent draws
           (Kish ESS). ``sample(n)`` then returns n equal-weight draws; ask for n <= n_effective
           so the draws are (nearly) distinct, as TNFlow's are.

Model      θ = (composition c on the K-simplex, grain g_k µm, porosity φ, noise levels σ0 and a,
           scale s); the porosity, noise levels and scale are fitted but not reported.
Prior      the generator's (src/simulator/generate.py): c flat Dirichlet, g_k log-uniform in
           [5, 100] µm, φ uniform in [0, 0.7]; σ0, a half-normal with the training-noise scales
           (src/dataset.py); s log-uniform in [SCALE_MIN, SCALE_MAX].
Likelihood exactly the mult_add training noise. For fixed σ0 and a each channel is Gaussian,
               R_obs,i ~ N(R_i, (R_i·σ0)²·λ_i / LAM_REF + (a·median(R))²),   R = s · Shkuratov(c, g, φ),
           on absolute reflectance (the noise is added before TNFlow's tokenizer normalizes). The
           free scale s drops the absolute albedo level, which TNFlow never sees either.
"""

import warnings

import dynesty
import numpy as np
import torch
from dynesty.utils import resample_equal
from scipy.special import ndtri

from src.config import SEED
from src.dataset import ADD_MAX, LAM_REF, SIGMA0_MAX
from src.model.grain import PRESENT_THRESH
from src.simulator.forward import COMPONENT_LIBRARY, WAVELENGTHS, load_optical_constants, simulate

# Priors of the SDOC corpus the compared model was trained on (formerly in src/simulator/generate.py)
GRAIN_MIN_UM, GRAIN_MAX_UM = 5.0, 100.0
POROSITY_MIN, POROSITY_MAX = 0.0, 0.7

N_EFFECTIVE = 5000              # target posterior ESS: how many independent draws a run yields
NLIVE = 500                     # live points of the initial (baseline) run
DLOGZ = 0.5                     # initial run stops when the remaining evidence is below this
SCALE_MIN, SCALE_MAX = 0.01, 100.0  # wide: real spectra have arbitrary normalization
VAR_FLOOR = 1e-12               # numerical floor on the per-channel variance; not a design knob
BAD_LOGL = -1e300               # non-finite spectra (no real Shkuratov albedo) are outside the prior


class NestedSampler:
    """Shkuratov forward model + dynesty nested sampling over composition, grain, porosity, noise.

    θ layout (dynesty's samples): [c_1 .. c_{K-1}, log10 g_1 .. log10 g_K, φ, σ0, a, log10 s];
    c_K = 1 − Σ c_free.
    """

    def __init__(self, components, n_effective=N_EFFECTIVE, nlive=NLIVE, dlogz=DLOGZ):
        missing = [c for c in components if c not in COMPONENT_LIBRARY]
        if missing:
            raise ValueError(f"no optical constants for {missing}; the forward model covers "
                             f"{list(COMPONENT_LIBRARY)}")
        self.components = list(components)
        self.k = len(self.components)
        self.ndim = 2 * self.k + 3
        self.n_effective, self.nlive, self.dlogz = n_effective, nlive, dlogz
        self.ocs = load_optical_constants(self.components)

    def __repr__(self):
        return f"NestedSampler(K={self.k}, n_effective={self.n_effective}, nlive={self.nlive})"

    def _prior_transform(self, u):
        """Unit cube [ndim] -> θ [ndim]."""
        k = self.k
        theta = np.empty(self.ndim)
        # flat Dirichlet by stick-breaking: v_i ~ Beta(1, K−1−i), inverse CDF 1 − (1 − u)^(1/b)
        rest = 1.0
        for i in range(k - 1):
            v = 1.0 - (1.0 - u[i]) ** (1.0 / (k - 1 - i))
            theta[i] = v * rest
            rest -= theta[i]
        lo, hi = np.log10(GRAIN_MIN_UM), np.log10(GRAIN_MAX_UM)
        theta[k - 1:2 * k - 1] = lo + u[k - 1:2 * k - 1] * (hi - lo)
        theta[2 * k - 1] = POROSITY_MIN + u[2 * k - 1] * (POROSITY_MAX - POROSITY_MIN)
        theta[2 * k] = SIGMA0_MAX * ndtri((1.0 + u[2 * k]) / 2.0)          # half-normal
        theta[2 * k + 1] = ADD_MAX * ndtri((1.0 + u[2 * k + 1]) / 2.0)     # half-normal
        theta[2 * k + 2] = np.log10(SCALE_MIN) + u[2 * k + 2] * np.log10(SCALE_MAX / SCALE_MIN)
        return theta

    def _unpack(self, theta):
        """θ [..., ndim] -> (comp [..., K], grain µm [..., K], φ, σ0, a, s)."""
        k = self.k
        free = theta[..., :k - 1]
        comp = np.concatenate([free, 1.0 - free.sum(-1, keepdims=True)], axis=-1)
        grain = 10.0 ** theta[..., k - 1:2 * k - 1]
        return (comp, grain, theta[..., 2 * k - 1], theta[..., 2 * k], theta[..., 2 * k + 1],
                10.0 ** theta[..., 2 * k + 2])

    def _loglike(self, theta, R_obs, lams):
        comp, grain, porosity, sigma0, a, s = self._unpack(theta)
        R = simulate(self.components, comp, grain, porosity, ocs=self.ocs)
        if not np.isfinite(R).all():
            return BAD_LOGL
        R = s * np.interp(lams, WAVELENGTHS, R)
        var = np.maximum((R * sigma0) ** 2 * lams / LAM_REF + (a * np.median(R)) ** 2, VAR_FLOOR)
        return float(-0.5 * np.sum((R_obs - R) ** 2 / var + np.log(2.0 * np.pi * var)))

    def posterior(self, spec, lams, seed=SEED):
        """spec, lams: ndarray|Tensor [L] -> NestedPosterior (runs the nested sampler once).

        Runs until the posterior ESS reaches ``n_effective``. ``seed`` seeds the sampler and the
        posterior's resampling, so the draws are reproducible.
        """
        R_obs = np.asarray(spec, dtype=float)
        lams = np.asarray(lams, dtype=float)
        rng = np.random.default_rng(seed)
        ns = dynesty.DynamicNestedSampler(self._loglike, self._prior_transform, self.ndim,
                                          logl_args=(R_obs, lams), rstate=rng)
        ns.run_nested(nlive_init=self.nlive, dlogz_init=self.dlogz,
                      wt_kwargs={"pfrac": 1.0},
                      stop_kwargs={"pfrac": 1.0, "target_n_effective": self.n_effective},
                      print_progress=False)
        return NestedPosterior(self, ns.results, rng)


class NestedPosterior:
    """The posterior q(c, g | x) for one spectrum, as nested-sampling draws. Sample it as often as you like."""

    def __init__(self, sampler, results, rng):
        self.sampler = sampler
        self.results = results                      # dynesty Results (weighted θ samples)
        weights = results.importance_weights()
        self.ess = float(1.0 / np.sum(weights ** 2))   # Kish effective sample size
        self.logz = float(results.logz[-1])
        self.n_calls = int(np.sum(results.ncall))
        self.rng = rng
        # systematic resampling: each weighted sample appears floor/ceil(w·N) times
        self.equal = resample_equal(results.samples, weights, rng)

    def __repr__(self):
        return (f"NestedPosterior(K={self.sampler.k}, ess={self.ess:.0f}, "
                f"logz={self.logz:.1f}, calls={self.n_calls})")

    def sample(self, n_samples: int = 2000):
        """n_samples -> (composition [n, K] summing to 1, grain [n, K] µm, NaN where absent).

        A random subset of the equal-weight samples (drawn without replacement while there are
        enough); porosity, noise and scale are dropped. Past the ESS the draws start repeating.
        """
        if n_samples > self.ess:
            warnings.warn(f"{n_samples} draws requested but the posterior ESS is {self.ess:.0f}; "
                          f"raise n_effective for independent draws")
        idx = self.rng.choice(len(self.equal), size=n_samples, replace=n_samples > len(self.equal))
        comp, grain, *_ = self.sampler._unpack(self.equal[idx])
        comp = torch.as_tensor(comp, dtype=torch.float32)
        grain = torch.as_tensor(grain, dtype=torch.float32)
        return comp, grain.masked_fill(comp <= PRESENT_THRESH, float("nan"))
