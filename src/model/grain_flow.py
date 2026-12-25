"""GrainFlow: q(g_k | h, c, k), the posterior over each component's grain size.

One 1-D neural spline flow shared by all K components. For every (spectrum, component) pair it sees
the context h, the composition c and a learned embedding of the component k. It works on
z = (log10(g / µm) − log_mean) / log_std; ``set_scale`` fixes the two constants before training, and
they are saved in the checkpoint.
"""

import torch
import torch.nn as nn
import zuko

GRAIN_EPS = 1e-6        # floor for log10 on a grain size
PRESENT_THRESH = 0.01   # a composition draw "contains" component k when c_k exceeds this


class GrainFlow(nn.Module):
    """Neural spline flow over log10 grain size, one value per (spectrum, component) pair."""

    def __init__(self, n_components: int, context: int, embed_dim: int, **flow_kwargs):
        super().__init__()
        self.embed = nn.Embedding(n_components, embed_dim)
        self.flow = zuko.flows.NSF(features=1, context=context + n_components + embed_dim, **flow_kwargs)
        self.register_buffer("log_mean", torch.tensor(0.0))
        self.register_buffer("log_std", torch.tensor(1.0))

    def set_scale(self, grains):
        """Set log_mean and log_std from the known grain sizes (µm, 1-D) of the training split."""
        log_grain = torch.as_tensor(grains, dtype=torch.float64).log10()
        self.log_mean.fill_(log_grain.mean().item())
        self.log_std.fill_(log_grain.std(correction=0).item())

    def _condition(self, context, comp):
        """context [B or 1, d_model], comp [B, K] -> flow input for every pair [B, K, d_model + K + embed]."""
        b, k = comp.shape
        return torch.cat([context.unsqueeze(1).expand(b, k, -1), comp.unsqueeze(1).expand(b, k, -1),
                          self.embed.weight.expand(b, k, -1)], dim=-1)

    def log_prob(self, context, comp, grains):
        """context [B, d_model], true comp [B, K], true grains [B, K] µm (NaN = unknown)
        -> log-density [P], one per pair whose component is present with a known grain."""
        known = (comp > 0) & torch.isfinite(grains)
        if not known.any():
            return context.new_zeros(0)      # the spline flow cannot score an empty batch
        z = (grains[known].clamp(min=GRAIN_EPS).log10() - self.log_mean) / self.log_std
        return self.flow(self._condition(context, comp)[known]).log_prob(z.unsqueeze(-1))

    @torch.no_grad()
    def sample(self, context, comp):
        """context [1, d_model], composition draws [N, K] -> one grain per pair [N, K] µm, NaN where absent."""
        z = self.flow(self._condition(context, comp)).sample().squeeze(-1)
        grains = 10.0 ** (z * self.log_std + self.log_mean)
        return grains.masked_fill(comp <= PRESENT_THRESH, float("nan"))
