"""CompositionFlow: q(c | h), the posterior over the K proportions of a mixture.

    u ~ NSF(· | h) on R^{K-1}  ->  c = StickBreaking(scale · u)

Stick-breaking turns any K-1 numbers into K positive proportions that sum to 1, so every sample is a
valid mixture. A true composition with exact zeros sits on the edge of that space, where the inverse
diverges, so ``log_prob`` first nudges it inside by EPS.
"""

import torch
import torch.nn as nn
import zuko
from torch.distributions import TransformedDistribution
from torch.distributions.transforms import AffineTransform, StickBreakingTransform

EPS = 1e-4      # added to every proportion before scoring


class CompositionFlow(nn.Module):
    """Neural spline flow on the K-component simplex, conditioned on the context vector."""

    def __init__(self, n_components: int, context: int, scale: float, **flow_kwargs):
        super().__init__()
        self.flow = zuko.flows.NSF(features=n_components - 1, context=context, **flow_kwargs)
        self.to_simplex = [AffineTransform(0.0, scale), StickBreakingTransform()]

    def _dist(self, context):
        return TransformedDistribution(self.flow(context), self.to_simplex, validate_args=False)

    def log_prob(self, context, comp):
        """context [B, d_model], true comp [B, K] -> log-density [B]."""
        comp = comp + EPS
        return self._dist(context).log_prob(comp / comp.sum(dim=-1, keepdim=True))

    @torch.no_grad()
    def sample(self, context, n):
        """context [B, d_model] -> n draws per spectrum [n, B, K]."""
        return self._dist(context).sample((n,))
