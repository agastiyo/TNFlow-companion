"""Tokenizer: raw (λ, R) spectrum -> 294 tokens from three convolutions over one fixed grid.

1. Interpolate R onto GRID (0.700-5.095 µm, 880 channels, the JWST DiSCo-TNOs range and sampling).
   Anything outside it is thrown away.
2. Divide by R at 0.9 µm (one channel, no averaging).
3. Three learned convolutions side by side, narrow to wide, each with stride = half its width and no
   padding. Every window becomes one token of d_model features:

       width   8 ch = 0.04 µm   219 tokens   CO, 13CO2, CH3OH
       width  32 ch = 0.16 µm    54 tokens   H2O 1.5 / 2.0 µm, CO2, organics
       width  80 ch = 0.40 µm    21 tokens   the 3 µm band, continuum slopes

4. Join the tokens into one sequence and add a learned vector per token position. Self-attention ignores
   order, so this is what tells the transformer which wavelengths and which width a token covers.

The convolutions need no wavelength input: every spectrum is on the same grid.
"""

import torch
import torch.nn as nn

N_CHANNELS = 880
GRID = 0.700 + 0.005 * torch.arange(N_CHANNELS, dtype=torch.float64)   # µm
WIDTHS = (8, 32, 80)        # channels; stride = width / 2, and all three tile the grid exactly
NORM_CHANNEL = 40           # GRID[40] = 0.900 µm
NORM_EPS = 1e-6             # numerical floor on the divisor; not a design knob
EDGE_TOL = 0.005            # µm a spectrum may fall short of GRID at either end (its edge value is held)


class ConvTokenizer(nn.Module):
    """(λ, R) [B, L] -> tokens [B, 294, d_model]."""

    def __init__(self, d_model: int):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv1d(1, d_model, w, stride=w // 2) for w in WIDTHS)
        self.register_buffer("grid", GRID.float(), persistent=False)
        self.register_buffer("windows", self._windows(), persistent=False)   # [T, 2] µm, first / last channel
        self.position = nn.Parameter(0.02 * torch.randn(len(self.windows), d_model))

    @staticmethod
    def _windows():
        """First and last wavelength (µm) each token covers, in token order: Tensor [T, 2]."""
        return torch.cat([torch.stack([GRID[:N_CHANNELS - w + 1:w // 2], GRID[w - 1::w // 2]], dim=1)
                          for w in WIDTHS]).float()

    def regrid(self, lam, R):
        """lam (ascending), R: Tensor [B, L] -> R linearly interpolated onto GRID, Tensor [B, 880]."""
        if lam[:, 0].max() > self.grid[0] + EDGE_TOL or lam[:, -1].min() < self.grid[-1] - EDGE_TOL:
            raise ValueError(f"the model needs {self.grid[0]:.3f}-{self.grid[-1]:.3f} µm, but a spectrum "
                             f"covers only {lam[:, 0].max():.3f}-{lam[:, -1].min():.3f} µm")
        x = self.grid.expand(len(lam), -1).contiguous()
        hi = torch.searchsorted(lam.contiguous(), x).clamp(1, lam.shape[1] - 1)
        x0, x1 = lam.gather(1, hi - 1), lam.gather(1, hi)
        w = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0)
        return torch.lerp(R.gather(1, hi - 1), R.gather(1, hi), w)

    def forward(self, lam, R):
        """lam, R: Tensor [B, L] -> tokens Tensor [B, T, d_model]."""
        R = self.regrid(lam, R)
        R = R / R[:, NORM_CHANNEL, None].clamp(min=NORM_EPS)
        tokens = torch.cat([conv(R.unsqueeze(1)) for conv in self.convs], dim=2)   # [B, d_model, T]
        return tokens.transpose(1, 2) + self.position
