"""TNFlow: spectrum -> posterior over composition and grain size.

    (λ, R) [L] --tokenizer--> tokens [294, d_model] --encoder--> context h [d_model]
    q(c, g | h) = q(c | h) · ∏_{k present} q(g_k | h, c, k)      composition flow · grain flow

    model = load("checkpoints/<name>.pt")
    comp, grain = model.sample(lam, R, 2000)     # [2000, K] proportions, [2000, K] µm (NaN = absent)

K = len(model.components). The component names and their order come from the training parquet and are
saved in the checkpoint, so ``load`` needs only the path. Summaries of the draws live in
src/evaluation/posterior.py.
"""

import torch
import torch.nn as nn

from src.config import SEED
from src.model.composition_flow import CompositionFlow
from src.model.encoder import Encoder
from src.model.grain_flow import GrainFlow
from src.model.tokenizer import ConvTokenizer

D_MODEL = 128           # token and context width
N_HEAD = 8
N_LAYERS = 4
DROPOUT = 0.1
COMP_FLOW = dict(transforms=4, bins=16, hidden_features=(128, 128))
COMP_SCALE = 2.5        # keeps typical compositions inside the range the splines cover
GRAIN_FLOW = dict(transforms=2, bins=8, hidden_features=(64, 64))
GRAIN_EMBED_DIM = 16


class TNFlow(nn.Module):
    """Tokenizer -> encoder -> composition flow and grain flow."""

    def __init__(self, components):
        super().__init__()
        self.components = list(components)
        k = len(self.components)
        self.tokenizer = ConvTokenizer(D_MODEL)
        self.encoder = Encoder(D_MODEL, N_HEAD, N_LAYERS, DROPOUT)
        self.composition = CompositionFlow(k, D_MODEL, COMP_SCALE, **COMP_FLOW)
        self.grain = GrainFlow(k, D_MODEL, GRAIN_EMBED_DIM, **GRAIN_FLOW)

    # --- training: batches of tensors ---

    def encode(self, lam, R):
        """lam (µm), R: Tensor [B, L] -> context [B, d_model]."""
        context, _ = self.encoder(self.tokenizer(lam, R))
        return context

    def nll(self, context, comp, grains):
        """The two loss terms, (composition, grain), for true comp [B, K] and grains [B, K] µm.

        Composition: mean of −log q(c | h) over the spectra. Grain: mean of −log q(g_k | h, c, k) over
        the present components with a known grain, given the TRUE composition; 0 if there are none.
        """
        comp_lp = self.composition.log_prob(context, comp)
        grain_lp = self.grain.log_prob(context, comp, grains)
        return -comp_lp.mean(), -grain_lp.sum() / max(len(grain_lp), 1)

    # --- use: one spectrum, arrays or tensors of shape [L] ---

    def _batch_of_one(self, lam, R):
        device = next(self.parameters()).device
        return [torch.as_tensor(x, dtype=torch.float32, device=device).unsqueeze(0) for x in (lam, R)]

    @torch.no_grad()
    def sample(self, lam, R, n=2000, seed=SEED):
        """n posterior draws -> (composition [n, K], grain [n, K] µm, NaN where the draw lacks it).

        ``seed`` reseeds torch's GLOBAL generator so the draws are reproducible; None leaves it alone.
        """
        self.eval()
        if seed is not None:
            torch.manual_seed(seed)
        context = self.encode(*self._batch_of_one(lam, R))
        comp = self.composition.sample(context, n).squeeze(1)
        return comp, self.grain.sample(context, comp)

    @torch.no_grad()
    def attention(self, lam, R):
        """-> (each token's wavelength window [T, 2] µm, its pooling weight [T]); weights sum to 1."""
        self.eval()
        _, weights = self.encoder(self.tokenizer(*self._batch_of_one(lam, R)))
        return self.tokenizer.windows.cpu().numpy(), weights.squeeze(0).cpu().numpy()


def load(path, device="cpu"):
    """TNFlow with the components and weights from a checkpoint file, in eval mode."""
    ckpt = torch.load(path, map_location=device)
    model = TNFlow(ckpt["components"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval()
