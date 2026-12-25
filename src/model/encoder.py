"""Encoder: tokens -> one context vector per spectrum.

Self-attention layers (pre-norm, GELU, feed-forward width 4·d_model) let every token look at every
other; a learned query then takes a weighted average of the tokens.
"""

import math

import torch
import torch.nn as nn


class Encoder(nn.Module):
    """Tokens [B, T, d_model] -> (context [B, d_model], pooling weights [B, T])."""

    def __init__(self, d_model: int, n_head: int, n_layers: int, dropout: float):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model, n_head, 4 * d_model, dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, n_layers, norm=nn.LayerNorm(d_model))
        self.pool = QueryPool(d_model)

    def forward(self, tokens):
        return self.pool(self.layers(tokens))


class QueryPool(nn.Module):
    """Attention pooling with one learned query: [B, T, d_model] -> ([B, d_model], weights [B, T])."""

    def __init__(self, d_model: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(d_model))
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

    def forward(self, x):
        scores = self.key(x) @ self.query / math.sqrt(len(self.query))   # [B, T]
        weights = scores.softmax(dim=1)
        pooled = (weights.unsqueeze(1) @ self.value(x)).squeeze(1)
        return pooled, weights
