"""The figure for pipeline/inference.py: one spectrum and its posterior on one page."""

from math import log10

import matplotlib.pyplot as plt

from src.evaluation.posterior import grain_draws, order_by_detection

BLUE, ORANGE, AQUA, INK = "#257de0", "#f47230", "#00b894", "#191919"


def summary(name, sample, windows, weights, comp, grain, components, n=4):
    """Spectrum, attention, and composition / grain histograms of the top n components. Returns: fig.

    windows [T, 2] µm and weights [T] come from ``TNFlow.attention``; comp and grain [N, K] from
    ``TNFlow.sample``. A dashed line marks the truth when the sample has one.
    """
    fig = plt.figure(figsize=(3.2 * n, 11), layout="constrained")
    grid = fig.add_gridspec(4, n)

    ax = fig.add_subplot(grid[0, :])
    ax.plot(sample.lams, sample.values, lw=1.2, color=BLUE)
    ax.set(title=name, ylabel="reflectance", xlabel="wavelength (µm)")

    # one line per token width: tokens come out narrow to wide
    attn = fig.add_subplot(grid[1, :], sharex=ax)
    widths = (windows[:, 1] - windows[:, 0] + 0.005).round(3)
    for width, color, style in zip(sorted(set(widths)), (BLUE, ORANGE, AQUA), ("-", "--", "o-")):
        m = widths == width
        attn.plot(windows[m].mean(axis=1), weights[m], style, lw=1.2, ms=4, color=color,
                  label=f"{width:.2f} µm tokens")
    attn.set_title("Attention: share of the context vector from each token", loc="left")
    attn.set(ylabel="weight",
             xlabel="wavelength at the token's centre (µm)", ylim=(0, None))
    attn.legend(frameon=False, ncols=3, loc="lower right", bbox_to_anchor=(1, 1))

    for i, c in enumerate(order_by_detection(comp, n).tolist()):
        top, bottom = fig.add_subplot(grid[2, i]), fig.add_subplot(grid[3, i])
        top.hist(comp[:, c].cpu().numpy(), bins=50, range=(0, 1), color=BLUE)
        top.set(title=components[c], xlabel="proportion", xlim=(0, 1))
        g = grain_draws(grain, c)
        if g.numel():
            bottom.hist(g.log10().cpu().numpy(), bins=50, color=BLUE)
            ticks = [1, 5, 10, 20, 50, 100, 200]
            low, high = bottom.get_xlim()
            ticks = [t for t in ticks if low <= log10(t) <= high]
            bottom.set_xticks([log10(t) for t in ticks], [str(t) for t in ticks])
        bottom.set(xlabel="grain size (µm)")
        if sample.target is not None and sample.target[c] > 0:
            top.axvline(sample.target[c], color=INK, ls="--", lw=1.2, label="truth")
            bottom.axvline(log10(sample.grains[c]), color=INK, ls="--", lw=1.2)
            top.legend(frameon=False)
        if i == 0:
            top.set_ylabel("draws")
            bottom.set_ylabel("draws")

    for a in fig.axes:
        a.spines[["top", "right"]].set_visible(False)
    return fig
