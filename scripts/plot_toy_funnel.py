"""Plot the funnel figure from the saved toy-model draws (see scripts/fit_toy_funnel.py).

(a) the problem: the funnel, and where the centred run stops, with its divergences;
(b) the fix: the same posterior in the sampler's non-centred coordinate z_1;
(c) the cost: the centred run misses small values of sigma.

Usage (from the repository root):  uv run python scripts/plot_toy_funnel.py [output.png]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, RULE = "#142033", "#5b6676", "#dde2e6"
TEAL, ORANGE, GREY = "#0f7c80", "#c2611a", "#9aa3ad"
YLIM = (-8, 0.5)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.edgecolor": RULE,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

draws = pd.read_csv(ROOT / "data" / "beta_blockers" / "toy_funnel_draws.csv")
c = draws[draws["parameterisation"] == "centred"]
n = draws[draws["parameterisation"] == "non-centred"]
c_div, n_div = c["diverging"].to_numpy(bool), n["diverging"].to_numpy(bool)
c_dev, c_ls = (c["delta_1"] - c["d"]).to_numpy(), np.log(c["sigma"].to_numpy())
n_dev, n_ls, n_z = (
    (n["delta_1"] - n["d"]).to_numpy(),
    np.log(n["sigma"].to_numpy()),
    n["z_1"].to_numpy(),
)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
ax[0].scatter(
    n_dev, n_ls, s=3, color=GREY, alpha=0.35, lw=0, label="the full funnel (non-centred run)"
)
ax[0].scatter(c_dev[~c_div], c_ls[~c_div], s=3, color=TEAL, alpha=0.5, lw=0, label="centred run")
ax[0].scatter(
    c_dev[c_div], c_ls[c_div], s=22, color=ORANGE, lw=0, label=f"divergences ({c_div.sum()})"
)
ax[0].set(
    xlim=(-1.2, 1.2),
    ylim=YLIM,
    xlabel="trial 1 effect minus mean, $\\delta_1 - d$",
    ylabel="$\\log \\sigma$",
)
ax[0].set_title("(a) The problem: a funnel", loc="left", color=INK)

ax[1].scatter(n_z, n_ls, s=3, color=TEAL, alpha=0.4, lw=0, label="non-centred run")
ax[1].scatter(
    n_z[n_div], n_ls[n_div], s=22, color=ORANGE, lw=0, label=f"divergences ({n_div.sum()})"
)
ax[1].set(xlim=(-4, 4), ylim=YLIM, xlabel="$z_1 = (\\delta_1 - d)/\\sigma$")
ax[1].set_title("(b) The fix: same model, new coordinates", loc="left", color=INK)

bins = np.linspace(*YLIM, 50)
ax[2].hist(
    n_ls, bins, density=True, orientation="horizontal", color=GREY, alpha=0.6, label="non-centred"
)
ax[2].hist(
    c_ls, bins, density=True, orientation="horizontal", color=TEAL, alpha=0.6, label="centred"
)
ax[2].set(ylim=YLIM, xticks=[], xlabel="posterior of $\\log \\sigma$")
ax[2].set_title("(c) The cost: small σ missed", loc="left", color=INK)

for a in ax:
    a.legend(frameon=False, labelcolor=INK, fontsize=10, loc="lower right", markerscale=3)
fig.tight_layout()
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("toy_funnel.png")
fig.savefig(out, dpi=200)
print(
    f"wrote {out}; P(sigma < 0.02): centred {(c['sigma'] < 0.02).mean():.3f}, "
    f"non-centred {(n['sigma'] < 0.02).mean():.3f}"
)
