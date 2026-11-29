"""Draw the figures of the beta-blocker example from the notebook's saved draws, without re-sampling.

Inputs: data/beta_blockers/pymc_draws.csv (written by the notebook's last cell) and the WinBUGS
chains in data/beta_blockers/winbugs/.

Outputs, in the output folder (default: figures/):
- funnel.png: (a) the centered run cannot follow the funnel, (b) the non-centered coordinate
  removes it, (c) the centered run misses small values of sigma;
- posteriors.png: PyMC and WinBUGS posteriors of d and sigma after thinning;
- bootstrap.png: observed and null bootstrap distributions of the Wasserstein distance for sigma,
  with the ROPE and the observed 90 % interval, exactly as in the notebook's section IV.

Usage (from the repository root):  uv run python scripts/plot_figures.py [output folder]
"""

import math
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="ArviZ is undergoing a major refactor")
import arviz as az  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "beta_blockers"
sys.path.insert(0, str(ROOT / "notebooks"))
import posterior_equivalence as pe  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
INK, MUTED, RULE = "#142033", "#5b6676", "#dde2e6"
TEAL, ORANGE, GREY = "#0f7c80", "#c2611a", "#9aa3ad"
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


def by_chain(run: pd.DataFrame, column: str) -> np.ndarray:
    """Draws of one column as an array of shape (chain, draw)."""
    return run.pivot(index="chain", columns="draw", values=column).to_numpy()


def thin(samples: np.ndarray) -> np.ndarray:
    """Keep one draw every ceil(N / ESS), as in the notebook (smallest of bulk and tail ESS)."""
    ess = min(float(az.ess(samples, method="bulk")), float(az.ess(samples, method="tail")))
    step = math.ceil(samples.size / ess)
    return np.array([chain[::step] for chain in samples]).ravel()


def funnel(draws: pd.DataFrame) -> None:
    main = draws[draws["run"] == "main"]
    cen = draws[draws["run"] == "centered"]
    non = draws[draws["run"] == "non_centered_default"]
    ylim = (-8, 0.5)

    def dev(run):
        return (run["relative_effect_trial_1"] - run["mean_treatment_effect"]).to_numpy()

    def log_sigma(run):
        return np.log(run["between_trial_variability"].to_numpy())

    c_div, n_div = cen["diverging"].to_numpy(bool), non["diverging"].to_numpy(bool)
    z = dev(non) / non["between_trial_variability"].to_numpy()

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
    ax[0].scatter(
        dev(main),
        log_sigma(main),
        s=2,
        color=GREY,
        alpha=0.25,
        lw=0,
        label="the full funnel (final run)",
    )
    ax[0].scatter(
        dev(cen)[~c_div],
        log_sigma(cen)[~c_div],
        s=3,
        color=TEAL,
        alpha=0.5,
        lw=0,
        label="centered run",
    )
    ax[0].scatter(
        dev(cen)[c_div],
        log_sigma(cen)[c_div],
        s=22,
        color=ORANGE,
        lw=0,
        label=f"divergences ({c_div.sum()})",
    )
    ax[0].set(
        xlim=(-1.2, 1.2),
        ylim=ylim,
        xlabel="trial 1 effect minus mean, $\\delta_1 - d$",
        ylabel="$\\log \\sigma$",
    )
    ax[0].set_title("(a) The problem: a funnel", loc="left", color=INK)

    ax[1].scatter(
        z[~n_div],
        log_sigma(non)[~n_div],
        s=3,
        color=TEAL,
        alpha=0.4,
        lw=0,
        label="non-centered run",
    )
    ax[1].scatter(
        z[n_div],
        log_sigma(non)[n_div],
        s=22,
        color=ORANGE,
        lw=0,
        label=f"divergences ({n_div.sum()})",
    )
    ax[1].set(xlim=(-4, 4), ylim=ylim, xlabel="$z_1 = (\\delta_1 - d)/\\sigma$")
    ax[1].set_title("(b) The fix: same model, new coordinates", loc="left", color=INK)

    bins = np.linspace(*ylim, 50)
    ax[2].hist(
        log_sigma(main),
        bins,
        density=True,
        orientation="horizontal",
        color=GREY,
        alpha=0.6,
        label="final run",
    )
    ax[2].hist(
        log_sigma(cen),
        bins,
        density=True,
        orientation="horizontal",
        color=TEAL,
        alpha=0.6,
        label="centered run",
    )
    ax[2].set(ylim=ylim, xticks=[], xlabel="posterior of $\\log \\sigma$")
    ax[2].set_title("(c) The cost: small σ missed", loc="left", color=INK)
    for a in ax:
        a.legend(frameon=False, labelcolor=INK, fontsize=10, loc="lower right", markerscale=3)
    fig.tight_layout()
    fig.savefig(OUT / "funnel.png", dpi=200)
    print(
        "funnel: divergences centered",
        int(c_div.sum()),
        "non-centered (default)",
        int(n_div.sum()),
        "| P(sigma < 0.02): centered %.3f, final %.3f"
        % (
            (cen["between_trial_variability"] < 0.02).mean(),
            (main["between_trial_variability"] < 0.02).mean(),
        ),
    )


def comparison(draws: pd.DataFrame) -> None:
    main = draws[draws["run"] == "main"]
    winbugs = {
        name: np.array(
            [np.loadtxt(DATA / "winbugs" / f"{name}_chain_{c}.txt")[10000:, 1] for c in "123"]
        )
        for name in ("d", "sd")
    }
    pairs = {
        "d": (thin(winbugs["d"]), thin(by_chain(main, "mean_treatment_effect"))),
        "sigma": (thin(winbugs["sd"]), thin(by_chain(main, "between_trial_variability"))),
    }

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (wb, py), label in zip(
        axes,
        pairs.values(),
        ("mean treatment effect $d$ (log odds ratio)", "between-trial SD $\\sigma$"),
    ):
        bins = np.linspace(min(wb.min(), py.min()), max(wb.max(), py.max()), 60)
        ax.hist(wb, bins, density=True, color=ORANGE, alpha=0.45, label="WinBUGS")
        ax.hist(py, bins, density=True, color=TEAL, alpha=0.45, label="PyMC")
        ax.set_xlabel(label)
        ax.set_yticks([])
    axes[0].legend(frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(OUT / "posteriors.png", dpi=200)

    # Same steps and seed as pe.compare_methods(seed=0) in the notebook's section IV
    wb, py = pairs["sigma"]
    rng = np.random.default_rng(0)
    metric = [pe.WassersteinMetric()]
    obs = pe.bootstrap_stats(wb, py, metric, 10_000, rng)["wasserstein"]
    null = pe.two_stage_null_stats(wb, metric, 10_000, rng, n_x=len(wb), n_y=len(py))["wasserstein"]
    res = pe.rope_ci_decision(obs, null, 0.90, 95, rope_lower=0.0)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bins = np.linspace(0, np.percentile(np.r_[obs, null], 99.8), 60)
    ax.axvspan(
        *res.rope, color=GREY, alpha=0.15, lw=0, label="ROPE: [0, 97.5th percentile of the null]"
    )
    ax.hist(null, bins, density=True, color=GREY, alpha=0.6, label="null: WinBUGS against itself")
    ax.hist(obs, bins, density=True, color=TEAL, alpha=0.55, label="observed: PyMC against WinBUGS")
    ax.hlines(
        -0.04 * ax.get_ylim()[1], *res.ci, color=TEAL, lw=4, label="90 % interval of the observed"
    )
    ax.set_xlabel("Wasserstein distance $W_1$ between the two posteriors of $\\sigma$")
    ax.set_yticks([])
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "bootstrap.png", dpi=200)
    print(
        f"bootstrap (sigma): ROPE {res.rope[1]:.4f}, CI [{res.ci[0]:.4f}, {res.ci[1]:.4f}], {res.decision}"
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    saved = pd.read_csv(DATA / "pymc_draws.csv")
    funnel(saved)
    comparison(saved)
    print(f"figures written to {OUT}")
