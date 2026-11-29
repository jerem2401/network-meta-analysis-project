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
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde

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


def hdr_levels(density: np.ndarray, masses: tuple[float, ...]) -> list[float]:
    """Density thresholds whose super-level sets hold the given probability masses."""
    flat = np.sort(density.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    return [float(flat[min(np.searchsorted(cum, m), flat.size - 1)]) for m in masses]


def density_grid(x: np.ndarray, y: np.ndarray, xlim, ylim, bins=(220, 260), smooth=1.6):
    """Histogram density on a regular grid, lightly smoothed; returns centres and density."""
    h, xe, ye = np.histogram2d(x, y, bins=bins, range=[xlim, ylim], density=True)
    h = gaussian_filter(h, smooth)
    return 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), h.T


def funnel(draws: pd.DataFrame) -> None:
    main = draws[draws["run"] == "main"]
    cen = draws[draws["run"] == "centered"]
    non = draws[draws["run"] == "non_centered_default"]
    ylim = (-8.0, 0.4)
    masses = (0.5, 0.8, 0.95, 0.99)
    shades = ["#d9e8e8", "#a9cfcf", "#5fa8a9", "#0f7c80"]  # 99 % (lightest) to 50 % (darkest)

    def dev(run):
        return (run["relative_effect_trial_1"] - run["mean_treatment_effect"]).to_numpy()

    def log_sigma(run):
        return np.log(run["between_trial_variability"].to_numpy())

    c_div = cen["diverging"].to_numpy(bool)
    n_div = non["diverging"].to_numpy(bool)
    z_main = dev(main) / main["between_trial_variability"].to_numpy()
    z_non = dev(non) / non["between_trial_variability"].to_numpy()

    with plt.rc_context(
        {"font.family": ["Inter", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 12.5}
    ):
        fig = plt.figure(figsize=(15, 5.3))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.2, 0.75], wspace=0.12)
        ax = [fig.add_subplot(gs[0])]
        ax += [fig.add_subplot(gs[i], sharey=ax[0]) for i in (1, 2)]

        def regions(a, x, y, xlim):
            xc, yc, d = density_grid(x, y, xlim, ylim)
            lv = hdr_levels(d, masses)[::-1] + [d.max() * 1.01]
            a.contourf(xc, yc, d, levels=lv, colors=shades, antialiased=True)

        # (a) the centered run inside the true funnel
        regions(ax[0], dev(main), log_sigma(main), (-1.2, 1.2))
        floor = log_sigma(cen).min()
        ax[0].axhspan(ylim[0], floor, color=ORANGE, alpha=0.06, lw=0)
        ax[0].axhline(floor, color=ORANGE, lw=1, ls=(0, (4, 3)))
        ax[0].scatter(dev(cen)[~c_div], log_sigma(cen)[~c_div], s=2.5, color=INK, alpha=0.18, lw=0)
        ax[0].scatter(
            dev(cen)[c_div],
            log_sigma(cen)[c_div],
            s=26,
            color=ORANGE,
            edgecolor="white",
            lw=0.6,
            zorder=3,
        )
        ax[0].text(
            0.62,
            floor - 0.25,
            "the centered run\nnever goes below",
            color=ORANGE,
            fontsize=10,
            va="top",
            ha="left",
        )
        ax[0].set(xlim=(-1.2, 1.2), xlabel="trial 1 effect minus mean,  $\\delta_1 - d$")
        ax[0].set_title(
            "Centered: the sampler stalls at the neck", loc="left", color=INK, fontweight="semibold"
        )

        # (b) the same posterior in the non-centered coordinate
        regions(ax[1], z_main, log_sigma(main), (-4.2, 4.2))
        ax[1].scatter(
            z_non[n_div],
            log_sigma(non)[n_div],
            s=26,
            color=ORANGE,
            edgecolor="white",
            lw=0.6,
            zorder=3,
        )
        ax[1].set(xlim=(-4.2, 4.2), xlabel="$z_1 = (\\delta_1 - d)\\,/\\,\\sigma$")
        ax[1].set_title(
            "Non-centered: the funnel is gone", loc="left", color=INK, fontweight="semibold"
        )

        # (c) marginal of log sigma: what the centered run misses
        grid = np.linspace(*ylim, 400)
        k_main = gaussian_kde(log_sigma(main))(grid)
        k_cen = gaussian_kde(log_sigma(cen))(grid)
        missed = (main["between_trial_variability"] < np.exp(floor)).mean()
        ax[2].fill_betweenx(grid, 0, k_main, color=shades[1], lw=0)
        ax[2].fill_betweenx(grid, 0, k_main, where=grid < floor, color=ORANGE, alpha=0.35, lw=0)
        ax[2].plot(k_main, grid, color=TEAL, lw=1.6)
        ax[2].plot(k_cen, grid, color=INK, lw=1.3, ls=(0, (4, 2)))
        ax[2].axhline(floor, color=ORANGE, lw=1, ls=(0, (4, 3)))
        ax[2].text(
            k_main.max() * 0.32,
            floor - 0.9,
            f"{missed:.0%} of the posterior\nmissed",
            color=ORANGE,
            fontsize=10,
            va="top",
        )
        ax[2].set(
            xlim=(0, k_main.max() * 1.12), xticks=[], xlabel="posterior density of $\\log\\sigma$"
        )
        ax[2].set_title("What it costs", loc="left", color=INK, fontweight="semibold")
        ax[2].spines["bottom"].set_visible(False)

        for a in ax:
            a.set_ylim(ylim)
            a.tick_params(length=0)
            a.grid(axis="y", color=RULE, lw=0.6)
            a.set_axisbelow(True)
            for s in ("top", "right", "left"):
                a.spines[s].set_visible(False)
        ax[0].set_ylabel("$\\log \\sigma$")
        for a in ax[1:]:
            plt.setp(a.get_yticklabels(), visible=False)
        sec = ax[2].secondary_yaxis("right", functions=(np.exp, np.log))
        sec.set_yticks([0.001, 0.01, 0.1, 1])
        sec.set_yticklabels(["0.001", "0.01", "0.1", "1"])
        sec.set_ylabel("$\\sigma$", rotation=0, labelpad=10)
        sec.tick_params(length=0)
        sec.spines["right"].set_visible(False)

        # one shared legend
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch

        handles = [
            Patch(color=c, label=f"{int(m * 100)} %")
            for c, m in zip(shades, masses[::-1], strict=True)
        ]
        handles = handles[::-1] + [
            Line2D([], [], marker="o", ls="", color=INK, alpha=0.4, ms=3, label="centered draws"),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color=ORANGE,
                mec="white",
                ms=7,
                label=f"divergences ({c_div.sum()} centered, {n_div.sum()} non-centered)",
            ),
            Line2D([], [], color=INK, ls=(0, (4, 2)), label="centered run, log σ"),
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=7,
            frameon=False,
            fontsize=9.5,
            labelcolor=INK,
            bbox_to_anchor=(0.5, -0.01),
            handlelength=1.4,
            title="shaded: regions holding 50 to 99 % of the final run's posterior",
            title_fontsize=9.5,
        )
        fig.subplots_adjust(left=0.05, right=0.95, top=0.9, bottom=0.25)
        fig.savefig(OUT / "funnel.png", dpi=200)
    print(
        f"funnel: divergences centered {c_div.sum()}, non-centered (default) {n_div.sum()}; "
        f"centered floor log sigma {floor:.2f}; final-run mass below it {missed:.3f}"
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
        strict=True,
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
