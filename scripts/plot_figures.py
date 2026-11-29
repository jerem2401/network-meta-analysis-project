"""Draw the figures of the beta-blocker example from the notebook's saved draws, without re-sampling.

Inputs: data/beta_blockers/pymc_draws.csv (written by the notebook's last cell) and the WinBUGS
chains in data/beta_blockers/winbugs/.

Outputs, in the output folder (default: figures/):
- funnel.png: (a) the centered run cannot follow the funnel, (b) the non-centered coordinate
  removes it, (c) the centered run misses small values of sigma;
- posteriors.png: PyMC and WinBUGS posteriors of d and sigma after thinning;
- rope_rule.png: schematic of the ROPE decision rule;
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
    """Square, paper-style figure: centered funnel with its marginal, non-centered plane, key."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    main = draws[draws["run"] == "main"]
    cen = draws[draws["run"] == "centered"]
    non = draws[draws["run"] == "non_centered_default"]
    ylim = (-8.0, 0.3)
    masses = (0.5, 0.8, 0.95, 0.99)
    shades = ["#0f7c80", "#5fa8a9", "#a9cfcf", "#dcebeb"]  # 50, 80, 95, 99 %

    def dev(run):
        return (run["relative_effect_trial_1"] - run["mean_treatment_effect"]).to_numpy()

    def log_sigma(run):
        return np.log(run["between_trial_variability"].to_numpy())

    c_div = cen["diverging"].to_numpy(bool)
    n_div = non["diverging"].to_numpy(bool)
    z_main = dev(main) / main["between_trial_variability"].to_numpy()
    z_non = dev(non) / non["between_trial_variability"].to_numpy()
    floor = log_sigma(cen).min()
    missed = (main["between_trial_variability"] < np.exp(floor)).mean()

    def regions(ax, x, y, xlim):
        xc, yc, d = density_grid(x, y, xlim, ylim)
        levels = hdr_levels(d, masses[::-1]) + [d.max() * 1.01]  # 99 % ... 50 %, then the top
        ax.contourf(xc, yc, d, levels=levels, colors=shades[::-1], antialiased=True)

    def style(ax):
        ax.set_ylim(ylim)
        ax.tick_params(length=3, width=0.8, color=MUTED, labelsize=10.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
            ax.spines[s].set_linewidth(0.8)

    def letter(ax, text, title):
        ax.set_title(f"$\\mathbf{{{text}}}$   {title}", loc="left", fontsize=12, color=INK, pad=8)

    with plt.rc_context(
        {"font.family": ["Inter", "DejaVu Sans"], "font.size": 11, "mathtext.fontset": "dejavusans"}
    ):
        fig = plt.figure(figsize=(7.4, 7.4))
        gs = fig.add_gridspec(
            2,
            2,
            width_ratios=[3, 1.15],
            height_ratios=[1, 1],
            hspace=0.34,
            wspace=0.07,
            left=0.11,
            right=0.9,
            top=0.94,
            bottom=0.08,
        )
        ax_f = fig.add_subplot(gs[0, 0])
        ax_m = fig.add_subplot(gs[0, 1], sharey=ax_f)
        ax_z = fig.add_subplot(gs[1, 0])
        ax_k = fig.add_subplot(gs[1, 1])

        # A: the centered run inside the posterior funnel
        regions(ax_f, dev(main), log_sigma(main), (-1.1, 1.1))
        ax_f.axhspan(ylim[0], floor, color=ORANGE, alpha=0.07, lw=0)
        ax_f.axhline(floor, color=ORANGE, lw=1.1, ls=(0, (4, 3)))
        ax_f.scatter(dev(cen)[~c_div], log_sigma(cen)[~c_div], s=2, color=INK, alpha=0.22, lw=0)
        ax_f.scatter(
            dev(cen)[c_div],
            log_sigma(cen)[c_div],
            s=22,
            color=ORANGE,
            edgecolor="white",
            lw=0.6,
            zorder=3,
        )
        ax_f.text(
            -1.05,
            floor - 0.3,
            "lowest σ reached\nby the centered run",
            color=ORANGE,
            fontsize=10,
            va="top",
        )
        ax_f.set(
            xlim=(-1.1, 1.1),
            xlabel="$\\delta_1 - d$   (trial 1 effect minus mean)",
            ylabel="$\\log\\,\\sigma$",
        )
        ax_f.set_xticks([-1, -0.5, 0, 0.5, 1])
        letter(ax_f, "A", "Centered: stuck above the neck")
        style(ax_f)

        # B: marginal of log sigma
        grid = np.linspace(*ylim, 400)
        k_main = gaussian_kde(log_sigma(main))(grid)
        k_cen = gaussian_kde(log_sigma(cen))(grid)
        ax_m.fill_betweenx(grid, 0, k_main, color=shades[2], lw=0)
        ax_m.fill_betweenx(grid, 0, k_main, where=grid <= floor, color=ORANGE, alpha=0.45, lw=0)
        ax_m.plot(k_main, grid, color=TEAL, lw=1.4)
        ax_m.plot(k_cen, grid, color=INK, lw=1.2, ls=(0, (3, 2)))
        ax_m.axhline(floor, color=ORANGE, lw=1.1, ls=(0, (4, 3)))
        ax_m.text(
            0.06 * k_main.max(),
            floor - 1.2,
            f"{missed:.0%}\nmissed",
            color=ORANGE,
            fontsize=11,
            fontweight="semibold",
            va="top",
        )
        ax_m.set(xlim=(0, k_main.max() * 1.1), xticks=[])
        ax_m.set_xlabel("density", color=MUTED, fontsize=10)
        plt.setp(ax_m.get_yticklabels(), visible=False)
        letter(ax_m, "B", "log σ")
        style(ax_m)
        sec = ax_m.secondary_yaxis("right", functions=(np.exp, np.log))
        sec.set_yticks([0.001, 0.01, 0.1, 1])
        sec.set_yticklabels(["0.001", "0.01", "0.1", "1"])
        sec.tick_params(length=3, width=0.8, color=MUTED, labelsize=10)
        sec.spines["right"].set_color(MUTED)
        sec.set_ylabel("σ", rotation=0, labelpad=8, va="center")

        # C: the same posterior in the non-centered coordinate
        regions(ax_z, z_main, log_sigma(main), (-4.2, 4.2))
        ax_z.scatter(
            z_non[n_div],
            log_sigma(non)[n_div],
            s=22,
            color=ORANGE,
            edgecolor="white",
            lw=0.6,
            zorder=3,
        )
        ax_z.set(
            xlim=(-4.2, 4.2),
            xlabel="$z_1 = (\\delta_1 - d)\\,/\\,\\sigma$",
            ylabel="$\\log\\,\\sigma$",
        )
        letter(ax_z, "C", "Non-centered: no funnel")
        style(ax_z)

        # Key
        ax_k.axis("off")
        handles = [
            Patch(color=c, label=f"{int(m * 100)} % region")
            for c, m in zip(shades, masses, strict=True)
        ]
        handles += [
            Line2D([], [], marker="o", ls="", color=INK, alpha=0.5, ms=3.5, label="centered draws"),
            Line2D(
                [], [], marker="o", ls="", color=ORANGE, mec="white", ms=7.5, label="divergences"
            ),
            Line2D([], [], color=TEAL, lw=1.4, label="final run"),
            Line2D([], [], color=INK, lw=1.2, ls=(0, (3, 2)), label="centered run"),
        ]
        ax_k.legend(
            handles=handles,
            loc="upper left",
            frameon=False,
            fontsize=10,
            labelcolor=INK,
            handlelength=1.3,
            borderaxespad=0.2,
            title="Posterior of the final\nrun (A, C)",
            title_fontsize=10,
            alignment="left",
        )
        ax_k.text(
            0.02,
            0.02,
            f"Divergences: {c_div.sum()} of {c_div.size:,}\n(centered, A) and {n_div.sum()} of "
            f"{n_div.size:,}\n(non-centered, default\nsettings, C).",
            transform=ax_k.transAxes,
            fontsize=9.5,
            color=MUTED,
            va="bottom",
        )
        fig.savefig(OUT / "funnel.png", dpi=250)
    print(
        f"funnel: divergences centered {c_div.sum()}, non-centered (default) {n_div.sum()}; "
        f"centered floor log sigma {floor:.2f}; final-run mass below it {missed:.3f}"
    )


def paper_style(ax) -> None:
    ax.tick_params(length=3, width=0.8, color=MUTED, labelsize=10.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
        ax.spines[s].set_linewidth(0.8)


def comparison(draws: pd.DataFrame) -> None:
    """Posterior overlay and the three equivalence tests of the notebook's section IV."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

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
    rc = {
        "font.family": ["Inter", "DejaVu Sans"],
        "font.size": 11,
        "mathtext.fontset": "dejavusans",
    }

    # --- posteriors: d and sigma, WinBUGS against PyMC
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
        labels = ("$d$   (mean log odds ratio)", "$\\sigma$   (between-trial SD)")
        for ax, (key, (wb, py)), label, letter in zip(
            axes, pairs.items(), labels, "AB", strict=True
        ):
            lo, hi = np.percentile(np.r_[wb, py], [0.1, 99.9])
            bins = np.linspace(0 if key == "sigma" else lo, hi, 45)
            ax.hist(wb, bins, density=True, color=ORANGE, alpha=0.35, lw=0)
            ax.hist(py, bins, density=True, histtype="step", color=TEAL, lw=1.6)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
            ax.set_xlabel(label)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.set_title(f"$\\mathbf{{{letter}}}$", loc="left", fontsize=12, color=INK)
            paper_style(ax)
            ax.spines["left"].set_visible(False)
        axes[0].legend(
            handles=[
                Patch(color=ORANGE, alpha=0.35, label=f"WinBUGS ({len(pairs['d'][0]):,} draws)"),
                Line2D([], [], color=TEAL, lw=1.6, label=f"PyMC ({len(pairs['d'][1]):,} draws)"),
            ],
            frameon=False,
            fontsize=9.5,
            labelcolor=INK,
            loc="upper left",
        )
        axes[1].legend(
            handles=[
                Patch(color=ORANGE, alpha=0.35, label=f"{len(pairs['sigma'][0]):,} draws"),
                Line2D([], [], color=TEAL, lw=1.6, label=f"{len(pairs['sigma'][1]):,} draws"),
            ],
            frameon=False,
            fontsize=9.5,
            labelcolor=INK,
            loc="upper right",
        )
        fig.tight_layout(w_pad=2)
        fig.savefig(OUT / "posteriors.png", dpi=250)

    # --- the three tests, with the same seed and steps as pe.compare_methods(seed=0)
    wd, pd_ = pairs["d"]
    ws, ps = pairs["sigma"]
    boundary = pe.LowerBoundaryConcentrationDifference(
        integrate_from=0, integrate_to=float(np.mean([np.median(ws), np.median(ps)]))
    )
    tests = []
    for key, (wb, py), metrics in (
        ("d", (wd, pd_), [pe.WassersteinMetric()]),
        ("sigma", (ws, ps), [pe.WassersteinMetric(), boundary]),
    ):
        rng = np.random.default_rng(0)
        obs = pe.bootstrap_stats(wb, py, metrics, 10_000, rng)
        null = pe.two_stage_null_stats(wb, metrics, 10_000, rng, n_x=len(wb), n_y=len(py))
        for m in metrics:
            res = pe.rope_ci_decision(obs[m.name], null[m.name], 0.90, 95, rope_lower=0.0)
            tests.append((key, m.name, obs[m.name], null[m.name], res))

    titles = {
        ("d", "wasserstein"): "$d$: whole shape  ($W_1$)",
        ("sigma", "wasserstein"): "$\\sigma$: whole shape  ($W_1$)",
        ("sigma", "lower_boundary_concentration_difference"): "$\\sigma$: mass near 0",
    }
    verdicts = {
        "ACCEPT": ("indistinguishable", TEAL),
        "INCONCLUSIVE": ("inconclusive", ORANGE),
        "REJECT": ("different", ORANGE),
    }
    with plt.rc_context(rc):
        fig, axes = plt.subplots(3, 1, figsize=(7.4, 6.4))
        for ax, (key, name, obs, null, res), letter in zip(axes, tests, "ABC", strict=True):
            top = np.percentile(np.r_[obs, null], 99.7)
            bins = np.linspace(0, top, 60)
            ax.axvspan(0, res.rope[1], color=GREY, alpha=0.14, lw=0)
            ax.hist(null, bins, density=True, color=GREY, alpha=0.55, lw=0)
            ax.hist(obs, bins, density=True, histtype="step", color=TEAL, lw=1.6)
            ymax = ax.get_ylim()[1]
            ax.set_ylim(-0.16 * ymax, ymax * 1.25)
            y = -0.08 * ymax
            ax.plot(res.ci, [y, y], color=TEAL, lw=3, solid_capstyle="butt")
            ax.plot([res.rope[1]] * 2, [-0.16 * ymax, ymax], color=MUTED, lw=1, ls=(0, (3, 2)))
            word, colour = verdicts[res.decision.split()[0]]
            if word == "indistinguishable" and res.ci[1] > 0.97 * res.rope[1]:
                word, colour = "indistinguishable, at the edge", ORANGE
            ax.set_title(word, loc="right", fontsize=11, fontweight="semibold", color=colour)
            ax.text(
                0.99,
                0.97,
                f"90 % interval [{res.ci[0]:.4f}, {res.ci[1]:.4f}]   ROPE [0, {res.rope[1]:.4f}]",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=9,
                color=MUTED,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
            )
            ax.set_yticks([])
            ax.set_xlim(0, top)
            ax.set_title(
                f"$\\mathbf{{{letter}}}$   {titles[(key, name)]}",
                loc="left",
                fontsize=11.5,
                color=INK,
            )
            paper_style(ax)
            ax.spines["left"].set_visible(False)
            print(
                f"{key} {name}: ROPE {res.rope[1]:.4f}, CI [{res.ci[0]:.4f}, {res.ci[1]:.4f}], "
                f"{res.decision}"
            )
        axes[-1].set_xlabel("distance between the two posteriors")
        fig.legend(
            handles=[
                Patch(color=GREY, alpha=0.55, label="null: WinBUGS against itself"),
                Line2D([], [], color=TEAL, lw=1.6, label="observed: PyMC against WinBUGS"),
                Line2D([], [], color=TEAL, lw=3, label="90 % interval of the observed"),
                Patch(color=GREY, alpha=0.14, label="ROPE (up to the dashed line)"),
            ],
            loc="lower center",
            ncol=2,
            frameon=False,
            fontsize=9.5,
            labelcolor=INK,
            bbox_to_anchor=(0.5, 0.0),
        )
        fig.tight_layout(rect=(0, 0.08, 1, 1), h_pad=1.4)
        fig.savefig(OUT / "bootstrap.png", dpi=250)


def rope_rule() -> None:
    """Schematic of the ROPE decision rule (no data): three observed intervals against one ROPE."""
    rc = {"font.family": ["Inter", "DejaVu Sans"], "font.size": 11}
    cases = [
        ("inside: indistinguishable", (0.12, 0.55), TEAL),
        ("overlapping: inconclusive", (0.45, 0.95), ORANGE),
        ("outside: different", (0.85, 1.25), INK),
    ]
    rope = 0.7
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(7.4, 2.4))
        ax.axvspan(0, rope, color=GREY, alpha=0.18, lw=0)
        ax.axvline(rope, color=MUTED, lw=1, ls=(0, (3, 2)))
        ax.text(
            0.03,
            3.3,
            "ROPE: 0 to the null's\n97.5th percentile",
            ha="left",
            va="center",
            fontsize=9.5,
            color=MUTED,
        )
        for i, (label, (lo, hi), colour) in enumerate(cases):
            y = 2.4 - i
            ax.plot([lo, hi], [y, y], color=colour, lw=5, solid_capstyle="butt")
            ax.text(
                1.38, y, label, va="center", fontsize=10.5, color=colour, fontweight="semibold"
            )
        ax.set(xlim=(0, 2.25), ylim=(0, 4.1), yticks=[])
        ax.set_xticks([0, rope], ["0", "ROPE edge"])
        ax.set_xlabel(
            "distance between the two posteriors  (90 % interval of the observed)", fontsize=10
        )
        paper_style(ax)
        ax.spines["left"].set_visible(False)
        fig.tight_layout()
        fig.savefig(OUT / "rope_rule.png", dpi=250)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    saved = pd.read_csv(DATA / "pymc_draws.csv")
    funnel(saved)
    comparison(saved)
    rope_rule()
    print(f"figures written to {OUT}")
