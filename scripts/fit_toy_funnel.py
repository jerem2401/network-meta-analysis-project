"""Fit the one-level toy model (Betancourt & Girolami 2013) to the 22 beta-blocker trials,
centred and non-centred, and save the draws needed for the funnel figure.

Each trial is summarised by its observed log odds ratio y_i and the usual standard error s_i:
    y_i ~ N(delta_i, s_i^2),  delta_i ~ N(d, sigma^2)
with the priors of the notebook (d ~ N(0, 100^2), sigma ~ U(0, 5)) and default NUTS settings.

Usage (from the repository root):  uv run python scripts/fit_toy_funnel.py
Writes data/beta_blockers/toy_funnel_draws.csv; plot it with scripts/plot_toy_funnel.py.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm

warnings.filterwarnings("ignore", message="ArviZ is undergoing a major refactor")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "beta_blockers"
TRIAL = 0  # trial 1: a small trial, whose effect is pulled hardest towards d


def trial_summaries() -> tuple[np.ndarray, np.ndarray]:
    """Observed log odds ratio of each trial and its standard error."""
    df = pd.read_csv(DATA / "beta_blockers.csv")
    rc, nc = df["nbr_of_events_ri1"].to_numpy(float), df["nbr_of_patients_ni1"].to_numpy(float)
    rt, nt = df["nbr_of_events_ri2"].to_numpy(float), df["nbr_of_patients_ni2"].to_numpy(float)
    y = np.log(rt / (nt - rt)) - np.log(rc / (nc - rc))
    s = np.sqrt(1 / rt + 1 / (nt - rt) + 1 / rc + 1 / (nc - rc))
    return y, s


def fit(y: np.ndarray, s: np.ndarray, centred: bool) -> pd.DataFrame:
    """Sample the toy model and return one row per draw."""
    with pm.Model():
        d = pm.Normal("d", 0, 100)
        sigma = pm.Uniform("sigma", 0, 5)
        if centred:
            delta = pm.Normal("delta", d, sigma, shape=len(y))
        else:
            z = pm.Normal("z", 0, 1, shape=len(y))
            delta = pm.Deterministic("delta", d + sigma * z)
        pm.Normal("y", delta, s, observed=y)
        trace = pm.sample(2000, tune=1000, chains=4, random_seed=42, progressbar=False)
    post = trace.posterior
    chains, draws = post.sizes["chain"], post.sizes["draw"]
    d_draws, sigma_draws = post["d"].values.ravel(), post["sigma"].values.ravel()
    delta_1 = post["delta"].values[..., TRIAL].ravel()
    return pd.DataFrame(
        {
            "parameterisation": "centred" if centred else "non-centred",
            "chain": np.repeat(np.arange(chains), draws),
            "draw": np.tile(np.arange(draws), chains),
            "d": d_draws,
            "sigma": sigma_draws,
            "delta_1": delta_1,
            "z_1": (delta_1 - d_draws) / sigma_draws,
            "diverging": trace.sample_stats.diverging.values.ravel(),
        }
    )


if __name__ == "__main__":
    y, s = trial_summaries()
    out = pd.concat([fit(y, s, centred=True), fit(y, s, centred=False)], ignore_index=True)
    path = DATA / "toy_funnel_draws.csv"
    out.to_csv(path, index=False, float_format="%.6g")
    print(
        f"wrote {path.relative_to(ROOT)}: {len(out)} rows;",
        out.groupby("parameterisation")["diverging"].sum().to_dict(),
        "divergences",
    )
