"""
Test whether two independently sampled posterior distributions
(method_a vs method_b) are practically equivalent, using:

- One or more user-selected Metric classes (Wasserstein, a custom
  boundary-concentration metric, or your own subclass) as
  shape-comparison statistics
- Bootstrap resampling (draw-level, on already-uncorrelated samples)
  to get a sampling distribution for each metric: observed
  (method_a vs method_b) and null (method_a vs itself)
- A ROPE calibrated from method_a's own resampling noise (not an
  arbitrary threshold), with individually overridable bounds where
  domain knowledge is available (e.g. non-negative metrics)
- A quantile-based CI (not HDI) for the final decision, per Etz et al.
  2024 ("HDI+ROPE is incoherent")

Inputs are assumed already uncorrelated (~iid) draws -- do your own
decorrelation upstream before calling compare_methods.

Null construction: null = method_a vs itself, in two stages. Each
replicate draws two simulated samples of sizes (n_a, n_b) from method_a
(with replacement), then resamples each of them at its own size, as the
observed comparison does, so null and observed share the same sample
sizes and the same two layers of noise (finite sample + bootstrap).
This answers "does method_b reproduce method_a, within
method_a's own achievable precision" -- appropriate when method_a is
treated as the reference. State which question you're asking (e.g. in
accompanying markdown/notes) since this construction is NOT symmetric:
swapping which array is "method_a" changes the ROPE.

Adding a new metric: subclass Metric, override compute(), pass an
instance in the `metrics` list. No other code needs to change.
"""

from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import pandas as pd
from numpy.random import Generator
from abc import ABC, abstractmethod
from pydantic import BaseModel, ConfigDict
from scipy.stats import wasserstein_distance

FloatArray = npt.NDArray[np.floating]


# --------------------------------------------------------------- metrics --
class Metric(BaseModel, ABC):
    """Base class for a two-sample comparison statistic. Subclass and
    override compute() to add a new metric -- everything else in the
    script (bootstrap, null, ROPE+CI decision) works generically over
    whatever metrics are passed in."""

    name: str
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @abstractmethod
    def compute(self, x: FloatArray, y: FloatArray) -> float:
        """Compute this metric's discrepancy statistic between two samples.

        Args:
            x: First sample.
            y: Second sample.

        Returns:
            A non-negative discrepancy value (unless a subclass documents
            otherwise -- see rope_ci_decision's rope_lower/rope_upper
            overrides for how to handle signed metrics).
        """


class WassersteinMetric(Metric):
    name: str = "wasserstein"

    def compute(self, x: FloatArray, y: FloatArray) -> float:
        return float(wasserstein_distance(x, y))


class LowerBoundaryConcentrationDifference(Metric):
    """Difference in how much probability mass sits in a given interval
    [integrate_from, integrate_to], measured as the average empirical
    CDF value over that interval. Useful for parameters bounded near a
    boundary (e.g. a variance/scale parameter near 0), where you want a
    targeted diagnostic for boundary pile-up rather than a general
    shape-difference statistic.

    Computed in closed form (exact, O(n log n) via sorting) as the
    analytic integral of a step function -- this is NOT an
    approximation, so there is no accuracy/speed benefit to routing it
    through a general-purpose CDF/quadrature library instead.
    """

    name: str = "lower_boundary_concentration_difference"
    integrate_from: float
    integrate_to: float

    def boundary_concentration_index(self, distribution: FloatArray) -> float:
        """Average empirical CDF value over [integrate_from, integrate_to].

        Args:
            distribution: Sample to compute the index for.

        Returns:
            (1/(b-a)) * integral_a^b F(t) dt, where F is the empirical
            CDF of `distribution`, a = integrate_from, b = integrate_to.
            Computed via the closed-form per-point decomposition
            integral_a^b F(t) dt = (1/n) * sum_i max(0, b - max(a, x_i)).
        """
        a, b = self.integrate_from, self.integrate_to
        width = b - a
        contributions = np.clip(b - np.clip(distribution, a, None), 0, None)
        area = np.sum(contributions) / len(distribution)
        return float(area / width)

    def compute(self, x: FloatArray, y: FloatArray) -> float:
        return abs(self.boundary_concentration_index(x) - self.boundary_concentration_index(y))


# -------------------------------------------------------------- decision --
class StatResult(NamedTuple):
    rope: tuple[float, float]
    ci: tuple[float, float]
    decision: str


def bootstrap_stats(
    x: FloatArray,
    y: FloatArray,
    metrics: list[Metric],
    n_boot: int,
    rng: Generator,
) -> dict[str, FloatArray]:
    """Repeatedly resample (with replacement) from x and y, each at its
    own size, and compute every metric in `metrics` each time.

    Args:
        x: First pool to resample from.
        y: Second pool to resample from.
        metrics: Metrics to evaluate on each resample pair.
        n_boot: Number of bootstrap iterations.
        rng: Random generator (single shared stream, so results are
            reproducible given the same seed).

    Returns:
        Dict mapping each metric's name to an array of length n_boot
        containing that metric's value on each resample pair.
    """

    vals: dict[str, FloatArray] = {m.name: np.empty(n_boot) for m in metrics}
    for i in range(n_boot):
        x_sample = rng.choice(x, size=len(x), replace=True)
        y_sample = rng.choice(y, size=len(y), replace=True)
        for m in metrics:
            vals[m.name][i] = m.compute(x_sample, y_sample)
    return vals


def two_stage_null_stats(
    reference: FloatArray,
    metrics: list[Metric],
    n_boot: int,
    rng: Generator,
    n_x: int,
    n_y: int,
) -> dict[str, FloatArray]:
    """Null distribution of every metric in `metrics` when both samples
    come from `reference`, reproducing the observed comparison step by step.

    Each replicate (1) draws two simulated samples of sizes n_x and n_y
    from `reference` (with replacement), then (2) resamples each simulated
    sample at its own size, the same bootstrap step bootstrap_stats applies
    to the observed samples, and computes every metric on the resampled pair.

    Args:
        reference: Pool the null is built from (method_a).
        metrics: Metrics to evaluate on each replicate.
        n_boot: Number of null replicates.
        rng: Random generator (single shared stream).
        n_x: Size of the first simulated sample (n_a in the observed comparison).
        n_y: Size of the second simulated sample (n_b in the observed comparison).

    Returns:
        Dict mapping each metric's name to an array of length n_boot
        containing that metric's value on each null replicate.
    """

    vals: dict[str, FloatArray] = {m.name: np.empty(n_boot) for m in metrics}
    for i in range(n_boot):
        x_simulated = rng.choice(reference, size=n_x, replace=True)
        y_simulated = rng.choice(reference, size=n_y, replace=True)
        x_sample = rng.choice(x_simulated, size=n_x, replace=True)
        y_sample = rng.choice(y_simulated, size=n_y, replace=True)
        for m in metrics:
            vals[m.name][i] = m.compute(x_sample, y_sample)
    return vals


def quantile_interval(values: FloatArray, level: float) -> tuple[float, float]:
    """Central (100*level)% quantile interval of `values`.

    Args:
        values: Sample to compute the interval from.
        level: Central probability mass to include, e.g. 0.90 for a
            90% interval (5th to 95th percentile).

    Returns:
        (lower, upper) quantile bounds.
    """
    alpha = 1 - level
    lower = float(np.percentile(values, 100 * alpha / 2))
    upper = float(np.percentile(values, 100 * (1 - alpha / 2)))
    return lower, upper


def rope_ci_decision(
    obs_vals: FloatArray,
    null_vals: FloatArray,
    ci_level: float = 0.90,
    rope_pct: float = 95,
    rope_lower: float | None = None,
    rope_upper: float | None = None,
) -> StatResult:
    """Decide equivalence by comparing a CI (from obs_vals) against a
    ROPE (from null_vals). Both bounds are quantile-based (never
    density/HDI) -- that is the dimension of consistency that matters,
    per Etz et al. 2024.

    ROPE defaults to the central rope_pct% quantile interval of
    null_vals (rope_pct given as a percentage, e.g. 95 -> central 95%,
    i.e. 2.5th to 97.5th percentile), i.e. the general, metric-agnostic
    case. Either bound can be overridden with domain knowledge -- e.g. non-negative distance
    metrics (Wasserstein, the boundary-concentration metric here) have
    a true domain floor at 0, which is a principled constraint, not a
    data-fit quantile (a data-driven lower bound would jitter above 0
    purely from noise, penalizing observed distances that happen to be
    even smaller than typical null noise -- which should count as MORE
    evidence of equivalence, not less; verified empirically in earlier
    testing). compare_methods passes rope_lower=0.0 for exactly this
    reason; the function itself stays fully general.

    Args:
        obs_vals: Bootstrap distribution of the observed (method_a vs
            method_b) statistic.
        null_vals: Bootstrap distribution of the null statistic.
        ci_level: Central probability mass for the CI, e.g. 0.90.
        rope_pct: Central probability mass for the default (computed)
            ROPE, e.g. 95.
        rope_lower: If given, overrides the computed ROPE lower bound.
        rope_upper: If given, overrides the computed ROPE upper bound.

    Returns:
        StatResult with the final (rope, ci, decision) -- decision is
        one of "ACCEPT equivalence (CI entirely inside ROPE)",
        "REJECT equivalence (CI entirely outside ROPE)", or
        "INCONCLUSIVE (CI partially overlaps ROPE)".
    """
    computed_lower, computed_upper = quantile_interval(null_vals, rope_pct / 100)
    final_rope_lower = rope_lower if rope_lower is not None else computed_lower
    final_rope_upper = rope_upper if rope_upper is not None else computed_upper
    ci_lower, ci_upper = quantile_interval(obs_vals, ci_level)

    if ci_lower >= final_rope_lower and ci_upper <= final_rope_upper:
        decision = "ACCEPT equivalence (CI entirely inside ROPE)"
    elif ci_lower > final_rope_upper or ci_upper < final_rope_lower:
        decision = "REJECT equivalence (CI entirely outside ROPE)"
    else:
        decision = "INCONCLUSIVE (CI partially overlaps ROPE)"

    return StatResult(
        rope=(final_rope_lower, final_rope_upper), ci=(ci_lower, ci_upper), decision=decision
    )


# ------------------------------------------------------------------- main --
def compare_methods(
    method_a: FloatArray,
    method_b: FloatArray,
    metrics: list[Metric],
    n_boot: int = 1000,
    ci_level: float = 0.90,
    rope_pct: float = 95,
    seed: int = 0,
    rope_lower: float | None = 0.0,
) -> dict[str, StatResult]:
    """Compare method_a and method_b via bootstrap + ROPE/CI, over one
    or more metrics.

    Args:
        method_a: 1D array of already-uncorrelated (iid) posterior
            draws, treated as the reference for the null.
        method_b: 1D array of already-uncorrelated (iid) posterior draws.
        metrics: Metrics to evaluate.
        n_boot: Number of bootstrap iterations.
        ci_level: Central probability mass for the CI.
        rope_pct: Central probability mass for the ROPE's computed
            bound(s).
        seed: Seed for the single rng stream used throughout (fully
            reproducible given the same seed and inputs).
        rope_lower: Passed through to rope_ci_decision for every metric.
            Defaults to 0.0, since both bundled metrics (Wasserstein,
            LowerBoundaryConcentrationDifference) are non-negative by
            construction. Set to None if you add a signed metric and
            want the ROPE's lower bound computed from null_vals instead.

    Returns:
        Dict mapping each metric's name to its StatResult.
    """

    rng = np.random.default_rng(seed)
    method_a = np.asarray(method_a).ravel()
    method_b = np.asarray(method_b).ravel()
    n_a, n_b = len(method_a), len(method_b)

    # observed: method_a vs method_b, each at its own natural size
    obs_vals_by_metric = bootstrap_stats(method_a, method_b, metrics, n_boot, rng)

    # null: method_a vs itself, with the same sample sizes (n_a, n_b) and
    # the same two layers of noise (finite sample + bootstrap) as observed
    null_vals_by_metric = two_stage_null_stats(method_a, metrics, n_boot, rng, n_x=n_a, n_y=n_b)

    results: dict[str, StatResult] = {}
    for comparison_metric in obs_vals_by_metric:
        obs_vals = obs_vals_by_metric[comparison_metric]
        null_vals = null_vals_by_metric[comparison_metric]
        results[comparison_metric] = rope_ci_decision(
            obs_vals, null_vals, ci_level, rope_pct, rope_lower=rope_lower
        )

    return results


def report_comparison(results: dict[str, StatResult]) -> pd.DataFrame:
    """Tabulate the ROPE, CI and decision of each metric returned by compare_methods.

    Args:
        results: Output of compare_methods.

    Returns:
        One row per metric, with the ROPE bounds (method_a's self-noise),
        the CI bounds (observed method_a vs method_b discrepancy) and the
        decision.
    """
    return pd.DataFrame(
        [
            {
                "ROPE lower": res.rope[0],
                "ROPE upper": res.rope[1],
                "CI lower": res.ci[0],
                "CI upper": res.ci[1],
                "decision": res.decision,
            }
            for res in results.values()
        ],
        index=pd.Index(list(results), name="metric"),
    ).round(4)