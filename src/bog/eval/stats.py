"""Weighted shares over sampled turns, with percentile intervals from a
bootstrap that resamples sessions, since turns of one session are not
independent."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

BOOTSTRAP_REPLICATES = 2_000
BOOTSTRAP_SEED = 20261202  # fixed, so a run's intervals are the same in every report
CONFIDENCE = 0.95
# With no event in n sessions, the one-sided 95% bound on the share is about 3/n.
NO_EVENT_BOUND = 3.0

Unit = tuple[str, float, bool]  # cluster, weight, event
PairedUnit = tuple[str, float, bool, bool]  # cluster, weight, event in the first arm, in the second


@dataclass(frozen=True)
class Estimate:
    """A weighted share: its value (None with no units), the bootstrap
    interval, the unweighted counts, and the one-sided bound when no unit had
    the event."""

    value: float | None
    low: float | None
    high: float | None
    events: int
    units: int
    bound: float | None = None


@dataclass(frozen=True)
class Difference:
    value: float | None
    low: float | None
    high: float | None


def quantile(ordered: list[float], q: float) -> float:
    position = q * (len(ordered) - 1)
    below = math.floor(position)
    above = min(below + 1, len(ordered) - 1)
    return ordered[below] + (ordered[above] - ordered[below]) * (position - below)


def bootstrap(clusters: list[str], statistic: Callable[[list[str]], float | None]) -> tuple[float, float]:
    """A percentile interval for the statistic over resamples of the clusters
    with replacement, the same resamples in every call; a resample where the
    statistic is undefined is skipped."""
    rng = random.Random(BOOTSTRAP_SEED)
    replicates: list[float] = []
    for _ in range(BOOTSTRAP_REPLICATES):
        value = statistic(rng.choices(clusters, k=len(clusters)))
        if value is not None:
            replicates.append(value)
    replicates.sort()
    tail = (1 - CONFIDENCE) / 2
    return quantile(replicates, tail), quantile(replicates, 1 - tail)


def ratio(units: list[Unit]) -> Estimate:
    """The weights with the event over all weights, with an interval from
    resampling the units' clusters."""
    if not units:
        return Estimate(None, None, None, 0, 0)
    events = sum(1 for _, _, hit in units if hit)
    if events == 0:
        sessions = len({cluster for cluster, weight, _ in units if weight > 0})
        return Estimate(0.0, None, None, 0, len(units), min(1.0, NO_EVENT_BOUND / max(sessions, 1)))
    clusters = sorted({cluster for cluster, _, _ in units})
    num = dict.fromkeys(clusters, 0.0)
    den = dict.fromkeys(clusters, 0.0)
    for cluster, weight, hit in units:
        den[cluster] += weight
        num[cluster] += weight if hit else 0.0

    def share(draw: list[str]) -> float | None:
        total = sum(den[c] for c in draw)
        return sum(num[c] for c in draw) / total if total > 0 else None

    low, high = bootstrap(clusters, share)
    return Estimate(sum(num.values()) / sum(den.values()), low, high, events, len(units))


def paired_difference(units: list[PairedUnit]) -> Difference:
    """The weighted share with the second event less the share with the
    first, both arms on the same resampled clusters in each replicate."""
    if not units:
        return Difference(None, None, None)
    clusters = sorted({cluster for cluster, _, _, _ in units})
    gain = dict.fromkeys(clusters, 0.0)
    den = dict.fromkeys(clusters, 0.0)
    for cluster, weight, first, second in units:
        den[cluster] += weight
        gain[cluster] += weight * (int(second) - int(first))

    def difference(draw: list[str]) -> float | None:
        total = sum(den[c] for c in draw)
        return sum(gain[c] for c in draw) / total if total > 0 else None

    low, high = bootstrap(clusters, difference)
    return Difference(sum(gain.values()) / sum(den.values()), low, high)


def weighted_mean(values: list[tuple[float, float]]) -> float | None:
    """Of (weight, value) pairs; None with no weight."""
    total = sum(w for w, _ in values)
    return sum(w * v for w, v in values) / total if total > 0 else None
