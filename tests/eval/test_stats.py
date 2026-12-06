from __future__ import annotations

import pytest

from bog.eval import stats as s


def test_quantile_interpolates() -> None:
    assert s.quantile([0.0, 10.0], 0.25) == 2.5
    assert s.quantile([1.0, 2.0, 3.0], 1.0) == 3.0
    assert s.quantile([4.0], 0.5) == 4.0


def test_a_ratio_is_weighted_and_its_interval_brackets_it() -> None:
    units: list[s.Unit] = [("a", 1.0, True), ("a", 1.0, False), ("b", 2.0, True), ("c", 4.0, False)]
    e = s.ratio(units)
    assert e.value == pytest.approx(3 / 8)
    assert (e.events, e.units, e.bound) == (2, 4, None)
    assert e.low is not None and e.high is not None and e.value is not None and e.low <= e.value <= e.high
    assert s.ratio(units) == e, "the same resamples every time"


def test_a_ratio_without_events_gives_a_bound_and_without_units_nothing() -> None:
    e = s.ratio([("a", 1.0, False), ("b", 1.0, False), ("c", 1.0, False), ("d", 1.0, False)])
    assert (e.value, e.low, e.bound) == (0.0, None, 0.75)
    assert s.ratio([]) == s.Estimate(None, None, None, 0, 0)


def test_a_paired_difference_on_the_same_clusters() -> None:
    units: list[s.PairedUnit] = [("a", 1.0, False, True), ("b", 1.0, True, True), ("c", 2.0, False, False)]
    d = s.paired_difference(units)
    assert d.value == pytest.approx(1 / 4)
    assert d.low is not None and d.high is not None and d.value is not None and d.low <= d.value <= d.high
    assert s.paired_difference([]) == s.Difference(None, None, None)


def test_a_weighted_mean() -> None:
    assert s.weighted_mean([(1.0, 2.0), (3.0, 6.0)]) == 5.0
    assert s.weighted_mean([]) is None
