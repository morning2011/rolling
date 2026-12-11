"""
Regression tests for numerically stable rolling skewness / kurtosis.

A large constant offset of the readings (a change of sensor origin) used
to make the raw power sums cancel catastrophically, producing enormous
or NaN skewness/kurtosis even though every window's shape was unchanged.
These tests pin the required origin/unit invariance, degenerate results
and bounded-window behaviour to an absolute tolerance of 1e-8 (the
tolerance required by the task).
"""

import math

import pytest

from rolling.apply import Apply
from rolling.stats import Skew, Kurtosis


ABS_TOL = 1e-8


def _stable_skew(seq):
    """Independent stable batch skewness (pandas-adjusted convention)."""
    vals = list(seq)
    n = len(vals)
    if n <= 2:
        return float("nan")
    anchor = vals[0]
    shifted = [x - anchor for x in vals]
    mean = math.fsum(shifted) / n
    deviations = [x - mean for x in shifted]
    m2 = math.fsum(x * x for x in deviations) / n
    m3 = math.fsum(x ** 3 for x in deviations) / n
    if m2 <= 1e-14:
        return float("nan")
    return math.sqrt(n * (n - 1)) * m3 / ((n - 2) * math.sqrt(m2) ** 3)


def _stable_kurtosis(seq):
    """Independent stable batch excess kurtosis (pandas-adjusted)."""
    vals = list(seq)
    n = len(vals)
    if n <= 3:
        return float("nan")
    anchor = vals[0]
    shifted = [x - anchor for x in vals]
    mean = math.fsum(shifted) / n
    deviations = [x - mean for x in shifted]
    m2 = math.fsum(x * x for x in deviations) / n
    m4 = math.fsum(x ** 4 for x in deviations) / n
    if m2 <= 1e-14:
        return float("nan")
    return ((n * n - 1) * m4 / (m2 * m2) - 3 * (n - 1) ** 2) / (
        (n - 2) * (n - 3)
    )


SENSOR_SERIES = [
    3, -8, 1, 7, -2, 8, 1, -7, -2, 9, 3, 4, -6, 2, 5, -1,
    0, 6, -4, 8, 2, -3, 7, -5, 1, 9, -2, 4, 0, -7, 3, 6,
]

FLOAT_SERIES = [
    3.2, -8.1, 4.2, 7.7, -2.1, 0.0, 0.0, -2.1, -2.9, 2.4, 3.6,
    -1.3, 5.5, -4.4, 0.7, 2.2,
]

LARGE_SHIFTS = [10**3, 10**6, 10**9, 10**12, 10**15, -10**12]


@pytest.mark.parametrize("shift", LARGE_SHIFTS)
@pytest.mark.parametrize("window_size", [3, 4, 5, 8])
@pytest.mark.parametrize("window_type", ["fixed", "variable"])
def test_skew_invariant_to_origin_shift(shift, window_size, window_type):
    base = list(Skew(SENSOR_SERIES, window_size, window_type=window_type))
    shifted = [x + shift for x in SENSOR_SERIES]
    got = list(Skew(shifted, window_size, window_type=window_type))

    assert len(got) == len(base)
    for g, b in zip(got, base):
        if math.isfinite(b):
            assert math.isfinite(g)
            assert abs(g - b) <= ABS_TOL, (g, b, shift, window_size)
        else:
            assert math.isnan(g)


@pytest.mark.parametrize("shift", LARGE_SHIFTS)
@pytest.mark.parametrize("window_size", [4, 5, 6, 8])
@pytest.mark.parametrize("window_type", ["fixed", "variable"])
def test_kurtosis_invariant_to_origin_shift(shift, window_size, window_type):
    base = list(Kurtosis(SENSOR_SERIES, window_size, window_type=window_type))
    shifted = [x + shift for x in SENSOR_SERIES]
    got = list(Kurtosis(shifted, window_size, window_type=window_type))

    assert len(got) == len(base)
    for g, b in zip(got, base):
        if math.isfinite(b):
            assert math.isfinite(g)
            assert abs(g - b) <= ABS_TOL, (g, b, shift, window_size)
        else:
            assert math.isnan(g)


@pytest.mark.parametrize("shift", [10**6, 10**12])
@pytest.mark.parametrize("window_size", [3, 5, 7])
def test_shifted_skew_matches_stable_batch_statistic(shift, window_size):
    shifted = [x + shift for x in SENSOR_SERIES]
    got = list(Skew(shifted, window_size))
    expected = list(Apply(shifted, window_size, operation=_stable_skew))
    assert pytest.approx(got, abs=ABS_TOL, nan_ok=True) == expected


@pytest.mark.parametrize("shift", [10**6, 10**12])
@pytest.mark.parametrize("window_size", [4, 5, 7])
def test_shifted_kurtosis_matches_stable_batch_statistic(shift, window_size):
    shifted = [x + shift for x in SENSOR_SERIES]
    got = list(Kurtosis(shifted, window_size))
    expected = list(Apply(shifted, window_size, operation=_stable_kurtosis))
    assert pytest.approx(got, abs=ABS_TOL, nan_ok=True) == expected


@pytest.mark.parametrize("scale", [1000, 0.001, 10**6, 2.5])
@pytest.mark.parametrize("window_size", [3, 5])
def test_skew_preserves_shape_under_positive_unit_scale(scale, window_size):
    base = list(Skew(FLOAT_SERIES, window_size))
    scaled = [x * scale for x in FLOAT_SERIES]
    got = list(Skew(scaled, window_size))
    for g, b in zip(got, base):
        if math.isfinite(b):
            assert abs(g - b) <= ABS_TOL, (g, b, scale)
        else:
            assert math.isnan(g)


@pytest.mark.parametrize("scale", [-1, -3.7])
@pytest.mark.parametrize("window_size", [3, 5])
def test_skew_sign_follows_reflection(scale, window_size):
    base = list(Skew(FLOAT_SERIES, window_size))
    scaled = [x * scale for x in FLOAT_SERIES]
    got = list(Skew(scaled, window_size))
    for g, b in zip(got, base):
        if math.isfinite(b):
            assert abs(g - (-b)) <= ABS_TOL, (g, b, scale)
        else:
            assert math.isnan(g)


@pytest.mark.parametrize("scale", [1000, 0.001, -1, -3.7, 10**6])
@pytest.mark.parametrize("window_size", [4, 5])
def test_kurtosis_invariant_to_any_nonzero_unit_scale(scale, window_size):
    base = list(Kurtosis(FLOAT_SERIES, window_size))
    scaled = [x * scale for x in FLOAT_SERIES]
    got = list(Kurtosis(scaled, window_size))
    for g, b in zip(got, base):
        if math.isfinite(b):
            assert abs(g - b) <= ABS_TOL, (g, b, scale)
        else:
            assert math.isnan(g)


@pytest.mark.parametrize("values", [[7] * 12, [10**12 + 3] * 10, [0.0] * 8, [-42] * 6])
@pytest.mark.parametrize("window_size", [3, 4, 5])
def test_constant_windows_return_nan(values, window_size):
    for value in Skew(values, window_size):
        assert math.isnan(value)
    for value in Kurtosis(values, max(window_size, 4)):
        assert math.isnan(value)


def test_insufficient_observations_are_nan_in_variable_windows():
    skew_values = list(Skew([1, 2, 3], 5, window_type="variable"))
    assert len(skew_values) == 3
    assert math.isnan(skew_values[0])
    assert math.isnan(skew_values[1])
    assert abs(skew_values[2]) < ABS_TOL  # [1, 2, 3] is symmetric

    kurt_values = list(Kurtosis([1, 2, 3, 4], 6, window_type="variable"))
    assert len(kurt_values) == 4
    assert all(math.isnan(v) for v in kurt_values[:3])
    assert math.isfinite(kurt_values[3])


def test_shrinking_variable_windows_use_only_retained_observations():
    series = SENSOR_SERIES[:11]
    window_size = 5
    got_skew = list(Skew(series, window_size, window_type="variable"))
    expected_skew = list(
        Apply(series, window_size, operation=_stable_skew, window_type="variable")
    )
    assert pytest.approx(got_skew, abs=ABS_TOL, nan_ok=True) == expected_skew

    got_kurt = list(Kurtosis(series, 5, window_type="variable"))
    expected_kurt = list(
        Apply(series, 5, operation=_stable_kurtosis, window_type="variable")
    )
    assert pytest.approx(got_kurt, abs=ABS_TOL, nan_ok=True) == expected_kurt

    # The final shrinking windows are exactly the trailing prefixes.
    assert math.isnan(got_skew[-1])  # single retained observation
    assert math.isnan(got_kurt[-2])  # two retained observations


def test_indexed_windows_remain_stable_under_shift():
    indexed = list(
        zip(
            [1, 2, 3, 7, 8, 9, 10, 11, 20, 23, 24, 27],
            [5, 6, 5, 5, 4, 3, 5, 7, 3, 3, 3, 5],
        )
    )
    for window_size in [1, 3, 5, 7]:
        shifted = [(index, value + 10**9) for index, value in indexed]
        got = list(Skew(shifted, window_size, window_type="indexed"))
        expected = list(
            Apply(shifted, window_size, operation=_stable_skew, window_type="indexed")
        )
        assert pytest.approx(got, abs=ABS_TOL, nan_ok=True) == expected


def test_storage_is_bounded_by_window_capacity():
    window_size = 37
    rolling = Skew(range(1000), window_size)
    next(rolling)
    assert len(rolling._buffer) <= window_size

    rolling_kurt = Kurtosis(range(1000), window_size)
    next(rolling_kurt)
    assert len(rolling_kurt._buffer) <= window_size


def test_long_stream_stays_accurate_and_flat_across_history():
    window_size = 64
    series = [float((i * 7 + (i % 13)) % 97 - 48) for i in range(20000)]

    skew_values = list(Skew(series, window_size))
    kurt_values = list(Kurtosis(series, window_size))

    assert len(skew_values) == len(series) - window_size + 1
    assert len(kurt_values) == len(series) - window_size + 1
    assert abs(skew_values[-1] - _stable_skew(series[-window_size:])) <= ABS_TOL
    assert abs(kurt_values[-1] - _stable_kurtosis(series[-window_size:])) <= ABS_TOL

    # Integer-valued readings shifted by 1e12 stay exactly representable
    # on the float grid, so the long-stream shape is preserved exactly.
    shifted = [x + 1e12 for x in series]
    shifted_skew = list(Skew(shifted, window_size))
    shifted_kurt = list(Kurtosis(shifted, window_size))
    max_skew_diff = max(
        abs(a - b) for a, b in zip(skew_values, shifted_skew)
        if math.isfinite(a) and math.isfinite(b)
    )
    max_kurt_diff = max(
        abs(a - b) for a, b in zip(kurt_values, shifted_kurt)
        if math.isfinite(a) and math.isfinite(b)
    )
    assert max_skew_diff <= ABS_TOL
    assert max_kurt_diff <= ABS_TOL
