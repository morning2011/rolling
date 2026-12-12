"""
Regression tests for rolling.Product overflow / underflow recovery.

The original incremental product kept a single floating-point running
product and removed leaving values with division.  Once an intermediate
product overflowed to ``inf`` (or underflowed to ``0.0``) the state was
sticky: every later window kept reporting ``inf`` even after all
extreme readings had left the window.

The implementation now keeps an exact scaled-integer representation of
the current window product and only materialises a float when the value
is read.  These tests pin down the required behaviour:

* every representable window product is recovered as a finite float with
  relative error well below 1e-10 (the task tolerance);
* the sign and the exact zero count still describe the current window;
* readings that have left the window cannot affect the answer;
* fixed / variable / indexed window semantics and extend() are unchanged;
* memory is bounded by the current window size.
"""

import math
import random
from decimal import Decimal, getcontext

import pytest

from rolling import Product
from rolling.apply import Apply


TOL = 1e-10


def _sequential_product(values):
    product = 1
    for value in values:
        product *= value
    return product


def _decimal_product(window, precision=80):
    getcontext().prec = precision
    product = Decimal(1)
    for value in window:
        product *= Decimal(value)
    return product


def _assert_matches_decimal(got, sequence, window_size, indices=None):
    """Compare every output of a Product run with a Decimal oracle.

    Windows whose exact product lies in the normal finite float band
    must be finite and within TOL relative error.  Genuinely
    out-of-range products must be +/-inf with the correct sign.
    Subnormal/underflow products are only required to be zero or finite.
    """
    if indices is None:
        windows = [sequence[i:i + window_size]
                   for i in range(len(got))]
    else:
        windows = []
        start = 0
        for i, index in enumerate(indices):
            while start <= i and indices[start] <= index - window_size:
                start += 1
            windows.append(sequence[start:i + 1])

    for result, window in zip(got, windows):
        if window and all(isinstance(x, int) for x in window):
            assert result == _sequential_product(window)
            assert isinstance(result, int)
            continue

        exact = _decimal_product(window)

        if exact == 0:
            assert result == 0
            continue

        if Decimal("1e-308") <= abs(exact) <= Decimal(
            "1.7976931348623157e308"
        ):
            assert math.isfinite(result), (window, result, exact)
            relative = abs(Decimal(result) - exact) / abs(exact)
            assert float(relative) <= TOL, (
                window, result, exact, float(relative)
            )
            assert (exact < 0) == (result < 0) or result == 0
        elif abs(exact) > Decimal("1.7976931348623157e308"):
            assert isinstance(result, float) and math.isinf(result)
            assert math.copysign(1.0, result) == (
                1.0 if exact > 0 else -1.0
            )


# ---------------------------------------------------------------------------
# The reported bug: extreme magnitudes, then a normal-range stream.
# ---------------------------------------------------------------------------

BUG_SEQUENCE = [
    1e300, 1e300, 1e300, 1e-300, 1e-300,
    1.0, 2.0, 3.0, 4.0, 5.0,
]


def test_sticky_infinity_is_recovered_in_fixed_windows():
    got = list(Product(BUG_SEQUENCE, 2))

    # First window is genuinely outside the float range.
    assert got[0] == float("inf")
    assert got[1] == float("inf")
    # As soon as the extreme readings leave, ordinary products return.
    assert got[2] == 1.0          # [1e300, 1e-300] (exact product ~ 1)
    assert got[4] == 1e-300      # [1e-300, 1.0]
    assert got[5] == 2.0         # [1.0, 2.0]
    assert got[6] == 6.0
    assert got[7] == 12.0
    assert got[8] == 20.0
    assert all(math.isfinite(v) for v in got[4:])


def test_minimal_overflow_then_normal():
    sequence = [1e308, 1e308, 1.0, 2.0, 3.0]
    got = list(Product(sequence, 2))
    assert math.isinf(got[0])
    assert got[1] == 1e308
    assert got[2] == 2.0
    assert got[3] == 6.0


def test_overflow_state_does_not_survive_eviction():
    # A single huge value followed by a long normal tail.  On the old
    # implementation every output after the overflow stayed inf.
    sequence = [1e300, 1e300] + list(range(1, 50))
    got = list(Product(sequence, 3))
    assert math.isinf(got[0])
    for i, value in enumerate(got[1:], start=1):
        assert math.isfinite(value), (i, value)
    # Last window is [47, 48, 49] (sequence tail) -> exact int product.
    assert got[-1] == 47 * 48 * 49


@pytest.mark.parametrize("window_type", ["fixed", "variable"])
def test_prompt_burst_matches_decimal_oracle_all_modes(window_type):
    got = list(Product(BUG_SEQUENCE, 3, window_type=window_type))
    if window_type == "fixed":
        windows = [BUG_SEQUENCE[i:i + 3]
                   for i in range(len(BUG_SEQUENCE) - 2)]
    else:
        windows = [BUG_SEQUENCE[max(0, i - 3):i]
                   for i in range(1, len(BUG_SEQUENCE) + 1)]
        windows += [BUG_SEQUENCE[len(BUG_SEQUENCE) - k:]
                    for k in range(2, 0, -1)]
    assert len(got) == len(windows)
    for result, window in zip(got, windows):
        exact = _decimal_product(window)
        if exact != 0 and Decimal("1e-308") <= abs(exact) <= Decimal(
            "1.7976931348623157e308"
        ):
            assert math.isfinite(result)
            assert float(abs(Decimal(result) - exact) / abs(exact)) <= TOL


def test_indexed_burst_matches_decimal_oracle():
    indices = list(range(len(BUG_SEQUENCE)))
    got = list(Product(list(zip(indices, BUG_SEQUENCE)), 3,
                        window_type="indexed"))
    _assert_matches_decimal(got, BUG_SEQUENCE, 3, indices=indices)


# ---------------------------------------------------------------------------
# Zeros and signs are the exact product of the current observations.
# ---------------------------------------------------------------------------

def test_fixed_zero_windows_and_recovery_between_zeros():
    sequence = [2.0, -3.0, 0.0, 5.0, -7.0, 0.0, 11.0]
    got = list(Product(sequence, 2))
    # Windows: [2,-3] -> -6; [-3,0] -> 0; [0,5] -> 0; [5,-7] -> -35
    # (the zero has left and the product recovers); [-7,0] -> 0; [0,11] -> 0.
    assert got == [-6.0, 0, 0, -35.0, 0, 0]


def test_variable_zero_windows_report_zero():
    sequence = [2.0, -3.0, 0.0, 5.0, -7.0, 0.0, 11.0]
    got = list(Product(sequence, 3, window_type="variable"))

    # Growing windows, full slides, then the two-item and one-item drain
    # tails. Every window containing a zero is exactly 0; the others
    # match the plain sequential product.
    expected_windows = [
        [2.0], [2.0, -3.0], [2.0, -3.0, 0.0],
        [-3.0, 0.0, 5.0], [0.0, 5.0, -7.0],
        [5.0, -7.0, 0.0], [-7.0, 0.0, 11.0],
        [0.0, 11.0], [11.0],
    ]
    assert len(got) == len(expected_windows)
    for result, window in zip(got, expected_windows):
        if any(x == 0 for x in window):
            assert result == 0
            assert isinstance(result, int)
        else:
            assert result == _sequential_product(window)


def test_indexed_zero_eviction_then_recovery():
    # w=2 with consecutive indices: the only zero is evicted together
    # with the preceding reading and the final window recovers to 35.
    values = [2.0, -3.0, 0.0, 5.0, 7.0]
    pairs = list(zip(range(len(values)), values))
    got = list(Product(pairs, 2, window_type="indexed"))
    assert got == [2.0, -6.0, 0, 0, 35.0]


def test_sign_parity_with_extreme_magnitudes():
    assert list(Product([-1e300, -1e300], 2))[0] == float("inf")
    negative_overflow = list(Product([-1e300, 1e300], 2))[0]
    assert negative_overflow == float("-inf")
    assert list(Product([-1.0, -2.0, 3.0, -4.0, -5.0], 2)) == [
        2.0, -6.0, -12.0, 20.0
    ]
    # Integer windows keep the exact integer sign and type.
    got = list(Product([-1, -2, -3], 2))
    assert got == [2, 6]
    assert all(isinstance(value, int) for value in got)


def test_zero_takes_precedence_over_non_finite():
    assert list(Product([float("inf"), 0.0, 3.0], 2)) == [0, 0]
    assert list(Product([float("nan"), 0.0], 2)) == [0]


# ---------------------------------------------------------------------------
# Randomised high-magnitude streams vs a high-precision oracle.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("window_size", [1, 2, 3, 31])
def test_random_extreme_stream_accuracy(window_size):
    rng = random.Random(4670)
    sequence = [
        math.ldexp(rng.uniform(-1, 1), rng.randint(-900, 900))
        for _ in range(2000)
    ]
    got = list(Product(sequence, window_size))
    _assert_matches_decimal(got, sequence, window_size)


def test_random_extreme_stream_all_modes_and_longer_window():
    rng = random.Random(4671)
    sequence = [
        math.ldexp(rng.uniform(-1, 1), rng.randint(-900, 900))
        for _ in range(4000)
    ]
    fixed = list(Product(sequence, 257))
    _assert_matches_decimal(fixed, sequence, 257)

    variable = list(Product(sequence, 31, window_type="variable"))
    expected_length = len(sequence) + 30
    assert len(variable) == expected_length

    indices = []
    tick = 0
    for _ in sequence:
        tick += rng.choice([0, 1, 2, 37])
        indices.append(tick)
    indexed = list(Product(list(zip(indices, sequence)), 31,
                          window_type="indexed"))
    _assert_matches_decimal(indexed, sequence, 31, indices=indices)


def test_long_stream_performance_and_memory_bound():
    rng = random.Random(4672)
    sequence = [
        math.ldexp(rng.uniform(-1, 1), rng.randint(-900, 900))
        for _ in range(20_000)
    ]
    roller = Product(sequence, 257)
    got = list(roller)
    assert len(got) == len(sequence) - 257 + 1
    # The buffer and the exact state must track the current window only.
    assert len(roller._buffer) == 257
    assert roller._mantissa.bit_length() < 200_000
    # Spot-check a deterministic spread against the Decimal oracle.
    for i in range(0, len(got), 517):
        window = sequence[i:i + 257]
        exact = _decimal_product(window)
        if Decimal("1e-308") <= abs(exact) <= Decimal(
            "1.7976931348623157e308"
        ):
            assert math.isfinite(got[i])
            assert float(abs(Decimal(got[i]) - exact) / abs(exact)) <= TOL


# ---------------------------------------------------------------------------
# Window growth / shrink / extend keep the same statistical meaning.
# ---------------------------------------------------------------------------

def test_variable_window_grow_full_shrink():
    sequence = [1, 2, 3, 4, 5]
    got = list(Product(sequence, 3, window_type="variable"))
    expected = [
        1,          # [1]
        2,          # [1, 2]
        6,          # [1, 2, 3]
        24,         # [2, 3, 4]
        60,         # [3, 4, 5]
        20,         # drain: [4, 5]
        5,          # drain: [5]
    ]
    assert got == expected


def test_extend_after_shrink_preserves_window_meaning():
    roller = Product([], 2, window_type="variable")
    roller.extend([1e300, 0.1, 0.2])
    values = list(roller)
    assert len(values) == 4
    assert abs(values[1] - 1e299) / 1e299 < 1e-12
    assert values[2] == pytest.approx(0.020000000000000004, rel=1e-12)
    assert values[3] == 0.2


def test_extend_fixed_slides_and_discards_old():
    roller = Product([0, 1, 2], 3)
    assert list(roller) == [0]
    roller.extend([3, 4])
    assert list(roller) == [6, 24]


def test_indexed_eviction_with_gaps_and_repeated_indices():
    pairs = [(1, 2.0), (3, 3.0), (3, 4.0), (10, 5.0)]
    assert list(Product(pairs, 2, window_type="indexed")) == [
        2.0, 3.0, 12.0, 5.0
    ]
    with pytest.raises(ValueError):
        list(Product([(2, 1.0), (1, 2.0)], 2, window_type="indexed"))


# ---------------------------------------------------------------------------
# Non-finite inputs use the native fallback and recovery afterwards.
# ---------------------------------------------------------------------------

def test_non_finite_inputs_fallback_and_recover():
    got = list(Product([float("inf"), 2.0, 3.0, 4.0, 5.0], 2))
    assert math.isinf(got[0])
    assert got[1:] == [6.0, 12.0, 20.0]

    got = list(Product([float("nan"), 2.0, 3.0], 2))
    assert math.isnan(got[0])
    assert got[1] == 6.0


# ---------------------------------------------------------------------------
# The legacy test contract still holds against Apply's reference product.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "array",
    [
        [3, -8, 1, 7, -2, 4, 7, 2, 1],
        [3, -8, 0, 7, -2, 4, 7, 0, 1],
        [3, 0, 1, 7, 2],
        [1],
        [],
    ],
)
@pytest.mark.parametrize("window_size", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("window_type", ["fixed", "variable"])
def test_matches_apply_reference_for_integer_arrays(
    array, window_size, window_type
):
    got = Product(array, window_size, window_type=window_type)
    expected = Apply(array, window_size, operation=_sequential_product,
                    window_type=window_type)
    assert list(got) == list(expected)


def test_buffer_does_not_grow_with_consumed_history():
    roller = Product(range(10 **  6), 64)
    for _ in range(100_000):
        next(roller)
    assert len(roller._buffer) == 64
    # No container retaining the consumed history exists on the object.
    assert not any(
        isinstance(value, list) and len(value) > 64
        for value in vars(roller).values()
    )
