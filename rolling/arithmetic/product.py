import math
from collections import deque
from itertools import islice

from rolling.base import RollingObject


# Classification tags used by _classify.
_ZERO = 0
_FINITE_SCALED = 1
_FALLBACK = 2


def _classify(value):
    """
    Classify one observation for the exact scaled-product state.

    Returns a tagged tuple:

    ``(_ZERO,)``
        The value is exactly zero (``0``, ``0.0``, ``-0.0`` and
        integer/zero-like scalars).

    ``(_FINITE_SCALED, numerator, exponent, negative, integer)``
        A finite, non-zero number that can be written *exactly* as

            abs(value) == numerator * 2 ** exponent

        where ``numerator`` is a positive integer.  For every Python
        float, ``abs(value).as_integer_ratio()`` returns a fraction
        whose denominator is a power of two, so this decomposition is
        exact even when the reading is at the limits of the floating
        point range.  ``integer`` is True for exact integer readings
        (including integer-valued duck types such as ``numpy.int64``).

    ``(_FALLBACK, negative)``
        A non-finite float (``inf``/``-inf``/``nan``) or a numeric type
        that has no exact power-of-two decomposition.  While such a
        value is in the window the result is evaluated with the plain
        left-to-right floating-point product over the buffer, which
        preserves the historical behaviour for those inputs.
    """
    if value == 0:
        return (_ZERO,)

    if isinstance(value, int):
        return (_FINITE_SCALED, abs(value), 0, value < 0, True)

    if isinstance(value, float):
        if math.isnan(value):
            return (_FALLBACK, False)
        if math.isinf(value):
            return (_FALLBACK, value < 0)
        numerator, denominator = abs(value).as_integer_ratio()
        # For a finite binary float denominator == 2**k and
        # denominator.bit_length() == k + 1.
        exponent = 1 - denominator.bit_length()
        return (_FINITE_SCALED, numerator, exponent, value < 0, False)

    # Binary floating-point-like scalars (for example
    # numpy.float32/float16/longdouble) expose an exact integer ratio
    # whose denominator is a power of two.  Handle these before the
    # integer-duck check: an integer-valued float32 reading is still a
    # floating-point observation and must be reported as a float.
    ratio = getattr(value, "as_integer_ratio", None)
    if callable(ratio):
        try:
            numerator, denominator = ratio()
        except (TypeError, ValueError, OverflowError):
            numerator = denominator = None
        if denominator and (denominator & (denominator - 1)) == 0:
            exponent = 1 - denominator.bit_length()
            return (
                _FINITE_SCALED,
                abs(numerator),
                exponent,
                value < 0,
                False,
            )

    # Integer-like duck types (for example numpy integer scalars) are
    # converted to an exact Python int.
    try:
        integer_value = int(value)
    except (TypeError, ValueError, OverflowError):
        integer_value = None
    if integer_value is not None and integer_value == value:
        return (
            _FINITE_SCALED,
            abs(integer_value),
            0,
            integer_value < 0,
            True,
        )

    # Any other number-like object (for example a Fraction with a
    # non-power-of-two denominator) is handled by native multiplication
    # while it remains in the window.
    return (_FALLBACK, False)


def _scaled_product_to_float(mantissa, exponent, negative):
    """
    Convert the exact product ``mantissa * 2**exponent`` to a float.

    Only the leading 53 bits of the exact integer mantissa are needed
    for a float result, so the relative error is at most a few ulps
    (typically <= 3e-16) no matter how large or small the exact
    product is.  A magnitude outside the finite float range becomes
    ``inf``/``-inf``; a magnitude below the subnormal range becomes
    ``0.0``/``-0.0``, matching IEEE-754 conversion.
    """
    bit_length = mantissa.bit_length()
    shift = bit_length - 53
    if shift > 0:
        significand = mantissa >> shift
        exponent += shift
    else:
        # mantissa has fewer than 53 bits and is exactly representable.
        significand = mantissa

    try:
        result = math.ldexp(float(significand), exponent)
    except OverflowError:
        result = math.inf

    return -result if negative else result


class Product(RollingObject):
    """
    Iterator object that computes the product of a
    rolling window over a Python iterable.

    Parameters
    ----------

    iterable : any iterable object
    window_size : integer, the size of the rolling
        window moving over the iterable

    Complexity
    ----------

    Update time:  O(1) floating-point operations for fixed-width
        numeric readings (the exact integer bookkeeping touches
        O(k) bits per update in the worst case)
    Memory usage: O(k)

    where k is the size of the rolling window

    Notes
    -----

    The running product is never stored as a single floating-point
    number.  Instead each finite reading is decomposed exactly into an
    integer mantissa and a power-of-two exponent, and the window's
    mantissas and exponents are combined incrementally (adding a
    reading multiplies the mantissa and adds its exponent; removing a
    reading divides the mantissa exactly and subtracts the exponent).
    The floating-point result is materialised only when
    ``current_value`` is read.

    This means a window that briefly contains readings whose product
    overflows (or underflows) cannot leave the accumulator stuck at
    ``inf``/``0``: as soon as the extreme readings leave the window the
    exact state describes the current observations again and every
    representable product is recovered as a finite value with
    machine-precision relative accuracy.  Exact zero counts and the
    parity of negative readings preserve the true zero and sign of
    the current window product, and all state is bounded by the
    current window size rather than the number of observations
    consumed.

    Examples
    --------

    >>> import rolling
    >>> seq = (8, 1, 1, 3, 6, 5)
    >>> r_prod = rolling.Product(seq, 3)
    >>> next(r_prod)
    8
    >>> next(r_prod)
    3
    >>> r_prod = rolling.Product(seq, 4)
    >>> list(r_prod)
    [24, 18, 90]

    Extreme magnitudes overflow only while they are in the window;
    normal products are recovered afterwards:

    >>> r_prod = rolling.Product([1e300, 1e300, 1.0, 2.0], 2)
    >>> values = list(r_prod)
    >>> values[0] == float("inf") and values[1] == 1e300 and values[2] == 2.0
    True

    """

    def _reset_state(self):
        self._buffer = deque()
        # Exact multiplicative state of the finite, power-of-two
        # decomposable readings currently in the window:
        #
        #     product == (-1)**negative_count * _mantissa * 2**_exponent
        #
        # _mantissa is the exact product of the reduced integer
        # numerators and _exponent the sum of the binary exponents.
        self._mantissa = 1
        self._exponent = 0
        self._zero_count = 0
        self._negative_count = 0
        # Number of current readings that are non-integer numbers
        # (i.e. floats); when zero the result is reported as an exact
        # Python integer to preserve the integer-only contract.
        self._non_integer_count = 0
        # Number of current readings evaluated through the native
        # floating-point fallback (non-finite or unsupported types).
        self._fallback_count = 0

    def _init_fixed(self):
        head = islice(self._iterator, self.window_size - 1)
        self._reset_state()
        self._buffer = deque(head)

        for value in self._buffer:
            self._add_reading(value)

        # Sentinel value occupying the first eviction slot.  The first
        # _update_window() call pops this factor of one and appends the
        # window's final observation, so the first reported window is
        # exactly the first ``window_size`` observations.
        self._buffer.appendleft(1)

    def _init_variable(self):
        self._reset_state()

    _init_indexed = _init_variable

    def _add_reading(self, value):
        kind = _classify(value)
        tag = kind[0]

        if tag == _ZERO:
            self._zero_count += 1

        elif tag == _FINITE_SCALED:
            _, numerator, exponent, negative, integer = kind
            self._mantissa *= numerator
            self._exponent += exponent
            if negative:
                self._negative_count += 1
            if not integer:
                self._non_integer_count += 1

        else:
            self._fallback_count += 1

    def _remove_reading(self, value):
        kind = _classify(value)
        tag = kind[0]

        if tag == _ZERO:
            self._zero_count -= 1

        elif tag == _FINITE_SCALED:
            _, numerator, exponent, negative, integer = kind
            # The removed numerator was multiplied into _mantissa on
            # entry, so the division is exact.
            self._mantissa //= numerator
            self._exponent -= exponent
            if negative:
                self._negative_count -= 1
            if not integer:
                self._non_integer_count -= 1

        else:
            self._fallback_count -= 1

    def _update_window(self, new):
        old = self._buffer.popleft()
        self._remove_reading(old)
        self._buffer.append(new)
        self._add_reading(new)

    def _add_new(self, new):
        self._buffer.append(new)
        self._add_reading(new)

    def _remove_old(self):
        old = self._buffer.popleft()
        self._remove_reading(old)

    def _fallback_value(self):
        # Plain left-to-right product, identical to the reference
        # Apply(..., operation=_product) semantics.
        product = 1
        for value in self._buffer:
            product *= value
        return product

    @property
    def current_value(self):
        # An exact zero in the window makes the product zero; this also
        # takes precedence over non-finite readings, as in the original
        # implementation.
        if self._zero_count:
            return 0

        if self._fallback_count:
            return self._fallback_value()

        negative = bool(self._negative_count & 1)

        if self._non_integer_count == 0:
            # Every current reading is an exact integer: return the
            # exact integer product (legacy contract).
            return -self._mantissa if negative else self._mantissa

        return _scaled_product_to_float(
            self._mantissa, self._exponent, negative
        )

    @property
    def _obs(self):
        return len(self._buffer)
