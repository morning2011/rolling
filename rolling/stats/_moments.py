"""
Numerically stable central-moment calculation for the rolling
skewness and kurtosis statistics.

The batch formulas used by :class:`rolling.stats.Skew` and
:class:`rolling.stats.Kurtosis` recover central moments from raw power
sums ``sum(x)``, ``sum(x**2)``, ``sum(x**3)`` and ``sum(x**4)``.  When
the readings share a large origin (for example sensor values around
``1e12`` with unit-scale fluctuations), those raw powers are orders of
magnitude larger than the moments being recovered and the subtraction
cancels the shape information entirely, producing huge values or NaN
even though the distribution within the window is unchanged.

``central_moments`` instead shifts every value by the first observation
of the window -- a value with the same origin, so each deviation is the
difference of two nearby readings (an operation that is exact by
Sterbenz's lemma for floating-point inputs that are within a factor of
two).  The power sums are then accumulated on these small deviations
and the same moment identities are applied.  The result is invariant
to adding a constant to every reading and scales correctly with a
non-zero change of units.

The calculation is a single pass over the current window, so its cost
is O(k) for a window of capacity k and it never touches observations
that have left the window; memory use remains O(k) for the buffer held
by the rolling object.
"""


def central_moments(window):
    """
    Return ``(n, B, C, D)`` for the observations in ``window``.

    ``B``, ``C`` and ``D`` are the population central moments of order
    two, three and four (i.e. the averages ``E[(x - mean)^p]``),
    computed through an origin anchored at the first window value.
    """
    iterator = iter(window)
    anchor = next(iterator)

    n = 1
    q1 = 0.0
    q2 = 0.0
    q3 = 0.0
    q4 = 0.0

    for value in iterator:
        # ``value - anchor`` is an exact Python difference for integer
        # readings (and a Sterbenz-exact subtraction for nearby floats).
        # Converting the in-window deviation to float once keeps the
        # power accumulations in floating point and avoids allocating
        # large transient integer products on every element.
        d = float(value - anchor)
        d2 = d * d
        q1 += d
        q2 += d2
        q3 += d2 * d
        q4 += d2 * d2
        n += 1

    mean_deviation = q1 / n
    a2 = mean_deviation * mean_deviation

    b = q2 / n - a2
    c = q3 / n - a2 * mean_deviation - 3.0 * mean_deviation * b
    d = q4 / n - a2 * a2 - 6.0 * b * a2 - 4.0 * c * mean_deviation

    return n, b, c, d
