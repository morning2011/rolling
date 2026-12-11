from collections import deque
from itertools import islice
from math import sqrt

from rolling.base import RollingObject
from rolling.stats._moments import central_moments


class Skew(RollingObject):
    """
    Iterator object that computes the skewness
    of a rolling window over a Python iterable.

    Parameters
    ----------

    iterable : any iterable object
    window_size : integer, the size of the rolling
        window moving over the iterable (must be
        greater than 2)

    Complexity
    ----------

    Buffer bookkeeping per update:  O(1)
    Computing the window value:      O(k)
    Memory usage:                    O(k)

    where k is the size of the rolling window.  The moment
    calculation only scans the observations currently retained, so
    neither the per-update work nor the storage grows with the number
    of values already consumed.

    Notes
    -----

    The skewness is the adjusted Fisher-Pearson statistic used by
    pandas (and the batch ``_skew`` reference in the test suite):

        sqrt(N * (N - 1)) * m3 / ((N - 2) * m2 ** (3/2))

    where m2 and m3 are the population central moments of the window.

    The central moments are evaluated from deviations relative to the
    first observation of the window (see
    :func:`rolling.stats._moments.central_moments`).  The statistic is
    therefore invariant to adding a constant to every reading -- a
    change of the sensor origin that used to drive the raw power sums
    to catastrophic cancellation -- and a non-zero change of units
    preserves the shape meaning (a positive scale leaves the skewness
    unchanged, a negative scale reflects the distribution and flips
    its sign).

    This implementation of rolling skewness is based
    on the pandas code here:

    https://github.com/pandas-dev/pandas/blob/master/pandas/_libs/window.pyx

    """

    def _init_fixed(self):
        if self.window_size <= 2:
            raise ValueError("window_size must be greater than 2")

        self._buffer = deque(maxlen=self.window_size)

        # Consume all but the last window value; the first call to
        # _update_window appends that final value and completes the
        # first window.  Unlike the raw-moment implementation no
        # placeholder value is inserted: the buffer always contains
        # only real observations.
        for new in islice(self._iterator, self.window_size - 1):
            self._add_new(new)

    def _init_variable(self):
        if self.window_size <= 2:
            raise ValueError("window_size must be greater than 2")

        self._buffer = deque(maxlen=self.window_size)

    def _init_indexed(self):
        self._buffer = deque()

    def _add_new(self, new):
        self._buffer.append(new)

    def _remove_old(self):
        self._buffer.popleft()

    def _update_window(self, new):
        # While the buffer is shorter than window_size (only the first
        # fixed window is being completed) the append grows it; once it
        # is full the maxlen deque automatically evicts the oldest
        # observation.
        self._buffer.append(new)

    @property
    def current_value(self):
        N = self._obs

        if N < 3:
            return float("nan")

        _, B, C, _ = central_moments(self._buffer)

        if B <= 1e-14:
            return float("nan")

        R = sqrt(B)

        return (sqrt(N * (N - 1)) * C) / ((N - 2) * R * R * R)

    @property
    def _obs(self):
        return len(self._buffer)
