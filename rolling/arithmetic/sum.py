import math
from collections import deque
from itertools import islice

from rolling.base import RollingObject


class Sum(RollingObject):
    """
    Iterator object that computes the sum of a
    rolling window over a Python iterable.

    Parameters
    ----------

    iterable : any iterable object
    window_size : integer, the size of the rolling
        window moving over the iterable

    Complexity
    ----------

    Update time:  O(1)
    Memory usage: O(k)

    where k is the size of the rolling window

    Notes
    -----

    The running sum is maintained exactly as a list of
    non-overlapping floating-point components (Shewchuk's
    algorithm, the same technique used by math.fsum).
    Values leaving the window are subtracted by adding
    their exact negation, so the value reported for each
    window agrees with math.fsum of the current window
    contents: low-magnitude terms are not lost when large
    terms cancel, exact zero sums stay exactly zero, and
    observations that have left the window cannot affect
    the current sum.

    Examples
    --------

    >>> import rolling
    >>> seq = (8, 1, 1, 3, 6, 5)
    >>> r_sum = rolling.Sum(seq, 3)
    >>> next(r_sum)
    10
    >>> next(r_sum)
    5
    >>> r_sum = rolling.Sum(seq, 4)
    >>> list(r_sum)
    [13, 11, 15]

    """

    def _init_fixed(self):
        head = islice(self._iterator, self.window_size - 1)
        self._buffer = deque(head, maxlen=self.window_size)
        self._buffer.appendleft(0)
        self._reset_partials()
        for value in self._buffer:
            self._add_partial(value)

    def _init_variable(self):
        self._buffer = deque()
        self._reset_partials()

    _init_indexed = _init_variable

    def _reset_partials(self):
        # Exact components of the running sum, in increasing
        # order of magnitude; their (exact) total is the sum
        # of the values currently in the window.
        self._partials = []
        # True while every value seen so far is an int (the
        # running sum is then a single exact integer)
        self._all_int = True
        # True when the partials no longer represent the window
        # (a non-finite value or overflow was encountered) and
        # they must be rebuilt from the buffer
        self._stale = False

    def _add_partial(self, x):
        """
        Add x to the exact running sum (x may be negative,
        which exactly removes a value from the sum).
        """
        if self._stale:
            return

        if isinstance(x, int):
            pass
        elif isinstance(x, float):
            if not math.isfinite(x):
                self._stale = True
                return
            self._all_int = False
        else:
            self._all_int = False

        partials = self._partials
        i = 0
        for y in partials:
            if abs(x) < abs(y):
                x, y = y, x
            hi = x + y
            lo = y - (hi - x)
            if lo:
                partials[i] = lo
                i += 1
            x = hi
        del partials[i:]
        if x:
            if isinstance(x, float) and not math.isfinite(x):
                # intermediate overflow to inf/-inf: give up on
                # exact tracking and fall back to naive summation
                self._stale = True
                return
            partials.append(x)

    def _recompute_partials(self):
        self._partials = []
        self._all_int = True
        self._stale = False
        for value in self._buffer:
            self._add_partial(value)
            if self._stale:
                break

    def _update_window(self, new):
        old = self._buffer.popleft()
        self._buffer.append(new)
        self._add_partial(-old)
        self._add_partial(new)

    def _add_new(self, new):
        self._buffer.append(new)
        self._add_partial(new)

    def _remove_old(self):
        self._add_partial(-self._buffer.popleft())

    @property
    def current_value(self):
        if self._stale:
            self._recompute_partials()
            if self._stale:
                # non-finite values in the window (or overflow):
                # fall back to plain left-to-right summation
                return sum(self._buffer)
        if self._all_int:
            return self._partials[0] if self._partials else 0
        return math.fsum(self._partials)

    @property
    def _obs(self):
        return len(self._buffer)
