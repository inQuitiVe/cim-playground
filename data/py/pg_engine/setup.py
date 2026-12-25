"""What is changed in the evaluator from outside."""

from contextlib import contextmanager
from functools import cache

from evaluator import per_lane, plab_array_io

_done = False


def install():
    """Cache the divisor lists. Without it one evaluation can take seconds; the results are the same."""
    global _done
    if not _done:
        plab_array_io._divisors = cache(plab_array_io._divisors)
        _done = True


@contextmanager
def tile_macros(count):
    """Let `count` macros share one tile buffer inside the block."""
    before = per_lane.TILE_MACROS
    per_lane.TILE_MACROS = count
    try:
        yield
    finally:
        per_lane.TILE_MACROS = before
