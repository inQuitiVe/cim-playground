"""The visitor's prices for the external memory, the tile buffer and the lane."""

from contextlib import contextmanager

from evaluator import base

RANDOM = ("random_read", "random_fill", "random_update")  # the second set of names price_system writes


@contextmanager
def installed(prices):
    """Price the system with `prices` inside the block. With None the evaluator's own function runs."""
    if prices is None:
        yield
        return
    original = base.price_system

    def price_system(ert, buffer_bytes):
        values = original(ert, buffer_bytes)
        values[base.EXTERNAL] = (prices.dram_pj,) * 3
        values[base.LINK] = (0.0, prices.wire_pj, 0.0)
        values[base.BUFFER] = tuple(value * prices.sram_scale for value in values[base.BUFFER])
        tables = base.tables_by_name(ert)
        for name, three in values.items():
            energy = {**dict(zip(base.ACCESS_NAMES, three)), **dict(zip(RANDOM, three))}
            for action in tables[name]["actions"]:
                action["energy"] = energy.get(action["name"], action["energy"])
        return values

    base.price_system = price_system
    try:
        yield
    finally:
        base.price_system = original
