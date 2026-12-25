"""Which numbers a user-defined macro may have."""

import math

WHOLE = ("rows", "cols", "depth", "weight_slices", "input_slices", "in_bits", "out_bits")
LARGEST = 1_048_576


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_whole(value, largest=LARGEST):
    return is_number(value) and value == int(value) and 1 <= value <= largest


def check_macro(numbers):
    """What is wrong with the numbers, or None."""
    for name in WHOLE:
        if not is_whole(numbers.get(name)):
            return f"{name} must be a whole number from 1 to {LARGEST:,}"
    cycle = numbers.get("cycle_s")
    if not is_number(cycle) or cycle <= 0:
        return "cycle_s must be a number above 0"
    if numbers["cols"] < numbers["weight_slices"]:
        return "cols must be at least weight_slices"
    return None
