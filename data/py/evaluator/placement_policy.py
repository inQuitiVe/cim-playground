#!/usr/bin/env python3
"""Opt-in pool policy.

A pair selects the residue-aware pool with "placement_policy": "residue" in its
architecture-facts.json. Without the field the divisor rule applies.
"""

from contextlib import contextmanager
from functools import partial

KEY = "placement_policy"
POLICIES = ("divisor", "residue")


def checked(policy):
    if policy not in POLICIES:
        raise ValueError(f"unknown placement policy {policy!r}; expected one of {POLICIES}")
    return policy


def policy_of(facts):
    return checked(facts.get(KEY, "divisor"))


@contextmanager
def applied(policy, module):
    """Make module.provision_weight_resident_macros follow the policy inside the block."""
    if checked(policy) == "divisor":
        yield
        return
    original = module.provision_weight_resident_macros
    module.provision_weight_resident_macros = partial(original, allow_residue=True)
    try:
        yield
    finally:
        module.provision_weight_resident_macros = original


def predict(config, facts, artifact, base_ert, reduction_ert):
    from evaluator import energy, plab_array_io as array_io

    with applied(policy_of(facts), array_io):
        return energy.predict(config, facts, artifact, base_ert, reduction_ert)
