#!/usr/bin/env python3
"""Shared latency and dynamic-energy evaluator with architecture-gated output readback.

Adds the external-memory read of each output before its first update to base.py,
and the fill of that output into the tile buffer.
"""

from contextlib import contextmanager
from copy import deepcopy

from evaluator import base


@contextmanager
def candidate_array(facts):
    """Register the Colonnade candidate geometry for the shared placement evaluator."""
    macro = facts["request"]["jinja"]["macro"]
    if macro != "colonnade_jssc_2021":
        yield
        return

    from evaluator.plab_array_io import ARRAY_SPECS, ArraySpec

    geometry = ArraySpec(**facts["placement_array"])
    if geometry.macro != macro:
        raise ValueError("Colonnade placement geometry does not match the selected macro")
    previous = ARRAY_SPECS.get(macro)
    ARRAY_SPECS[macro] = geometry
    try:
        yield
    finally:
        if previous is None:
            del ARRAY_SPECS[macro]
        else:
            ARRAY_SPECS[macro] = previous


def with_external_output_read(prediction, architecture):
    """Apply composition v5 to a pre-v5 prediction without repricing its reference."""
    if "external_output_read" in prediction:
        raise ValueError("composition v5 already applied")
    targets = architecture.get("architecture_constraints", {}).get("targets", [])
    rules = [target for target in targets
             if target.get("target") == base.EXTERNAL and target.get("type") == "temporal"]
    if len(rules) > 1:
        raise ValueError("multiple external-memory temporal constraints")
    applies = bool(rules and "Outputs" in rules[0].get("rmw_first_update", []))
    if applies:
        keeps = [target for target in targets
                 if target.get("target") == base.BUFFER and target.get("type") == "bypass"]
        if len(keeps) != 1 or "Outputs" not in keeps[0].get("keep", []) \
                or "Outputs" in keeps[0].get("bypass", []):
            raise ValueError("the external output read needs a tile buffer that keeps Outputs")

    report = deepcopy(prediction)
    component, = [component for component in report["components"]
                  if (component["component"], component["dataspace"]) == (base.EXTERNAL, "Outputs")]
    if component["reads"] != 0:
        raise ValueError("the pre-v5 prediction already prices external output reads")
    bits = component["updates"] if applies else 0
    energy = bits * component["price_pj"]["read"]
    without = report["energy_pj"]
    component["reads"] = bits
    component["dynamic_pj"] += energy
    report["energy_by_resource_pj"][base.EXTERNAL] += energy
    report["energy_pj"] += energy
    # The output read from external memory is filled into the tile buffer, the first
    # Outputs keeper below it, once per final output (D5, 2026-12-20).
    buffer, = [component for component in report["components"]
               if (component["component"], component["dataspace"]) == (base.BUFFER, "Outputs")]
    if buffer["fills"] != 0:
        raise ValueError("the pre-v5 prediction already prices buffer output fills")
    fill_energy = bits * buffer["price_pj"]["write"]
    buffer["fills"] = bits
    buffer["dynamic_pj"] += fill_energy
    report["energy_by_resource_pj"][base.BUFFER] += fill_energy
    report["energy_pj"] += fill_energy
    report["external_output_read"] = dict(
        applies=applies, bits=bits, energy_pj=energy, energy_pj_without_read=without,
        buffer_fill_bits=bits, buffer_fill_energy_pj=fill_energy)
    return report


def predict(config, facts, artifact, base_ert, reduction_ert):
    with candidate_array(facts):
        prediction, ert = base.predict(config, facts, artifact, base_ert, reduction_ert)
    return with_external_output_read(prediction, config), ert
