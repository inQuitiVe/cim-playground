"""A published macro at a stored size: one point of scripts/sweep.py."""

import json
import math
import re
from dataclasses import replace

from evaluator import base, per_lane as pl
from evaluator.copies import FANOUT, layouts

from pg_engine import result
from pg_engine.setup import tile_macros


def macro_area(table):
    """Area in mm2 of all macros of one weight copy, as scripts/sweep.py adds it up."""
    count = lambda name: int(re.search(r"\[1\.\.(\d+)\]$", name)[1])
    return sum(float(row["area"]) * count(row["name"]) for row in table["ART"]["tables"]) / 1e6


def set_external_rules(config, pin_slices, read_back):
    """Set the two switches the evaluator reads from the external memory's temporal constraint."""
    rule, = [target for target in config["architecture_constraints"]["targets"]
             if (target["target"], target["type"]) == (pl.EXTERNAL, "temporal")]
    factors = [item for item in rule["factors"].replace(" ", "").split(",") if item and item != "X=1"]
    rule["factors"] = ",".join(factors + ["X=1"] * pin_slices)
    spaces = [space for space in rule.get("rmw_first_update", []) if space != "Outputs"]
    rule["rmw_first_update"] = spaces + ["Outputs"] * read_back


def with_add_price(reduction_ert, add_pj):
    if add_pj is None:
        return reduction_ert
    priced = json.loads(json.dumps(reduction_ert))
    for action in base.tables_by_name(priced)["output_reduction"]["actions"]:
        if action["name"] == "add":
            action["energy"] = add_pj
    return priced


def evaluate(macro, workload, size, system, add_pj, store):
    stored, curve = store.size(f"{macro}__{workload}__{size}"), store.curve(workload)
    # The evaluator changes its inputs, so every evaluation reads its own.
    config, facts = json.loads(stored["input"]), json.loads(stored["facts"])
    if not layouts(config["problem"]["instance"], system.copies):
        return result.no_split(system.copies)
    # The evaluator copies the macros below the fan-out over macros. A size that holds the layer in one macro has no
    # such fan-out in its stored CiMLoop input, and the evaluator stops there.
    local = config["architecture"]["subtree"][0]["local"]
    if system.copies > 1 and not any(node["name"].startswith(f"{FANOUT}[") for node in local):
        return result.infeasible("not_supported", result.ONE_MACRO_NO_COPIES)
    try:
        facts["placement_policy"] = system.policy
        set_external_rules(config, system.pin_slices, system.read_back)
        with tile_macros(system.macros_per_tile):
            pl.reconfigure(config, facts, system.tile_bytes, system.external_rate, system.copies)
            nodes = pl.nodes(config)
            nodes[pl.LINK]["attributes"]["shared_bandwidth"] *= system.lane
            problem = result.below_curve(curve, nodes[pl.BUFFER]["attributes"]["depth"] // 8)
            if problem:
                return problem
            report, _ = pl.predict(config, facts, curve, stored["ert"], with_add_price(stored["reduction_ert"], add_pj))
    except Exception as error:  # the page shows whatever the evaluator does not accept
        # A stored size is priced by CiMLoop under the divisor rule. Where the residue rule asks for another macro
        # count, the evaluator finds no stored entry for it and stops; the same request under the divisor rule works.
        if system.policy == "residue" and evaluate(macro, workload, size, replace(system, policy="divisor"), add_pj, store)["feasible"]:
            return result.infeasible("not_supported", result.RESIDUE_DOES_NOT_FIT)
        return result.not_supported(error)
    system_parts = result.SYSTEM_ENERGY.values()
    macro_pj = math.fsum(energy for name, energy in report["energy_by_resource_pj"].items() if name not in system_parts)
    tiles = math.ceil(report["placement"]["provisioned_macros"] * system.copies / system.macros_per_tile)
    one = store.buffer_area(stored["technology_nm"], system.tile_kib)
    return result.shape(report, config, rows=stored["numbers"]["rows"], macros_per_tile=system.macros_per_tile,
                        macro_pj=macro_pj, macro_mm2=macro_area(stored["art"]) * system.copies,
                        buffer_mm2=None if one is None else tiles * one)
