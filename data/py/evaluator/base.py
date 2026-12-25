#!/usr/bin/env python3
"""Shared evaluator: latency and energy terms from the CCAB, the placement and the prices."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import hashlib
import math

from evaluator.macro_energy import evaluate, unique_input_elements


EXTERNAL = "external_memory"
BUFFER = "pooled_io_buffer"
LINK = "pooled_to_macro_limiter"
WORKLOAD = "dpt225_conv2d"
ACTIONS = ("reads", "fills", "updates")
ACCESS_NAMES = ("read", "write", "update")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resource_name(table):
    return table["name"].split("[")[0].rsplit(".", 1)[-1]


def tables_by_name(ert):
    return {resource_name(table): table for table in ert["ERT"]["tables"]}


def component_prices(table):
    return {entry["name"]: float(entry["energy"]) for entry in table["actions"]}


def price_system(ert, buffer_bytes):
    # The F64 shim exposes 1-bit actions. Reuse the scoped PAT models for
    # storage and the journal wire price for the tile-to-array lane edge.
    dram = 200.0 / 16.0
    sram = (1.0 + (6.0 - 1.0) / (100.0 - 0.5) * (buffer_bytes / 1024.0 - 0.5)) / 16.0
    wire = 0.134
    prices = {EXTERNAL: (dram, dram, dram), BUFFER: (sram, sram, sram), LINK: (0.0, wire, 0.0)}
    tables = tables_by_name(ert)
    for name, coefficients in prices.items():
        actions = tables[name]["actions"]
        for action, value in zip(ACCESS_NAMES, coefficients, strict=True):
            entry, = [entry for entry in actions if entry["name"] == action]
            if float(entry["energy"]) != 0:
                raise ValueError(f"unexpected active baseline price for {name}/{action}")
            entry["energy"] = value
        # The native binary's alias order differs from some historical builds.
        # Explicit names give the same action contract in either implementation.
        actions.extend(dict(name=f"random_{action}", arguments={}, energy=value)
                       for action, value in zip(("read", "fill", "update"), coefficients, strict=True))
    return prices


def slice_partial_sum_bits(slices, output_bits):
    """Tile-buffer reads (and as many updates) that combine the slice partial sums of every output."""
    if slices < 1:
        raise ValueError("at least one slice required")
    return (slices - 1) * output_bits


def input_slice_scale(config, macro, artifact):
    """Factor s_In / eta_In by which the tile buffer holds more logical inputs when it keeps one input slice each.

    The CCAB counts each input at its logical width. A mapping that iterates the input slices (the X loop) above the
    tile buffer keeps only one slice, ENCODED_INPUT_BITS / N_INPUT_SLICES bits, of each input there at a time
    (2026-12-20, macro D on DPT-Large layer 225 at 1 KiB per tile).
    """
    targets = config.get("architecture_constraints", {}).get("targets", [])
    pinned = any(target.get("target") == EXTERNAL and target.get("type") == "temporal"
                 and "X=1" in str(target.get("factors", "")).replace(" ", "").split(",") for target in targets)
    if pinned:
        return 1.0
    slice_bits = macro["ENCODED_INPUT_BITS"] / macro["N_INPUT_SLICES"]
    return max(1.0, artifact["precision_bits"]["Inputs"] / slice_bits)


def query(frontier, capacity, input_coefficient=1.0, output_coefficient=1.0):
    selected = min((point for point in frontier if point[0] <= 2 * capacity),
                   key=lambda point: (input_coefficient * point[1] + output_coefficient * point[2], point))
    return tuple(coordinate / 2 for coordinate in selected)


def predict(config, facts, artifact, base_ert, reduction_ert):
    from copy import deepcopy
    from evaluator.lbba import LevelInput, evaluate_levels
    from evaluator.placement import MacroFacts, gamma_upper_bound, placement_from_provisioning
    from evaluator.plab_array_io import ARRAY_SPECS, provision_weight_resident_macros

    facts = {**facts, "energy": dict(facts["energy"])}
    ert = deepcopy(base_ert)
    workload = artifact["workload"]
    workload_class = artifact.get("workload_class", "conv2d" if workload == WORKLOAD else None)
    if workload_class is None:
        raise ValueError("frontier metadata is missing the workload class")
    macro = facts["request"]["jinja"]["macro"]
    instance = dict(config["problem"]["instance"])
    if instance.pop("densities", {}):
        raise ValueError("the pilot assumes dense tensor actions")
    original = ARRAY_SPECS[macro]
    geometry = replace(original, **facts.get("placement_array", {}))
    ARRAY_SPECS[macro] = geometry
    try:
        placement = provision_weight_resident_macros(instance, macro)
    finally:
        ARRAY_SPECS[macro] = original
    copies = facts.get("copies", 1)
    macros = placement.provisioned_macros * copies
    weight_bytes = artifact["resident_weight_bytes"]
    expected_weight_elements = placement.reduction_extent * placement.output_extent * placement.groups
    if weight_bytes != expected_weight_elements:
        raise ValueError("the 8-bit resident weight count differs from the frontier")
    clock = facts["compute"]["cycle_seconds"]

    def level(name, suffix):
        nodes = config["architecture"]["subtree"][0]["local"]
        node, = [node for node in nodes if node["name"] == f"{name}[1..{suffix}]"]
        attrs = node["attributes"]
        if attrs["datawidth"] != 1 or attrs["width"] != 1:
            raise ValueError(f"unsupported action width at {name}")
        return attrs

    external = level(EXTERNAL, 1)
    buffer = level(BUFFER, 1)
    link = level(LINK, macros)
    buffer_bytes = buffer["depth"] // 8
    if not link["shared_bandwidth_exclude_fills"]:
        raise ValueError("the F64 lane timing contract requires exclude-fills")
    external_bandwidth = external["shared_bandwidth"] / clock / 8
    lane_bandwidth = link["shared_bandwidth"] * macros / clock / 8

    tables = tables_by_name(ert)
    facts["energy"]["prices_pj"] = {name: component_prices(table) for name, table in tables.items()}
    prices = price_system(ert, buffer_bytes / facts.get("buffer_banks", 1))

    frontier = artifact["frontier"]
    # Input slices iterated above the tile buffer let it hold one slice of each input at a time, so in whole
    # logical inputs it holds s_In / eta_In times more (A 2, B 8, C 1, D 8), unless the external memory pins X=1.
    total_capacity = weight_bytes + input_slice_scale(config, facts["macro"], artifact) * buffer_bytes
    # Wan's logical I/O streams are wider or equal to their compact encoding.
    # The abstract output counter is mixed, so price only mandatory writes in
    # the energy query until readback semantics are available in the artifact.
    enc = facts["macro"]
    input_bits = enc["ENCODED_INPUT_BITS"]
    output_bits = enc["ENCODED_OUTPUT_BITS"]
    output_scale = output_bits / artifact["precision_bits"]["Outputs"]
    latency_point = query(frontier, total_capacity, input_bits / 8, output_scale)
    energy_point = query(frontier, total_capacity, prices[EXTERNAL][0] * input_bits, 0)
    first = query(frontier, min(point[0] for point in frontier) / 2)
    output_elements = math.prod(instance.get(dim, 1) for dim in "NGMPQ")
    operations = output_elements * placement.reduction_extent
    # Whole weights per array operation, n_col = floor(n_slice / s_W) as in the paper (macro D: 128 // 15 = 8).
    columns = enc["ARRAY_PARALLEL_OUTPUTS"] // enc["N_WEIGHT_SLICES"]
    sharing = min(placement.output_extent, columns)
    macro_inputs = max(first[1], operations / sharing)
    macro_prediction = evaluate({
        "macro": macro, "case": workload, "configured_macros": placement.provisioned_macros, "facts": facts,
        "placement": placement.to_dict(), "instance": instance, "workload_class": workload_class,
        "plab_input_bytes": macro_inputs, "im2col_input_bytes": macro_inputs,
        "ccab_output_bytes": first[2], "resident_weight_bytes": weight_bytes,
    })

    dram_input = energy_point[1] * input_bits
    final_output = output_elements * output_bits
    adder = component_prices(tables_by_name(reduction_ert)["output_reduction"])["add"]
    if adder <= 0 or not math.isfinite(adder):
        raise ValueError("positive reduction price required")
    # Each output combines every macro partial sum that crosses the array link:
    # ceil(R / active_rows) row partitions, each with one partial sum per weight
    # slice and, without an in-macro accumulator, per input slice (2026-12-19).
    # Price the number of combines across the system rather than assuming
    # their placement in the global SRAM or any individual fanout lane.
    partitions = math.ceil(placement.reduction_extent / enc["ARRAY_PARALLEL_INPUTS"])
    slices = enc["N_WEIGHT_SLICES"] * (
        1 if macro_prediction["boundary"]["input_slice_accumulator"] else enc["N_INPUT_SLICES"])
    reduction_bits = (partitions * slices - 1) * final_output
    reduction_pj = reduction_bits * adder / output_bits
    # No level below the tile buffer combines the slice partial sums, so each
    # one beyond the first is read from and updated in the tile buffer
    # (2026-12-20). Row partitions are not charged here: CiMLoop may combine
    # them outside the buffer.
    slice_bits = slice_partial_sum_bits(slices, final_output)
    compulsory_input = unique_input_elements(instance, workload_class) * input_bits
    lane_input = macro_prediction["predicted_limiter_input_bits"]
    lane_output = macro_prediction["predicted_limiter_output_bits"]
    components = macro_prediction["components"]
    for resource, dataspace, counts in (
        (EXTERNAL, "Inputs", (dram_input, 0, 0)),
        (EXTERNAL, "Outputs", (0, 0, final_output)),
        (BUFFER, "Inputs", (compulsory_input, dram_input, 0)),
        (BUFFER, "Outputs", (final_output + slice_bits, 0, final_output + slice_bits)),
        (LINK, "Inputs", (0, lane_input, 0)),
        (LINK, "Outputs", (0, lane_output, 0)),
    ):
        coefficients = prices[resource]
        components.append(dict(component=resource, dataspace=dataspace,
                               **dict(zip(ACTIONS, counts, strict=True)), block=1,
                               price_pj=dict(zip(ACCESS_NAMES, coefficients, strict=True)),
                               dynamic_pj=math.fsum(n * p for n, p in zip(counts, coefficients, strict=True))))

    # n_row * n_col / s_In; archived facts of macro D still hold the unfloored 128 * 128 / (15 * 8).
    per_cycle = enc["ARRAY_PARALLEL_INPUTS"] * columns / enc["N_INPUT_SLICES"]
    macro_facts = MacroFacts(macro, geometry.effective_rows, geometry.effective_cols, geometry.resident_depth, per_cycle)
    pool = replace(placement_from_provisioning(placement, copies), provisioned_macros=macros, active_macros=macros)
    gamma = gamma_upper_bound(macro_facts, pool, weight_bytes)
    latency = evaluate_levels((
        LevelInput(EXTERNAL, "M", latency_point[1] * input_bits / 8 + latency_point[2] * output_scale,
                   external_bandwidth, 1),
        LevelInput(LINK, "F", (lane_input + lane_output) / 8, lane_bandwidth, 1),
        LevelInput("virtual_bitwise_mac", "C", None, None, macros, operation_count=operations,
                   operations_per_cycle_per_instance=per_cycle, cycle_seconds=clock,
                   compute_operations_per_cycle_total=gamma),
    ))
    energy_totals = defaultdict(float)
    for component in components:
        energy_totals[component["component"]] += component["dynamic_pj"]
    report = dict(
        case=workload, macro=macro, clock_seconds=clock, placement=placement.to_dict(),
        capacity_bytes=total_capacity, input_slice_scale=input_slice_scale(config, facts["macro"], artifact),
        ccab_queries=dict(first=first, external_latency=latency_point, external_energy=energy_point),
        latency_s=latency.latency_bound_s,
        service_s={level.name: level.latency_s for level in latency.levels},
        energy_pj=math.fsum(energy_totals.values()) + reduction_pj,
        energy_by_resource_pj={**energy_totals, "system_reduction": reduction_pj},
        reduction=dict(output_bits=output_bits, price_pj_per_add=adder,
                       bit_actions=reduction_bits, energy_pj=reduction_pj),
        slice_partial_sums=dict(slices=slices, buffer_reads=slice_bits, buffer_updates=slice_bits,
                                energy_pj=slice_bits * (prices[BUFFER][0] + prices[BUFFER][2])),
        components=components,
    )
    if copies > 1:
        report["copies"] = copies
    return report, ert
