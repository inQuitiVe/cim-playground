#!/usr/bin/env python3
"""Evaluate the dense, resident-weight 8/8/4 macro energy bound.

The input bundle contains workload extents, a logical CCAB first point,
resident placement and architecture/ERT facts. No reference counters or maps
are inputs. Comparison with native results is a separate step.
"""

from __future__ import annotations

import math

from evaluator.derive import derive

FILLS = {("Inputs", "I"): "U", ("Inputs", "Icol"): "IholdCol", ("Weights", "Icol"): "W"}


def unique_input_elements(instance: dict[str, int], workload_class: str) -> int:
    """Count distinct projected input coordinates without window expansion."""
    if any(not isinstance(n, int) or n < 1 for n in instance.values()):
        raise ValueError("workload extents, strides and dilations must be positive integers")
    if workload_class not in {"conv2d", "depthwise_conv2d", "gemm_projection", "attention_bmm", "gemm", "fc"}:
        raise ValueError(f"unsupported workload class: {workload_class}")
    n, c, g = (instance.get(d, 1) for d in ("N", "C", "G"))
    if workload_class not in {"conv2d", "depthwise_conv2d"}:
        return n * instance.get("P", 1) * c * g

    def axis(output: str, kernel: str, stride: str, dilation: str) -> int:
        # The supported CiMLoop projection has no implicit padding.
        step = instance.get(stride, instance.get(stride[0] + stride[1:].capitalize(), 1))
        spacing = instance.get(dilation, instance.get(dilation[0] + dilation[1:].capitalize(), 1))
        return len({
            p * step + k * spacing
            for p in range(instance[output])
            for k in range(instance[kernel])
        })

    return n * c * g * axis("P", "R", "Wstride", "Wdilation") * axis("Q", "S", "Hstride", "Hdilation")


def evaluate(bundle: dict) -> dict:
    macro, case = bundle["macro"], bundle["case"]
    facts, prov = bundle["facts"], bundle["placement"]
    v = facts["macro"]
    precision = tuple(int(v[k]) for k in ("INPUT_BITS", "WEIGHT_BITS", "OUTPUT_BITS"))
    if precision != (8, 8, 4):
        raise ValueError(f"{macro}/{case}: expected logical 8/8/4, got {precision}")
    if int(prov["provisioned_macros"]) != int(bundle["configured_macros"]):
        raise ValueError(f"{macro}/{case}: provisioned macro count differs from configuration")

    eib, nws, q = (int(v[k]) for k in ("ENCODED_INPUT_BITS", "N_WEIGHT_SLICES", "N_INPUT_SLICES"))
    banks = int(prov["resident_col_banks"])
    columns, remainder = divmod(int(prov["in_macro_outputs"]), banks)
    if remainder:
        raise ValueError(f"{macro}/{case}: resident output columns do not divide into banks")
    physical_cols = columns * nws
    partitions = math.ceil(int(prov["reduction_extent"]) / int(v["ARRAY_PARALLEL_INPUTS"]))
    derived = derive(facts)

    # Each distinct input reaches the dense driver path at least once. Further
    # deliveries due to array fanout, overlapping windows or resident bank
    # rotation cannot be charged as compulsory fills at that path.
    distinct = unique_input_elements(bundle["instance"], bundle["workload_class"])
    unique_bits = distinct * eib
    i = float(bundle["im2col_input_bytes"]) * eib
    o = float(bundle["ccab_output_bytes"]) * 8 * partitions * nws * (1 if derived["input_slice_accumulator"] else q)
    w = float(bundle["resident_weight_bytes"]) * nws * int(v["WEIGHT_BITS_PER_SLICE"])
    terms = {
        "I": i, "U": unique_bits, "Icol": i * physical_cols,
        "IholdCol": i / banks * physical_cols, "Icell": i * physical_cols * int(v["BITS_PER_CELL"]),
        "W": w, "O": o, "qO": q * o, "0": 0.0,
    }
    prices, blocks = facts["energy"]["prices_pj"], facts["block_sizes"]
    records = []
    for component, (dataspace, read_rule, fill_rule, update_rule) in derived["rules"].items():
        fill_rule = FILLS.get((dataspace, fill_rule), fill_rule)
        block = blocks[component]
        price = {k: prices[component].get(k, 0) for k in ("read", "write", "update")}
        reads, fills, updates = terms[read_rule], terms[fill_rule], terms[update_rule]
        energy = (reads * price["read"] + fills * price["write"] + updates * price["update"]) / block
        records.append(dict(component=component, dataspace=dataspace, rule=[read_rule, fill_rule, update_rule],
                            reads=reads, fills=fills, updates=updates, dynamic_pj=energy,
                            block=block, price_pj=price))

    return {
        "macro": macro, "case": case, "model": "bound_v4",
        "boundary": {"plab_input_bytes": bundle["plab_input_bytes"], "im2col_input_bytes": bundle["im2col_input_bytes"],
                     "ccab_output_bytes": bundle["ccab_output_bytes"], "reduction_partitions": partitions,
                     "col_banks": banks, "physical_cols": physical_cols, "weight_footprint_bits": w,
                     "input_slice_accumulator": derived["input_slice_accumulator"],
                     "distinct_input_elements": distinct, "compulsory_driver_fill_bits": unique_bits},
        "predicted_limiter_input_bits": i / banks, "predicted_limiter_output_bits": o,
        "components": records, "dynamic_pj": sum(r["dynamic_pj"] for r in records),
        "facts_ert_sha256": facts["energy"]["ert_sha256"],
    }
