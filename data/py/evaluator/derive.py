#!/usr/bin/env python3
"""Derive the per-component action rules of predict_v2 from architecture facts alone.

predict_v2 (20261123_blind_3x6) hard-codes, per macro, which limiter flow drives each macro component
and by what multiplier. Those rules were read off native GPT2-118 counters. This script rebuilds them
from the architecture tree in the facts file plus the weight placement, with no mapper output:

  Tree walk below the `macro` container. Each Storage node is classified by the dataspaces it keeps
  (`keep_only`) and by its level:
    top     above the column ArrayContainer (meshX > 1); columns share inputs
    column  between the column and row ArrayContainers; one instance per physical column
    cell    below the row ArrayContainer (meshY > 1); one instance per cell

  Inputs   top/column: (I, I, 0)  every input bit enters the macro once and is driven once.
           cell:       (Icol, Icol, 0)  the bit is multicast to every used column.
  Weights  top/column: none  weights are resident, so drivers write nothing.
           cell, first weight keeper (the cell storage): (Icell, 0, 0)  each input bit reads each used
           column's cell, BITS_PER_CELL bits each.
           cell, later weight keepers (ports fed from the cell): (Icol, Icol, 0).
  Outputs  An output keeper whose temporal constraint is `factors_only: [X=0]` holds the whole input-bit
           (X) loop: it accumulates the input slices inside the macro.
           above that accumulator, or with none: (O, O, O)
           the accumulator:                    (qO, O, qO)  q partial updates in, one result out
           below the accumulator:              (qO, qO, qO) one value per input slice

  Limiter flows (unchanged from predict_v2):
    I = ski-slope/PLAB input bytes (im2col) x ENCODED_INPUT_BITS
    O = ski-slope/PLAB output bytes x 8 x F,
    F = temporal banks x N_WEIGHT_SLICES x (1 if an in-macro input-slice accumulator exists else N_INPUT_SLICES)
    cols_used = in-macro outputs (placement) x N_WEIGHT_SLICES, q = N_INPUT_SLICES, cell = BITS_PER_CELL
"""
from __future__ import annotations

SKIP = {"here_to_fix_a_bug"}  # Timeloop workaround level below the virtualized MAC


def _keeps(node: dict) -> list[str]:
    ds = (node.get("constraints") or {}).get("dataspace") or {}
    return list(ds.get("keep_only") or ds.get("keep") or [])


def _accumulates_input_slices(node: dict) -> bool:
    temporal = (node.get("constraints") or {}).get("temporal") or {}
    return "X=0" in (temporal.get("factors_only") or [])


def derive(facts: dict) -> dict:
    nodes = facts["nodes"]
    start = next(i for i, n in enumerate(nodes) if n["name"] == "macro") + 1
    level, rules, weight_home_seen = "top", {}, False
    accumulator, below_accumulator = None, False
    for n in nodes[start:]:
        mesh = n.get("mesh") or {}
        if n["type"] == "ArrayContainer":
            level = "column" if mesh.get("meshX", 1) > 1 else "cell" if mesh.get("meshY", 1) > 1 else level
            continue
        if n["type"] != "Storage" or not n["name"] or n["name"] in SKIP:
            continue
        keeps = _keeps(n)
        if "Outputs" in keeps:
            if _accumulates_input_slices(n):
                if accumulator is not None:
                    raise ValueError("two input-slice accumulators")
                accumulator = n["name"]
                rules[n["name"]] = ("Outputs", "qO", "O", "qO")
                below_accumulator = True
            elif below_accumulator:
                rules[n["name"]] = ("Outputs", "qO", "qO", "qO")
            else:
                rules[n["name"]] = ("Outputs", "O", "O", "O")
        elif "Inputs" in keeps:
            rules[n["name"]] = ("Inputs", "I", "I", "0") if level != "cell" else ("Inputs", "Icol", "Icol", "0")
        elif "Weights" in keeps and level == "cell":
            rules[n["name"]] = ("Weights", "Icol", "Icol", "0") if weight_home_seen else ("Weights", "Icell", "0", "0")
            weight_home_seen = True
    v = facts["macro"]
    return {"rules": rules, "input_slice_accumulator": accumulator,
            "output_factor_rule": "banks x N_WEIGHT_SLICES x " + ("1" if accumulator else "N_INPUT_SLICES"),
            "N_INPUT_SLICES": v["N_INPUT_SLICES"], "N_WEIGHT_SLICES": v["N_WEIGHT_SLICES"],
            "BITS_PER_CELL": v["BITS_PER_CELL"], "ENCODED_INPUT_BITS": v["ENCODED_INPUT_BITS"]}
