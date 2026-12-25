"""A macro given by eight numbers and one switch: the evaluator's inputs are built from them, without CiMLoop files."""

from contextlib import contextmanager
import math

from evaluator import per_lane as pl, plab_array_io as aio
from evaluator.copies import layouts

from pg_engine import result
from pg_engine.checks import WHOLE, check_macro
from pg_engine.setup import tile_macros

NAME = "custom"


@contextmanager
def registered(numbers, accumulator):
    """Make the macro known to the evaluator inside the block."""
    slices = pl.ACCUMULATES_SLICES
    aio.ARRAY_SPECS[NAME] = aio.ArraySpec(NAME, numbers["rows"], numbers["cols"], numbers["rows"],
                                          numbers["cols"] // numbers["weight_slices"], numbers["depth"], NAME)
    pl.ACCUMULATES_SLICES = (*slices, NAME) if accumulator else slices
    try:
        yield
    finally:
        pl.ACCUMULATES_SLICES = slices
        del aio.ARRAY_SPECS[NAME]


def table(name, **energies):
    return {"name": name, "actions": [{"name": action, "arguments": {}, "energy": energy}
                                      for action, energy in energies.items()]}


def architecture_facts(numbers, accumulator, system):
    accumulating = {"name": "acc", "type": "Storage",
                    "constraints": {"dataspace": {"keep_only": ["Outputs"]}, "temporal": {"factors_only": ["X=0"]}}}
    return {
        "macro": {"INPUT_BITS": 8, "WEIGHT_BITS": 8, "OUTPUT_BITS": 4, "WEIGHT_BITS_PER_SLICE": 1, "BITS_PER_CELL": 1,
                  "ENCODED_INPUT_BITS": numbers["in_bits"], "ENCODED_OUTPUT_BITS": numbers["out_bits"],
                  "N_WEIGHT_SLICES": numbers["weight_slices"], "N_INPUT_SLICES": numbers["input_slices"],
                  "ARRAY_PARALLEL_INPUTS": numbers["rows"], "ARRAY_PARALLEL_OUTPUTS": numbers["cols"]},
        "nodes": [{"name": "macro", "type": "Container"}, *([accumulating] if accumulator else [])],
        "energy": {"ert_sha256": ""}, "block_sizes": {"acc": 1}, "compute": {"cycle_seconds": numbers["cycle_s"]},
        "request": {"jinja": {"macro": NAME}}, "placement_policy": system.policy,
    }


def architecture(dims, macros, tiles, clock, lane_bits, system):
    unit = {"datawidth": 1, "width": 1}
    return {
        "problem": {"instance": dict(dims)},
        "architecture": {"subtree": [{"local": [
            {"name": f"{pl.EXTERNAL}[1..1]",
             "attributes": {**unit, "shared_bandwidth": 8 * system.external_rate * clock}},
            {"name": f"{pl.BUFFER}[1..1]", "attributes": {**unit, "depth": tiles * system.tile_bytes * 8}},
            {"name": f"{pl.LINK}[1..{macros}]",
             "attributes": {**unit, "shared_bandwidth": lane_bits * system.lane, "shared_bandwidth_exclude_fills": True}},
        ]}]},
        "architecture_constraints": {"targets": [
            {"target": pl.EXTERNAL, "type": "temporal", "factors": "X=1" if system.pin_slices else "",
             "rmw_first_update": ["Outputs"] if system.read_back else []},
            {"target": pl.BUFFER, "type": "bypass", "keep": ["Inputs", "Outputs"], "bypass": ["Weights"]},
        ]},
    }


def evaluate(numbers, accumulator, workload, system, add_pj, store):
    problem = check_macro(numbers)
    if problem:
        return result.infeasible("invalid_number", problem)
    numbers = {name: int(value) if name in WHOLE else value for name, value in numbers.items()}
    dims, curve = store.dims(workload), store.curve(workload)
    if not layouts(dims, system.copies):
        return result.no_split(system.copies)
    try:
        with registered(numbers, accumulator), tile_macros(system.macros_per_tile):
            facts = architecture_facts(numbers, accumulator, system)
            with pl.placement_policy.applied(system.policy, aio):
                macros = aio.provision_weight_resident_macros(dict(dims), NAME).provisioned_macros * system.copies
            # As evaluator.per_lane.reconfigure sizes the tile buffers.
            tiles = min(math.ceil(macros / pl.TILE_MACROS), pl.DEPTH_LIMIT // (system.tile_bytes * 8))
            facts["buffer_banks"] = tiles
            if system.copies > 1:
                facts["copies"] = system.copies
            problem = result.below_curve(curve, tiles * system.tile_bytes)
            if problem:
                return problem
            config = architecture(dims, macros, tiles, numbers["cycle_s"], sum(pl.lane_bits(facts)), system)
            # The macro's own prices are zero: only the four system parts of the energy are used.
            silent = dict(read=0.0, write=0.0, update=0.0)
            ert = {"ERT": {"tables": [table(f"system.{name}[1..1]", **silent)
                                      for name in (pl.EXTERNAL, pl.BUFFER, pl.LINK, "acc")]}}
            reduction = {"ERT": {"tables": [table("system.output_reduction", add=add_pj)]}}
            report, _ = pl.predict(config, facts, curve, ert, reduction)
        return result.shape(report, config, rows=numbers["rows"], macros_per_tile=system.macros_per_tile,
                            macro_pj=None, macro_mm2=None, buffer_mm2=None)
    except Exception as error:  # the page shows whatever the evaluator does not accept
        return result.not_supported(error)
