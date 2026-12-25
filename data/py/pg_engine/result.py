"""From the evaluator's report to the result the page shows."""

import math

from evaluator import per_lane as pl

PARTS = {"compute": pl.COMPUTE, "lane": pl.LINK, "external": pl.EXTERNAL}
SYSTEM_ENERGY = {"external": pl.EXTERNAL, "buffer": pl.BUFFER, "lane": pl.LINK, "reduction": "system_reduction"}


def total(*values):
    return None if None in values else math.fsum(values)


def access(report, config):
    """Where the two levels meet the workload's access curve (the CCAB), and what crosses each interconnect.

    Bytes for one run of the layer. `capacity_bytes` is the capacity the curve is read at, `curve_bytes` the curve
    there (inputs and outputs at their logical widths), `bytes` the level's access bound in the macro's encoding and
    `bytes_per_s` the rate of its interconnect, so that bytes / bytes_per_s is the level's latency.
    """
    level, clock, queries = pl.nodes(config), report["clock_seconds"], report["ccab_queries"]
    macros = report["placement"]["provisioned_macros"] * report.get("copies", 1)
    rate = {name: level[name]["attributes"]["shared_bandwidth"] / clock / 8 for name in (pl.LINK, pl.EXTERNAL)}
    rate[pl.LINK] *= macros
    point = lambda name, found, capacity: dict(
        capacity_bytes=capacity, curve_bytes=found[1] + found[2], bytes=report["service_s"][name] * rate[name],
        bytes_per_s=rate[name])
    return dict(macro=point(pl.LINK, queries["first"], queries["first"][0]),
                buffer=point(pl.EXTERNAL, queries["external_latency"], report["capacity_bytes"]))


def shape(report, config, *, rows, macros_per_tile, macro_pj, macro_mm2, buffer_mm2):
    """macro_pj, macro_mm2 and buffer_mm2 are for the whole system; None where there is no stored price or area."""
    seconds = {part: report["service_s"][name] for part, name in PARTS.items()}
    longest = max(seconds.values())
    energy = {part: report["energy_by_resource_pj"][name] for part, name in SYSTEM_ENERGY.items()}
    macros = report["placement"]["provisioned_macros"] * report.get("copies", 1)
    partitions = math.ceil(report["placement"]["reduction_extent"] / rows)
    return dict(
        feasible=True,
        latency_s=dict(seconds, sum=report["latency_sum_s"], max=report["latency_s"],
                       limit=[part for part, value in seconds.items() if math.isclose(value, longest, rel_tol=1e-9)]),
        energy_pj=dict(energy, macro=macro_pj, total=None if macro_pj is None else report["energy_pj"]),
        area_mm2=dict(macro=macro_mm2, buffer=buffer_mm2, total=total(macro_mm2, buffer_mm2)),
        access=access(report, config), macros=macros, tiles=math.ceil(macros / macros_per_tile),
        partial_sums_per_output=partitions * report["slice_partial_sums"]["slices"])


RESIDUE_DOES_NOT_FIT = "the residue placement rule does not fit the stored data of this size"
ONE_MACRO_NO_COPIES = "weight copies are not available at a size that holds the layer in one macro"


def infeasible(reason, detail):
    return dict(feasible=False, reason=reason, detail=detail)


def not_supported(error):
    """The evaluator raised: the page shows its message."""
    return infeasible("not_supported", f"{type(error).__name__}: {error}")


def no_split(copies):
    return infeasible("copies_no_split", f"{copies} copies cannot split the output positions evenly")


def below_curve(curve, buffer_bytes):
    """The infeasible result if the tile buffers are smaller than the workload curve allows, else None."""
    if min(point[0] for point in curve["frontier"]) <= 2 * (curve["resident_weight_bytes"] + buffer_bytes):
        return None
    return infeasible("buffer_below_curve", f"{buffer_bytes} bytes of tile buffers are below the workload curve")
