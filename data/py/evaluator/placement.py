"""Weight placement descriptor and the throughput bounds derived from it.

Additive to the submitted LBBA path: nothing here changes ``lbba.py`` defaults.
See ``studies/placement-core/descriptor.md`` for the definitions, the hardware
assumption A1, and the six frozen checks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import math


@dataclass(frozen=True)
class MacroFacts:
    """Per-macro facts at one workload precision."""

    macro: str
    effective_rows: int
    effective_cols: int
    resident_depth: int
    ideal_macs_per_macro: float

    @property
    def logical_cells(self) -> int:
        return self.effective_rows * self.effective_cols

    @property
    def macs_per_weight_per_cycle(self) -> float:
        return self.ideal_macs_per_macro / self.logical_cells


@dataclass(frozen=True)
class Placement:
    """How one workload's weights are laid out over a macro pool."""

    copies: int = 1
    replica_layout: tuple[int, int, int] = (1, 1, 1)  # rep_n, rep_p, rep_q
    spatial_c: int = 1
    spatial_r: int = 1
    spatial_s: int = 1
    spatial_m: int = 1
    temporal_c: int = 1
    temporal_m: int = 1
    macro_rows: int = 1
    macro_cols: int = 1
    groups: int = 1
    provisioned_macros: int | None = None
    active_macros: int | None = None
    concurrent_banks: int = 1
    reduction_extent: int | None = None  # C*R*S of one group; None leaves the rows uncapped
    output_extent: int | None = None     # M of one group; None leaves the columns uncapped

    def __post_init__(self) -> None:
        if self.copies < 1:
            raise ValueError("copies must be >= 1")
        rep = 1
        for factor in self.replica_layout:
            if factor < 1:
                raise ValueError("replica_layout factors must be >= 1")
            rep *= factor
        if rep != self.copies:
            raise ValueError("product of replica_layout must equal copies")
        if self.concurrent_banks < 1:
            raise ValueError("concurrent_banks must be >= 1")
        for name in ("spatial_c", "spatial_r", "spatial_s", "spatial_m", "temporal_c",
                     "temporal_m", "macro_rows", "macro_cols", "groups"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        for name in ("reduction_extent", "output_extent"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.active_macros is not None and self.active_macros > self.pool:
            raise ValueError("active_macros exceeds provisioned_macros")

    @property
    def required_macros(self) -> int:
        return self.groups * self.macro_rows * self.macro_cols

    @property
    def pool(self) -> int:
        return self.provisioned_macros if self.provisioned_macros is not None else self.required_macros * self.copies

    @property
    def fed_macros(self) -> int:
        """Macros the stated placement feeds (default: one grid per copy)."""
        if self.active_macros is not None:
            if self.active_macros > self.pool:
                raise ValueError("active_macros exceeds provisioned_macros")
            return self.active_macros
        return min(self.pool, self.required_macros * self.copies)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def usable_cells(facts: MacroFacts, placement: Placement) -> int:
    """Most weight cells that one evaluation of a bank can use.

    A row carries one input of the reduction, a column one output channel. All
    columns share the row inputs, so one evaluation serves one group, and at most
    ``min(rows, C*R*S) x min(cols, M)`` cells do useful MACs. The rule assumes that a
    bank does not hold several groups in one evaluation (no diagonal packing).
    """
    rows, cols = facts.effective_rows, facts.effective_cols
    if placement.reduction_extent is not None:
        rows = min(rows, placement.reduction_extent)
    if placement.output_extent is not None:
        cols = min(cols, placement.output_extent)
    return rows * cols


def gamma_upper_bound(
    facts: MacroFacts,
    placement: Placement,
    weights_per_copy: int,
    *,
    even_bank_fill: bool = False,
) -> float:
    """Upper bound on the run-average logical MACs per cycle of the whole active pool.

    Each active macro does at most ``macs_per_weight x computing weights`` MACs
    per cycle, and never more than ``ideal_macs_per_macro``. A macro's weights
    occupy at least ``ceil(weights / usable_cells)`` banks, every occupied bank
    needs one evaluation per MAC of its weights, and a cycle evaluates at most
    ``concurrent_banks`` banks (A1). So over a run at most the fraction
    ``concurrent_banks / occupied banks`` of a macro's weights compute per cycle.
    The busiest macro holds at least the average weight count, which is used here.

    Assumptions: A1; a bank evaluates at most ``usable_cells`` weights at once; every
    resident weight cell performs the same number of MACs (a dense workload whose
    operations are split equally over the copies). Without the last one the
    result is not a bound. Without the layer extents in ``placement`` the usable
    cells are all ``logical_cells``.

    ``even_bank_fill=True`` is the earlier rule (descriptor.md §3b), which takes
    ``resident_depth`` as the number of occupied banks. It is the rate of a fill
    spread over every resident bank and is not a bound for a tighter packing
    (studies/energy/experiments/20261211_wang_bank_packing).
    """
    if weights_per_copy < 1:
        raise ValueError("weights_per_copy must be >= 1")
    if placement.concurrent_banks > facts.resident_depth:
        raise ValueError("concurrent_banks exceeds the macro's resident_depth")
    total_resident = placement.copies * weights_per_copy
    fed = placement.fed_macros
    per_macro = Fraction(total_resident, fed)
    # At most concurrent_banks of the occupied banks compute per cycle. If the
    # macro's resident weights fit in the concurrent banks' cells, all compute.
    if even_bank_fill:
        concurrent_capacity = facts.logical_cells * placement.concurrent_banks
        occupied = facts.resident_depth if per_macro > concurrent_capacity else placement.concurrent_banks
    else:
        occupied = math.ceil(per_macro / usable_cells(facts, placement))
    computing_per_macro = (per_macro * placement.concurrent_banks / occupied
                           if occupied > placement.concurrent_banks else per_macro)
    per_macro_macs = min(float(facts.ideal_macs_per_macro),
                         facts.macs_per_weight_per_cycle * float(computing_per_macro))
    return per_macro_macs * fed


def compute_cycles_lower_bound(
    facts: MacroFacts,
    placement: Placement,
    weights_per_copy: int,
    operations: int,
    *,
    even_bank_fill: bool = False,
) -> float:
    """Compute-term latency in cycles: operations / gamma_C(k)."""
    gamma = gamma_upper_bound(facts, placement, weights_per_copy, even_bank_fill=even_bank_fill)
    if gamma <= 0:
        raise ValueError("gamma upper bound must be positive")
    return operations / gamma


def beta_access_upper_bound(placement: Placement, weights_per_copy: int) -> int:
    """Valid access-beta upper bound over all legal shardings (descriptor.md §3c).

    A macro holds at least one weight, so k copies can feed at most k x |W| macros.
    Checked on nine frozen controls (experiments/20261113_beta_checks): valid, but equal
    to the physical count in all of them; the per-grid rule under-counts sharded copies.
    """
    if weights_per_copy < 1:
        raise ValueError("weights_per_copy must be >= 1")
    return min(placement.pool, placement.copies * weights_per_copy)


def beta_reachable_links(placement: Placement, weights_per_copy: int, links: int) -> int:
    """Upper bound on links at one level that can carry traffic (descriptor.md §3d).

    Assumption A2: at this level every macro sits behind exactly one link and receives
    data only through it. A link with no active macro behind it carries nothing, so at
    most ``min(links, active macros)`` links are busy; this holds for any spread of the
    active macros over the links. Example: 10 lanes, 1 active macro -> 1 lane.
    With ``active_macros`` undeclared the rule falls back to the any-sharding count
    (``beta_access_upper_bound``), never to the one-grid-per-copy default, which
    under-counts sharded copies (experiments/20261113_beta_checks, R1).
    """
    if links < 1:
        raise ValueError("links must be >= 1")
    if placement.active_macros is not None:
        active = placement.active_macros
    else:
        active = beta_access_upper_bound(placement, weights_per_copy)
    return min(links, active)


def placement_from_provisioning(provisioning: object, copies: int = 1) -> Placement:
    """Default descriptor for a submitted ``plab_array_io.MacroProvisioning``.

    One copy on the provisioned grid, every provisioned macro active, one concurrent
    bank. ``provisioning_from_placement`` inverts this exactly (slide 7 round trip).
    """
    p = provisioning
    return Placement(
        copies=copies,
        replica_layout=(copies, 1, 1),
        spatial_c=p.spatial_c,
        spatial_r=p.spatial_r,
        spatial_s=p.spatial_s,
        spatial_m=p.spatial_m,
        temporal_c=p.resident_row_banks,
        temporal_m=p.resident_col_banks,
        macro_rows=p.macro_rows,
        macro_cols=p.macro_cols,
        groups=p.groups,
        provisioned_macros=p.provisioned_macros,
        active_macros=p.provisioned_macros,
        reduction_extent=p.reduction_extent,
        output_extent=p.output_extent,
    )


def provisioning_from_placement(placement: Placement, macro: str, instance: dict) -> dict:
    """Rebuild the MacroProvisioning fields from a placement and the workload extents."""

    def extent(dim: str) -> int:
        return int(instance.get(dim, 1))

    reduction = extent("C") * extent("R") * extent("S")
    outputs = extent("M")
    groups = extent("G")
    if groups != placement.groups:
        raise ValueError("placement groups do not match the workload")
    if reduction % placement.macro_rows or outputs % placement.macro_cols:
        raise ValueError("macro grid does not divide the workload")
    return {
        "macro": macro,
        "reduction_extent": reduction,
        "output_extent": outputs,
        "groups": groups,
        "resident_row_banks": placement.temporal_c,
        "resident_col_banks": placement.temporal_m,
        "spatial_c": placement.spatial_c,
        "spatial_r": placement.spatial_r,
        "spatial_s": placement.spatial_s,
        "spatial_m": placement.spatial_m,
        "in_macro_reduction": reduction // placement.macro_rows,
        "in_macro_outputs": outputs // placement.macro_cols,
        "macro_rows": placement.macro_rows,
        "macro_cols": placement.macro_cols,
        "required_macros": placement.required_macros,
        "provisioned_macros": placement.pool,
    }
