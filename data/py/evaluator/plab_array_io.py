"""Logical array-I/O factors for the PLAB experiment profile.

This module deliberately counts logical tensor data at the array boundary.
It does not use buffer/network counters, ADC/DAC pulses, or bit-slice
components as PLAB traffic.  Those remain LBBA concerns.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping

from evaluator.mapping_reduction import MappingLoop, parse_mapping_loops


@dataclass(frozen=True)
class ArraySpec:
    macro: str
    physical_rows: int
    physical_cols: int
    effective_rows: int
    effective_cols: int
    resident_depth: int
    bit_composition: str

    @property
    def logical_weight_capacity(self) -> int:
        return self.effective_rows * self.effective_cols * self.resident_depth


ARRAY_SPECS: dict[str, ArraySpec] = {
    # The signed 8-bit weight encoding uses four resident 4-bit slices, so the
    # 16 parallel physical outputs hold four logical output channels.
    "sinangil_jssc_2021": ArraySpec(
        "sinangil_jssc_2021", 64, 64, 64, 4, 1,
        "16 columns per signed 8-bit weight",
    ),
    # Each 8-bit ReRAM cell holds half of the signed 16-bit weight encoding.
    "wan_nature_2022": ArraySpec(
        "wan_nature_2022", 256, 256, 256, 128, 1,
        "2 cells per signed 8-bit weight",
    ),
    # The eight resident banks add storage, not simultaneous I/O lanes. They may
    # be assigned temporally to C or M, but only 64 x 16 logical values are active.
    "wang_vlsi_2022": ArraySpec(
        "wang_vlsi_2022", 512, 128, 64, 16, 8,
        "8 resident banks over 64 x 16 active lanes",
    ),
}


@dataclass(frozen=True)
class MacroProvisioning:
    macro: str
    reduction_extent: int
    output_extent: int
    groups: int
    resident_row_banks: int
    resident_col_banks: int
    spatial_c: int
    spatial_r: int
    spatial_s: int
    spatial_m: int
    in_macro_reduction: int
    in_macro_outputs: int
    macro_rows: int
    macro_cols: int
    required_macros: int
    provisioned_macros: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def factorized_array_io(
    instance: Mapping[str, object],
    provisioning: MacroProvisioning,
    input_bits: int,
    output_bits: int,
) -> dict[str, float | str]:
    """Exact flat-array traffic for a weight-resident macro grid.

    Each output position sends every reduction operand to one macro row and
    replicates it across macro columns. Every macro-row partial sum is delivered
    because the PLAB profile has no inter-macro reduction. This counts array
    lane traffic, so convolution-window overlap does not reduce input traffic:
    the array has no input storage that could retain values across positions.
    """
    output_positions = math.prod(
        _extent(instance, dimension) for dimension in ("N", "P", "Q", "G")
    )
    reduction_extent = math.prod(
        _extent(instance, dimension) for dimension in ("C", "R", "S")
    )
    output_elements = math.prod(
        _extent(instance, dimension) for dimension in ("N", "M", "G", "P", "Q")
    )
    input_deliveries = (
        output_positions
        * reduction_extent
        * provisioning.macro_cols
        * provisioning.resident_col_banks
    )
    output_deliveries = output_elements * provisioning.macro_rows
    input_bytes = input_deliveries * input_bits / 8.0
    output_bytes = output_deliveries * output_bits / 8.0
    return {
        "boundary": "factorized inter_macro_in_system_spatial array lanes",
        "encoded_input_bits": float(input_bits),
        "raw_input_signal_bits": float(input_deliveries * input_bits),
        "input_counting_scope": "exact child deliveries across per-macro lanes",
        "input_deliveries": float(input_deliveries),
        "input_bytes": float(input_bytes),
        "outer_reduction_tiles": float(provisioning.macro_rows),
        "output_deliveries": float(output_deliveries),
        "output_bytes": float(output_bytes),
        "total_bytes": float(input_bytes + output_bytes),
    }


def factorized_pointwise_array_io(
    instance: Mapping[str, object],
    provisioning: MacroProvisioning,
    input_bits: int,
    output_bits: int,
) -> dict[str, float | str]:
    """Backward-compatible pointwise wrapper around :func:`factorized_array_io`."""

    if _extent(instance, "R") != 1 or _extent(instance, "S") != 1:
        raise ValueError("factorized pointwise array I/O requires R=S=1")
    return factorized_array_io(instance, provisioning, input_bits, output_bits)


def _divisors(value: int) -> tuple[int, ...]:
    return tuple(candidate for candidate in range(1, value + 1) if value % candidate == 0)


def _residue_candidates(
    array: ArraySpec,
    c_extent: int,
    r_extent: int,
    s_extent: int,
    m_extent: int,
    groups: int,
) -> list[tuple[int, ...]]:
    """Macro grids whose last row along C or last column along M may be short.

    R and S keep exact divisors. The reported C and M factors are balanced over
    the grid rather than filled to the array capacity. Among grids of equal
    size, the one with the fewest padded positions wins, then the fewest banks.
    """

    candidates: list[tuple[int, ...]] = []
    m_capacity = min(m_extent, array.effective_cols)
    for r_spatial in _divisors(r_extent):
        for s_spatial in _divisors(s_extent):
            kernel = r_spatial * s_spatial
            if kernel > array.effective_rows:
                continue
            c_capacity = min(c_extent, array.effective_rows // kernel)
            for c_temporal in range(1, array.resident_depth + 1):
                for m_temporal in range(1, array.resident_depth // c_temporal + 1):
                    c_grid = math.ceil(c_extent / (c_capacity * c_temporal))
                    m_grid = math.ceil(m_extent / (m_capacity * m_temporal))
                    c_spatial = math.ceil(math.ceil(c_extent / c_grid) / c_temporal)
                    m_spatial = math.ceil(math.ceil(m_extent / m_grid) / m_temporal)
                    macro_rows = c_grid * (r_extent // r_spatial) * (s_extent // s_spatial)
                    in_macro_reduction = c_spatial * kernel * c_temporal
                    in_macro_outputs = m_spatial * m_temporal
                    candidates.append(
                        (
                            groups * macro_rows * m_grid,
                            in_macro_reduction * in_macro_outputs,
                            c_temporal * m_temporal,
                            c_temporal,
                            m_temporal,
                            macro_rows,
                            m_grid,
                            c_spatial,
                            r_spatial,
                            s_spatial,
                            m_spatial,
                        )
                    )
    return candidates


def provision_weight_resident_macros(
    instance: Mapping[str, object],
    macro: str,
    *,
    allow_residue: bool = False,
) -> MacroProvisioning:
    """Find the smallest legal macro grid that can keep every weight resident.

    Rows carry the C/R/S reduction dimensions, columns carry M, and G denotes
    independent weight matrices. Resident banks may only add temporal C/M
    factors because that is exactly what ``cim_unit`` permits.

    By default every factor divides its extent. With ``allow_residue`` the last
    macro row along C or the last macro column along M may be short; that grid
    is returned only when it needs strictly fewer macros. For such a grid
    ``macro_rows * in_macro_reduction`` and ``macro_cols * in_macro_outputs``
    may exceed the workload extents.
    """

    try:
        array = ARRAY_SPECS[macro]
    except KeyError as error:
        raise ValueError(f"No PLAB array specification for macro {macro!r}") from error

    c_extent = _extent(instance, "C")
    r_extent = _extent(instance, "R")
    s_extent = _extent(instance, "S")
    m_extent = _extent(instance, "M")
    groups = _extent(instance, "G")
    candidates: list[tuple[int, ...]] = []

    for c_spatial in _divisors(c_extent):
        for r_spatial in _divisors(r_extent):
            for s_spatial in _divisors(s_extent):
                spatial_reduction = c_spatial * r_spatial * s_spatial
                if spatial_reduction > array.effective_rows:
                    continue
                remaining_c = c_extent // c_spatial
                for m_spatial in _divisors(m_extent):
                    if m_spatial > array.effective_cols:
                        continue
                    remaining_m = m_extent // m_spatial
                    for c_temporal in _divisors(remaining_c):
                        for m_temporal in _divisors(remaining_m):
                            if c_temporal * m_temporal > array.resident_depth:
                                continue
                            in_macro_reduction = spatial_reduction * c_temporal
                            in_macro_outputs = m_spatial * m_temporal
                            macro_rows = (c_extent * r_extent * s_extent) // in_macro_reduction
                            macro_cols = m_extent // in_macro_outputs
                            required = groups * macro_rows * macro_cols
                            candidates.append(
                                (
                                    required,
                                    -in_macro_reduction * in_macro_outputs,
                                    -c_temporal,
                                    c_temporal,
                                    m_temporal,
                                    macro_rows,
                                    macro_cols,
                                    c_spatial,
                                    r_spatial,
                                    s_spatial,
                                    m_spatial,
                                )
                            )

    if not candidates:
        raise ValueError(f"No legal resident macro shape for {macro!r}")
    (
        required,
        _,
        _,
        resident_row_banks,
        resident_col_banks,
        macro_rows,
        macro_cols,
        spatial_c,
        spatial_r,
        spatial_s,
        spatial_m,
    ) = min(candidates)
    in_macro_reduction = (c_extent * r_extent * s_extent) // macro_rows
    in_macro_outputs = m_extent // macro_cols
    if allow_residue:
        short = min(
            _residue_candidates(
                array, c_extent, r_extent, s_extent, m_extent, groups
            )
        )
        if short[0] < required:
            (
                required,
                _,
                _,
                resident_row_banks,
                resident_col_banks,
                macro_rows,
                macro_cols,
                spatial_c,
                spatial_r,
                spatial_s,
                spatial_m,
            ) = short
            in_macro_reduction = spatial_c * spatial_r * spatial_s * resident_row_banks
            in_macro_outputs = spatial_m * resident_col_banks
    return MacroProvisioning(
        macro=macro,
        reduction_extent=c_extent * r_extent * s_extent,
        output_extent=m_extent,
        groups=groups,
        resident_row_banks=resident_row_banks,
        resident_col_banks=resident_col_banks,
        spatial_c=spatial_c,
        spatial_r=spatial_r,
        spatial_s=spatial_s,
        spatial_m=spatial_m,
        in_macro_reduction=in_macro_reduction,
        in_macro_outputs=in_macro_outputs,
        macro_rows=macro_rows,
        macro_cols=macro_cols,
        required_macros=required,
        provisioned_macros=required,
    )


@dataclass(frozen=True)
class ArrayIOAnalysis:
    macro: str
    effective_rows: int
    effective_cols: int
    input_reuse_per_datum: float
    output_reduction_per_datum: int
    rho_i: float
    rho_o: float
    in_macro_reduction_extent: int
    in_macro_spatial_factors: dict[str, int]
    in_macro_temporal_factors: dict[str, int]
    in_macro_spatial_reduction_extent: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _extent(instance: Mapping[str, object], dimension: str) -> int:
    value = int(instance.get(dimension, 1))
    if value < 1:
        raise ValueError(f"invalid {dimension} extent: {value}")
    return value


def _projected_axis_cardinality(
    kernel: int, output: int, dilation: int, stride: int
) -> int:
    """Count distinct coordinates in one affine convolution projection."""

    if dilation < 1 or stride < 1:
        raise ValueError("dilation and stride must be positive")
    return len(
        {
            kernel_index * dilation + output_index * stride
            for kernel_index in range(kernel)
            for output_index in range(output)
        }
    )


def _in_macro_spatial_factors(loops: tuple[MappingLoop, ...]) -> dict[str, int]:
    factors: dict[str, int] = {}
    for loop in loops:
        if loop.in_macro and loop.spatial:
            factors[loop.dimension] = factors.get(loop.dimension, 1) * loop.factor
    return factors


def _in_macro_temporal_factors(loops: tuple[MappingLoop, ...]) -> dict[str, int]:
    factors: dict[str, int] = {}
    for loop in loops:
        if loop.in_macro and not loop.spatial:
            factors[loop.dimension] = factors.get(loop.dimension, 1) * loop.factor
    return factors


def analyze_array_io(
    mapping_text: str,
    instance: Mapping[str, object],
    macro: str,
    macro_boundary: str = "inter_macro_in_tile_spatial",
) -> ArrayIOAnalysis:
    """Return the workload-only compulsory sharing factors at one array.

    An input coordinate can be used by M filters at each R/S kernel offset.
    An output coordinate reduces C*R*S products.  The division by effective
    lanes is intentionally fractional: it is the weakest universal lower
    bound.  A later implementation may optionally use integer packet groups.
    """

    try:
        array = ARRAY_SPECS[macro]
    except KeyError as error:
        raise ValueError(f"No PLAB array specification for macro {macro!r}") from error

    loops = parse_mapping_loops(mapping_text, macro_boundary)
    spatial_factors = _in_macro_spatial_factors(loops)
    temporal_factors = _in_macro_temporal_factors(loops)
    r_extent = _extent(instance, "R")
    s_extent = _extent(instance, "S")
    p_extent = _extent(instance, "P")
    q_extent = _extent(instance, "Q")
    input_width = _projected_axis_cardinality(
        r_extent,
        p_extent,
        _extent(instance, "Wdilation"),
        _extent(instance, "Wstride"),
    )
    input_height = _projected_axis_cardinality(
        s_extent,
        q_extent,
        _extent(instance, "Hdilation"),
        _extent(instance, "Hstride"),
    )
    input_elements = math.prod(
        (
            _extent(instance, "N"),
            _extent(instance, "C"),
            _extent(instance, "G"),
            input_width,
            input_height,
        )
    )
    computes = math.prod(
        (
            _extent(instance, "N"),
            _extent(instance, "C"),
            _extent(instance, "M"),
            r_extent,
            s_extent,
            p_extent,
            q_extent,
            _extent(instance, "G"),
        )
    )
    input_reuse = computes / input_elements
    output_reduction = _extent(instance, "C") * _extent(instance, "R") * _extent(instance, "S")
    in_macro_reduction = math.prod(
        loop.factor
        for loop in loops
        if loop.in_macro and loop.dimension in ("C", "R", "S")
    )
    rho_i = input_reuse / array.effective_cols
    # The remaining output deliveries are determined by the complete reduction
    # held in one macro, including temporal resident-bank factors such as Wang C8.
    rho_o = output_reduction / in_macro_reduction
    in_macro_spatial_reduction = math.prod(
        spatial_factors.get(dimension, 1) for dimension in ("C", "R", "S")
    )
    return ArrayIOAnalysis(
        macro=macro,
        effective_rows=array.effective_rows,
        effective_cols=array.effective_cols,
        input_reuse_per_datum=input_reuse,
        output_reduction_per_datum=output_reduction,
        rho_i=rho_i,
        rho_o=rho_o,
        in_macro_reduction_extent=in_macro_reduction,
        in_macro_spatial_factors=spatial_factors,
        in_macro_temporal_factors=temporal_factors,
        in_macro_spatial_reduction_extent=in_macro_spatial_reduction,
    )
