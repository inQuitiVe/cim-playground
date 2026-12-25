"""Derive macro-only partial-sum traffic from an exact Timeloop mapping."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Mapping


REDUCTION_DIMS = frozenset(("C", "R", "S"))
DEFAULT_MACRO_BOUNDARY = "inter_macro_in_tile_spatial"
_LEVEL_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*)\s+\[")
_LOOP_RE = re.compile(
    r"^\|\s+for\s+([A-Za-z][A-Za-z0-9_]*)\s+in\s+\[0:(\d+)(?:,\d+)?\)"
    r"(?P<spatial>\s+\(Spatial-[XY]\))?\s*$"
)
_FACTOR_RE = re.compile(r"([A-Za-z][A-Za-z_]*)(\d+)")
_YAML_TARGET_RE = re.compile(r"^\s*-\s*target:\s*([^\s#]+)")
_YAML_FIELD_RE = re.compile(r"^\s+(type|factors):\s*(.*?)\s*$")


@dataclass(frozen=True)
class MappingLoop:
    level: str
    dimension: str
    factor: int
    in_macro: bool
    spatial: bool = False


@dataclass(frozen=True)
class MacroReductionAnalysis:
    reduction_dimensions: tuple[str, ...]
    total_reduction_extent: int
    in_macro_reduction_extent: int
    outer_reduction_extent: int
    logical_output_elements: int
    encoded_output_bits: int
    output_partial_sum_bytes: float
    loops: tuple[MappingLoop, ...]


def parse_mapping_loops(
    mapping_text: str, macro_boundary: str = DEFAULT_MACRO_BOUNDARY
) -> tuple[MappingLoop, ...]:
    """Parse loop factors and classify them relative to one macro boundary."""

    current_level: str | None = None
    boundary_seen = False
    loops: list[MappingLoop] = []
    for raw_line in mapping_text.splitlines():
        line = raw_line.strip()
        level_match = _LEVEL_RE.match(line)
        if level_match:
            current_level = level_match.group(1)
            if current_level == macro_boundary:
                if boundary_seen:
                    raise ValueError(f"duplicate macro boundary: {macro_boundary}")
                boundary_seen = True
            continue

        loop_match = _LOOP_RE.match(line)
        if loop_match is None:
            continue
        if current_level is None:
            raise ValueError("mapping loop has no hierarchy level")
        loops.append(
            MappingLoop(
                level=current_level,
                dimension=loop_match.group(1),
                factor=int(loop_match.group(2)),
                # A loop printed at the fanout marker spans macros. Only loops
                # under a later component are local to one macro.
                in_macro=boundary_seen and current_level != macro_boundary,
                spatial=loop_match.group("spatial") is not None,
            )
        )

    if not boundary_seen:
        raise ValueError(f"macro boundary not found: {macro_boundary}")
    return tuple(loops)


def _reduction_products(
    loops: tuple[MappingLoop, ...],
) -> dict[tuple[str, bool], int]:
    products: dict[tuple[str, bool], int] = {}
    for loop in loops:
        if loop.dimension in REDUCTION_DIMS:
            key = (loop.dimension, loop.in_macro)
            products[key] = products.get(key, 1) * loop.factor
    return products


def parse_mapping_yaml_loops(
    mapping_yaml_text: str, macro_boundary: str = DEFAULT_MACRO_BOUNDARY
) -> tuple[MappingLoop, ...]:
    """Parse the machine-readable mapper solution as an independent oracle."""
    entries: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in mapping_yaml_text.splitlines():
        target_match = _YAML_TARGET_RE.match(line)
        if target_match:
            current = {"target": target_match.group(1)}
            entries.append(current)
            continue
        field_match = _YAML_FIELD_RE.match(line)
        if field_match and current is not None:
            current[field_match.group(1)] = field_match.group(2)
    if not entries:
        raise ValueError("mapping YAML has no mapping entries")

    boundary_seen = False
    loops: list[MappingLoop] = []
    for entry in entries:
        mapping_type = entry.get("type")
        if mapping_type not in {"spatial", "temporal"}:
            continue
        level = entry.get("target")
        if level == macro_boundary:
            boundary_seen = True
        factors = str(entry.get("factors", ""))
        for dimension, factor in _FACTOR_RE.findall(factors):
            if int(factor) > 1:
                loops.append(
                    MappingLoop(
                        level=level,
                        dimension=dimension,
                        factor=int(factor),
                        # Mapper YAML enumerates levels from inner to outer.
                        in_macro=not boundary_seen,
                        spatial=mapping_type == "spatial",
                    )
                )
    if not boundary_seen:
        raise ValueError(f"macro boundary not found in mapping YAML: {macro_boundary}")
    return tuple(loops)


def validate_mapping_yaml(
    mapping_text: str,
    mapping_yaml_text: str,
    macro_boundary: str = DEFAULT_MACRO_BOUNDARY,
) -> None:
    """Require text and YAML solutions to agree on C/R/S placement products."""
    text_products = _reduction_products(
        parse_mapping_loops(mapping_text, macro_boundary)
    )
    yaml_products = _reduction_products(
        parse_mapping_yaml_loops(mapping_yaml_text, macro_boundary)
    )
    if text_products != yaml_products:
        raise ValueError(
            "mapping YAML disagrees with map text on C/R/S factor placement: "
            f"text={text_products}, yaml={yaml_products}"
        )


def _dimension(instance: Mapping[str, int], name: str) -> int:
    value = int(instance.get(name, 1))
    if value < 1:
        raise ValueError(f"invalid {name} extent: {value}")
    return value


def analyze_macro_reduction(
    mapping_text: str,
    instance: Mapping[str, int],
    encoded_output_bits: int,
    macro_boundary: str = DEFAULT_MACRO_BOUNDARY,
) -> MacroReductionAnalysis:
    """Compute output psum traffic when only one macro may accumulate."""

    if encoded_output_bits < 1:
        raise ValueError(f"invalid encoded output bits: {encoded_output_bits}")
    loops = parse_mapping_loops(mapping_text, macro_boundary)
    reduction_dimensions = tuple(
        dimension for dimension in ("C", "R", "S") if _dimension(instance, dimension) > 1
    )
    total = math.prod(_dimension(instance, dimension) for dimension in reduction_dimensions)
    inner = math.prod(
        loop.factor
        for loop in loops
        if loop.in_macro and loop.dimension in REDUCTION_DIMS
    )
    outer = math.prod(
        loop.factor
        for loop in loops
        if not loop.in_macro and loop.dimension in REDUCTION_DIMS
    )
    if total != inner * outer:
        raise ValueError(
            "mapping reduction factors do not cover the workload: "
            f"total={total}, in_macro={inner}, outer={outer}"
        )

    output_elements = math.prod(
        _dimension(instance, dimension) for dimension in ("N", "M", "P", "Q", "G")
    )
    output_bytes = output_elements * outer * encoded_output_bits / 8.0
    return MacroReductionAnalysis(
        reduction_dimensions=reduction_dimensions,
        total_reduction_extent=total,
        in_macro_reduction_extent=inner,
        outer_reduction_extent=max(1, outer),
        logical_output_elements=output_elements,
        encoded_output_bits=encoded_output_bits,
        output_partial_sum_bytes=output_bytes,
        loops=loops,
    )
