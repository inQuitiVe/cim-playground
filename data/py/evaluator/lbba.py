#!/usr/bin/env python3
"""Convert per-level access bounds into latency bounds.

Bandwidth is always the bandwidth of one active hardware instance in bytes/s.
``beta`` is the number of active instances serving that level in parallel.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


LEVEL_KINDS = frozenset({"M", "B", "F", "C", "P"})


@dataclass(frozen=True)
class LevelInput:
    name: str
    kind: str
    access_bytes: float | None
    bandwidth_per_instance_bytes_per_s: float | None
    beta: int
    operation_count: float | None = None
    operations_per_cycle_per_instance: float | None = None
    cycle_seconds: float | None = None
    compute_beta_upper_bound: int | None = None
    # Optional placement-descriptor gamma: total logical operations per cycle of the
    # whole active pool (placement.gamma_upper_bound). Default None keeps the
    # submitted rule operations / (compute_beta x operations_per_cycle_per_instance).
    compute_operations_per_cycle_total: float | None = None


@dataclass(frozen=True)
class LevelResult:
    name: str
    kind: str
    access_bytes: float | None
    bandwidth_per_instance_bytes_per_s: float | None
    beta: int
    compute_beta: int | None
    aggregate_bandwidth_bytes_per_s: float | None
    access_latency_s: float | None
    compute_latency_s: float | None
    latency_s: float | None
    contributes_to_bound: bool
    status: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class LbbaResult:
    levels: tuple[LevelResult, ...]
    latency_bound_s: float | None
    bottleneck: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "levels": [level.to_dict() for level in self.levels],
            "latency_bound_s": self.latency_bound_s,
            "bottleneck": self.bottleneck,
        }


def _positive(value: float | None, label: str) -> float | None:
    if value is None:
        return None
    value = float(value)
    if value <= 0:
        raise ValueError(f"{label} must be positive")
    return value


def evaluate_level(spec: LevelInput) -> LevelResult:
    if spec.kind not in LEVEL_KINDS:
        raise ValueError(f"unknown level kind {spec.kind!r}")
    if spec.beta < 1:
        raise ValueError("beta must be positive")
    if spec.compute_beta_upper_bound is not None:
        cap = spec.compute_beta_upper_bound
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            raise ValueError("compute_beta_upper_bound must be a positive integer")
        if spec.kind != "C":
            raise ValueError("compute_beta_upper_bound is valid only for a C level")
        if cap > spec.beta:
            raise ValueError("compute_beta_upper_bound must not exceed beta")

    access = _positive(spec.access_bytes, "access_bytes")
    bandwidth = _positive(
        spec.bandwidth_per_instance_bytes_per_s,
        "bandwidth_per_instance_bytes_per_s",
    )
    aggregate_bandwidth = bandwidth * spec.beta if bandwidth is not None else None
    access_latency = (
        access / aggregate_bandwidth
        if access is not None and aggregate_bandwidth is not None
        else None
    )

    compute_latency = None
    compute_beta = None
    compute_fields = (
        spec.operation_count,
        spec.operations_per_cycle_per_instance,
        spec.cycle_seconds,
    )
    if spec.compute_operations_per_cycle_total is not None and spec.operation_count is None:
        raise ValueError("compute_operations_per_cycle_total requires compute fields")
    if any(value is not None for value in compute_fields):
        if spec.kind != "C":
            raise ValueError("compute fields are valid only for a C level")
        if not all(value is not None for value in compute_fields):
            raise ValueError("C compute latency requires all compute fields")
        operations = _positive(spec.operation_count, "operation_count")
        throughput = _positive(
            spec.operations_per_cycle_per_instance,
            "operations_per_cycle_per_instance",
        )
        cycle_seconds = _positive(spec.cycle_seconds, "cycle_seconds")
        assert operations is not None and throughput is not None and cycle_seconds is not None
        compute_beta = spec.compute_beta_upper_bound or spec.beta
        if spec.compute_operations_per_cycle_total is None:
            compute_latency = operations / (compute_beta * throughput) * cycle_seconds
        else:
            if spec.compute_beta_upper_bound is not None:
                raise ValueError(
                    "compute_operations_per_cycle_total replaces compute_beta_upper_bound"
                )
            total = _positive(
                spec.compute_operations_per_cycle_total,
                "compute_operations_per_cycle_total",
            )
            assert total is not None
            if total > compute_beta * throughput * (1 + 1e-12):
                raise ValueError("descriptor gamma exceeds the physical compute rate")
            compute_latency = operations / total * cycle_seconds

    candidates = [value for value in (access_latency, compute_latency) if value is not None]
    latency = max(candidates) if candidates else None
    if access_latency is not None and compute_latency is not None:
        status = "complete"
    elif compute_latency is not None:
        status = "compute_only"
    elif access_latency is not None:
        status = "access_only"
    elif access is None:
        status = "missing_access"
    else:
        status = "missing_bandwidth"

    return LevelResult(
        name=spec.name,
        kind=spec.kind,
        access_bytes=access,
        bandwidth_per_instance_bytes_per_s=bandwidth,
        beta=spec.beta,
        compute_beta=compute_beta,
        aggregate_bandwidth_bytes_per_s=aggregate_bandwidth,
        access_latency_s=access_latency,
        compute_latency_s=compute_latency,
        latency_s=latency,
        contributes_to_bound=latency is not None,
        status=status,
    )


def evaluate_levels(levels: Iterable[LevelInput]) -> LbbaResult:
    evaluated = tuple(evaluate_level(level) for level in levels)
    contributors = [level for level in evaluated if level.contributes_to_bound]
    if not contributors:
        return LbbaResult(levels=evaluated, latency_bound_s=None, bottleneck=None)
    bottleneck = max(contributors, key=lambda level: float(level.latency_s))
    return LbbaResult(
        levels=evaluated,
        latency_bound_s=bottleneck.latency_s,
        bottleneck=bottleneck.name,
    )


def incomplete_level_names(
    result: LbbaResult, *, require_c_access: bool = True
) -> list[str]:
    """Return missing terms, including a missing C data or compute subterm."""
    missing: list[str] = []
    for level in result.levels:
        if level.kind == "C":
            if require_c_access and level.access_latency_s is None:
                missing.append(f"{level.name}:data")
            if level.compute_latency_s is None:
                missing.append(f"{level.name}:compute")
        elif level.access_latency_s is None:
            missing.append(level.name)
    return missing
