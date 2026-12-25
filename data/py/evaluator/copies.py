"""Weight duplication: k complete copies, each in its own macros, with disjoint output positions."""

import math
import re

FANOUT = "inter_macro_in_system_spatial"
POSITIONS = "NPQ"


def layouts(instance, copies):
    """Splits of the batch and output positions over the copies. Every factor divides its dimension."""
    extents = [instance.get(dim, 1) for dim in POSITIONS]
    factors = [[f for f in range(1, min(copies, extent) + 1) if copies % f == 0 and extent % f == 0] for extent in extents]
    return [dict(zip(POSITIONS, (n, p, q))) for n in factors[0] for p in factors[1] for q in factors[2]
            if n * p * q == copies]


def multiply(config, copies, layout=None):
    """Give a one-copy CiMLoop input `copies` times the macros and fix the split between the copies."""
    layout = layout or next(iter(layouts(config["problem"]["instance"], copies)), None)
    if layout is None or math.prod(layout.values()) != copies:
        raise ValueError(f"no legal split of the output positions over {copies} copies")
    local = config["architecture"]["subtree"][0]["local"]
    start = next(i for i, node in enumerate(local) if node["name"].startswith(f"{FANOUT}[")) + 1
    for node in local[start:]:
        name, count = re.fullmatch(r"(.+)\[1\.\.(\d+)\]", node["name"]).groups()
        node["name"] = f"{name}[1..{int(count) * copies}]"
        node["attributes"]["meshX"] *= copies
    rule, = [target for target in config["architecture_constraints"]["targets"]
             if (target["target"], target["type"]) == (FANOUT, "spatial")]
    factors = dict(item.split("=") for item in rule["factors"].split(","))
    if any(factors[dim] != "1" for dim in POSITIONS):
        raise ValueError("the input already splits output positions over macros")
    factors.update({dim: str(factor) for dim, factor in layout.items()})
    rule["factors"] = ",".join(f"{dim}={factor}" for dim, factor in factors.items())


def rename_tables(text, config):
    """Match the component counts of a price or area table to the input."""
    for node in config["architecture"]["subtree"][0]["local"]:
        name = node["name"].split("[")[0]
        text = re.sub(rf"\.{name}\[1\.\.\d+\]", f".{node['name']}", text)
    return text
