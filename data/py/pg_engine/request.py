"""The settings of one evaluation, and their reading from JSON."""

from dataclasses import dataclass, fields

from evaluator import per_lane as pl
from evaluator.placement_policy import POLICIES

from pg_engine.checks import WHOLE, check_macro, is_number, is_whole

LARGEST_TILE_KIB = pl.DEPTH_LIMIT // 8 / 1024  # one tile buffer has to fit the evaluator's 32-bit depth


class Invalid(ValueError):
    """A setting out of its range. The message goes to the page."""


@dataclass(frozen=True)
class Prices:
    dram_pj: float
    wire_pj: float
    sram_scale: float


@dataclass(frozen=True)
class System:
    copies: int = 1
    tile_kib: float = 64
    macros_per_tile: int = 4
    channels: float = 1
    channel_rate: float = 9.6e9
    lane: float = 1.0
    policy: str = "divisor"
    pin_slices: bool = False
    read_back: bool = True
    prices: Prices | None = None

    @property
    def tile_bytes(self):
        return int(self.tile_kib * 1024)

    @property
    def external_rate(self):
        return self.channels * self.channel_rate


@dataclass(frozen=True)
class Published:
    name: str
    size: str


@dataclass(frozen=True)
class Custom:
    numbers: dict
    accumulator: bool


@dataclass(frozen=True)
class Request:
    workload: str
    macro: Published | Custom
    add_pj: float | None
    system: System


def names(kind):
    return [field.name for field in fields(kind)]


def table(value, name, allowed, required=()):
    """`value` as a dict with no key outside `allowed` and every key of `required`."""
    if not isinstance(value, dict):
        raise Invalid(f"{name} must be an object")
    for key in value:
        if key not in allowed:
            raise Invalid(f"unknown setting {key!r} in {name}")
    for key in required:
        if key not in value:
            raise Invalid(f"{name} needs {key}")
    return value


def positive(value, name):
    if not is_number(value) or value <= 0:
        raise Invalid(f"{name} must be a number above 0")
    return value


def text(value, name):
    if not isinstance(value, str):
        raise Invalid(f"{name} must be a text")
    return value


def switch(value, name):
    if not isinstance(value, bool):
        raise Invalid(f"{name} must be true or false")
    return value


def parse_macro(value):
    kind = value.get("kind") if isinstance(value, dict) else None
    if kind == "published":
        table(value, "macro", ("kind", "name", "size"), ("name", "size"))
        return Published(text(value["name"], "macro.name"), text(value["size"], "macro.size"))
    if kind == "custom":
        numbers = (*WHOLE, "cycle_s")
        table(value, "macro", ("kind", "accumulator", *numbers), ("accumulator", *numbers))
        problem = check_macro(value)
        if problem:
            raise Invalid(problem)
        plain = {name: int(value[name]) if name in WHOLE else value[name] for name in numbers}
        return Custom(plain, switch(value["accumulator"], "accumulator"))
    raise Invalid("macro.kind must be published or custom")


def parse_system(value):
    given = dict(table(value, "system", names(System)))
    for name in ("copies", "macros_per_tile"):
        if name in given:
            if not is_whole(given[name]):
                raise Invalid(f"{name} must be a whole number of at least 1")
            given[name] = int(given[name])
    for name in ("tile_kib", "channels", "channel_rate", "lane"):
        if name in given:
            positive(given[name], name)
    if "tile_kib" in given and not 1 <= given["tile_kib"] * 1024 <= LARGEST_TILE_KIB * 1024:
        raise Invalid(f"tile_kib must be from 1/1024 to {LARGEST_TILE_KIB:,.0f}")
    for name in ("pin_slices", "read_back"):
        if name in given:
            switch(given[name], name)
    if "policy" in given and given["policy"] not in POLICIES:
        raise Invalid(f"policy must be one of {', '.join(POLICIES)}")
    if given.get("prices") is not None:
        prices = table(given["prices"], "prices", names(Prices), names(Prices))
        given["prices"] = Prices(**{name: positive(price, name) for name, price in prices.items()})
    return System(**given)


def parse(obj):
    table(obj, "the request", ("workload", "macro", "reduction", "system"), ("workload", "macro"))
    macro = parse_macro(obj["macro"])
    add_pj = table(obj.get("reduction", {}), "reduction", ("add_pj",)).get("add_pj")
    if add_pj is not None:
        positive(add_pj, "add_pj")
    elif isinstance(macro, Custom):
        raise Invalid("a user-defined macro needs a price per add")
    return Request(text(obj["workload"], "workload"), macro, add_pj, parse_system(obj.get("system", {})))
