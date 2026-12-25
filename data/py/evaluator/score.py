#!/usr/bin/env python3
"""Compare the frozen prediction with one independently priced native run."""

import hashlib
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET


DATASPACES = ("Weights", "Inputs", "Outputs")
ACTIONS = ("reads", "fills", "updates")
SYSTEM_RESOURCES = ("external_memory", "pooled_io_buffer", "pooled_to_macro_limiter")


def field(level, key, index):
    items = level.findall(f"./stats_/{key}/PerDataSpace/item")
    if len(items) < len(DATASPACES):
        raise ValueError(f"invalid {key} field for {level.findtext('./specs_/LevelSpecs/level_name')}")
    return float(items[index].text)


def read_native(source, required_resources=SYSTEM_RESOURCES):
    root = ET.parse(source).getroot()
    levels, cycles, arithmetic, shared_service = {}, {}, {}, {}
    for level in root.findall("./engine/topology_/levels_/item/px"):
        name = level.findtext("./specs_/LevelSpecs/level_name")
        if not name:
            raise ValueError("missing level name")
        if level.find("./stats_") is None:
            cycles[name] = int(level.findtext("./cycles_"))
            arithmetic[name] = float(level.findtext("./energy_"))
            continue
        cycles[name] = int(level.findtext("./stats_/cycles"))
        native_limit = level.findtext("./specs_/shared_bandwidth/t_")
        if native_limit:
            bandwidth = sum(field(level, "shared_bandwidth", index) for index in range(len(DATASPACES)))
            shared_service[name] = bandwidth * cycles[name] / float(native_limit)
        records = {}
        for index, dataspace in enumerate(DATASPACES):
            instances = field(level, "utilized_instances", index)
            record = {key: instances * field(level, key, index) for key in
                      (*ACTIONS, "energy", "temporal_reductions", "temporal_reduction_energy")}
            record["address_energy"] = field(level, "utilized_clusters", index) * field(level, "addr_gen_energy", index)
            records[dataspace] = record
        levels[name] = records
    if not all(resource in levels for resource in required_resources):
        raise ValueError("native run is missing a required system resource")
    network, spatial_reductions = {}, {}
    for item in root.findall("./engine/topology_/networks_/item"):
        name = item.findtext("./first")
        energy = [float(value.text) for value in item.findall("./second/px/stats_/energy/PerDataSpace/item")]
        link_energy = [float(value.text) for value in item.findall("./second/px/stats_/link_transfer_energy/PerDataSpace/item")]
        reduction_energy = [float(value.text) for value in item.findall("./second/px/stats_/spatial_reduction_energy/PerDataSpace/item")]
        network[name] = math.fsum(energy + link_energy + reduction_energy)
        output = item.findall("./second/px/stats_/spatial_reductions/PerDataSpace/item")
        spatial_reductions[name] = float(output[2].text) if len(output) >= 3 else 0.0
    return levels, cycles, arithmetic, network, shared_service, spatial_reductions


def verify_freeze(stage, artifact):
    prediction = json.loads((stage / "prediction.json").read_text())
    paths = {"architecture_sha256": stage / "input.yaml", "ert_sha256": stage / "shared.ERT.yaml",
             "architecture_facts_sha256": stage / "architecture-facts.json",
             "base_ert_sha256": stage / "pricing/ERT.yaml", "ccab_sha256": artifact}
    manifest = dict((Path(path).name, digest) for digest, path in
                    (line.split("  ", 1) for line in (stage / "PRE_RUN_SHA256SUMS").read_text().splitlines()))
    for name, path in paths.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if prediction[name] != digest:
            raise ValueError(f"changed prediction input: {path}")
    if manifest["prediction.json"] != hashlib.sha256((stage / "prediction.json").read_bytes()).hexdigest():
        raise ValueError("changed frozen prediction")
    if "reduction" in prediction and manifest["reduction.ERT.yaml"] != prediction["reduction"]["ert_sha256"]:
        raise ValueError("the reduction price was not included in the pre-run manifest")
    return prediction


def compare(prediction, run):
    levels, cycles, arithmetic, network, shared_service, spatial = read_native(run / "timeloop-mapper.map+stats.xml")
    rows = []

    def add(group, name, quantity, bound, observed, unit):
        rows.append({"group": group, "resource": name, "quantity": quantity, "unit": unit,
                     "bound": bound, "native": observed,
                     "bound_over_native": bound / observed if observed else "",
                     "holds": bound <= observed * (1 + 1e-9)})

    covered = set()
    for component in prediction["components"]:
        resource, dataspace = component["component"], component["dataspace"]
        if (resource, dataspace) in covered:
            raise ValueError(f"duplicate modeled component: {resource}/{dataspace}")
        covered.add((resource, dataspace))
        observed = levels[resource][dataspace]
        for key in ACTIONS:
            add("action", resource, f"{dataspace} {key}", component[key], observed[key], "scalar")
        add("energy", resource, dataspace, component["dynamic_pj"], observed["energy"], "pJ")
        if resource in SYSTEM_RESOURCES:
            raw = sum(observed[k] * component["price_pj"][a] for k, a in
                      zip(ACTIONS, ("read", "write", "update"), strict=True))
            if not math.isclose(raw, observed["energy"], rel_tol=1e-9, abs_tol=1e-8):
                raise ValueError(f"native action prices differ for {resource}/{dataspace}")

    for resource, records in levels.items():
        for dataspace, actions in records.items():
            if (resource, dataspace) not in covered and actions["energy"] != 0:
                raise ValueError(f"uncovered positive dynamic energy: {resource}/{dataspace}")

    system_dynamic = math.fsum(record["energy"] + record["temporal_reduction_energy"] + record["address_energy"]
                               for records in levels.values() for record in records.values())
    system_dynamic += math.fsum(arithmetic.values()) + math.fsum(network.values())
    stats = (run / "timeloop-mapper.stats.txt").read_text()
    actual_cycles, = re.findall(r"(?m)^Cycles: (\d+)$", stats)
    display_energy, = re.findall(r"(?m)^Energy: (\S+) uJ$", stats)
    leakage = math.fsum(float(value) for value in re.findall(
        r"Leakage energy \(total\)\s*:\s*(\S+) pJ", stats, flags=re.I))
    # stats.txt prints the total and each leakage term with three significant figures (each off by up to 0.5%).
    # When leakage dominates the total (macro D on VGG16 FC6), the two roundings can add up to 1%.
    if not math.isclose((system_dynamic + leakage) / 1e6, float(display_energy), rel_tol=0.01):
        raise ValueError("native dynamic energy plus leakage does not reconcile with the total")
    reduction_details = {}
    if "reduction" in prediction:
        reduction = prediction["reduction"]
        # F64 models the limiter as a wire. Its local dummy-storage reduction
        # count is excluded. Use the first real memories plus the macro fanout.
        reduction_details = {name: levels[name]["Outputs"]["temporal_reductions"]
                             for name in SYSTEM_RESOURCES[:2]}
        fanout = "inter_macro_in_system_spatial <==> pooled_to_macro_limiter"
        reduction_details[fanout] = spatial[fanout]
        observed_bits = math.fsum(reduction_details.values())
        observed_energy = observed_bits * reduction["price_pj_per_add"] / reduction["output_bits"]
        add("action", "system_reduction", "encoded output bit-reductions",
            reduction["bit_actions"], observed_bits, "scalar")
        add("energy", "system_reduction", "system post-array reduction",
            reduction["energy_pj"], observed_energy, "pJ")
        system_dynamic += observed_energy

    clock = prediction["clock_seconds"]
    for name, bound_s in prediction["service_s"].items():
        add("latency", name, "service cycles", bound_s / clock, shared_service.get(name, cycles[name]), "cycles")
    add("latency", "end_to_end", "cycles", prediction["latency_s"] / clock, int(actual_cycles), "cycles")
    add("energy", "end_to_end", "dynamic energy", prediction["energy_pj"], system_dynamic, "pJ")

    coverage = {"temporal_reductions": {name: sum(row["temporal_reductions"] for row in records.values())
                                        for name, records in levels.items()},
                "unpriced_networks": [name for name, value in network.items() if value == 0],
                "system_reduction_native_bit_actions": reduction_details,
                "raw_cimloop_energy_pj_from_xml_before_reduction_price": system_dynamic - observed_energy
                if reduction_details else system_dynamic,
                "declared_priced_lane": "pooled_to_macro_limiter fills"}
    return rows, coverage
