#!/usr/bin/env python3
"""Per-lane links, tile buffers and summed latency on top of the shared evaluator.

Usage: python -m evaluator.per_lane stage <source pairs> <new stage> [--select REGEX]
       python -m evaluator.per_lane score <stage> <run name> [<run name> ...] --out <new folder>
"""

import argparse
import csv
from functools import cache
import json
import math
from pathlib import Path
import re
import shutil

import yaml

from evaluator import base, copies as duplication, placement_policy, score as scoring

CCAB = Path(__file__).resolve().parents[1] / "data/ccab"

EXTERNAL, BUFFER, LINK, COMPUTE = base.EXTERNAL, base.BUFFER, base.LINK, "virtual_bitwise_mac"
SEGMENTS = (COMPUTE, LINK, EXTERNAL)
EXTERNAL_RATE = 9.6e9
TILE_BYTES, TILE_MACROS = 64 * 1024, 4
ACCUMULATES_SLICES = ("wan_nature_2022",)
OUTPUT_ONCE = {"Outputs": 0.5}
DEPTH_LIMIT = 2**32 - 1  # CiMLoop stores a depth in 32 bits
Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
Dumper = getattr(yaml, "CSafeDumper", yaml.SafeDumper)
# Six resident banks for macro C on DPT-Large layer 225.
BANKS = ("factors: P=1,Q=1,R=1,S=1,N=1,X=1,C=2,M=2\n", "factors: P=1,Q=1,R=1,S=3,N=1,X=1,C=2,M=1\n")


def read(path):
    return yaml.load(path.read_text(), Loader=Loader)


def lane_bits(facts):
    """Nominal peak input and output demand of one macro, in bits per cycle."""
    macro, slices = facts["macro"], facts["macro"]["N_INPUT_SLICES"]
    inputs = macro["ARRAY_PARALLEL_INPUTS"] * macro["ENCODED_INPUT_BITS"] / slices
    outputs = macro["ARRAY_PARALLEL_OUTPUTS"] * macro["ENCODED_OUTPUT_BITS"]
    if facts["request"]["jinja"]["macro"] in ACCUMULATES_SLICES:
        outputs /= slices
    return inputs, outputs


def nodes(config):
    return {node["name"].split("[")[0]: node for node in config["architecture"]["subtree"][0]["local"]}


def reconfigure(config, facts, tile_bytes=TILE_BYTES, external_rate=EXTERNAL_RATE, copies=1, layout=None):
    """Set the weight copies, lane width, tile buffers, external rate and the CiMLoop search."""
    if copies > 1:
        duplication.multiply(config, copies, layout)
    level = nodes(config)
    macros = int(level[LINK]["name"].split("..", 1)[1].rstrip("]"))
    # At the depth limit (over 8,191 tiles of 64 KiB) the node still holds every input and output of the layer.
    tiles = min(math.ceil(macros / TILE_MACROS), DEPTH_LIMIT // (tile_bytes * 8))
    level[BUFFER]["attributes"]["depth"] = tiles * tile_bytes * 8
    level[EXTERNAL]["attributes"]["shared_bandwidth"] = 8 * external_rate * facts["compute"]["cycle_seconds"]
    level[LINK]["attributes"].update(shared_bandwidth=sum(lane_bits(facts)),
                                     per_dataspace_bandwidth_consumption_scale=dict(OUTPUT_ONCE))
    facts["buffer_banks"] = tiles
    if copies > 1:
        facts["copies"] = copies
    mapper = config["mapper"]
    for key in ("search_size", "victory_condition", "max_permutations_per_if_visit", "optimization_metric"):
        mapper.pop(key, None)
    mapper.update(algorithm="linear_pruned", num_threads=1, timeout=1_000_000_000, optimization_metrics=["delay", "energy"])


def predict(config, facts, artifact, base_ert, reduction_ert):
    report, ert = placement_policy.predict(config, facts, artifact, base_ert, reduction_ert)
    service, clock = report["service_s"], report["clock_seconds"]
    rate = nodes(config)[EXTERNAL]["attributes"]["shared_bandwidth"] / clock
    service[EXTERNAL] += report["external_output_read"]["bits"] / rate
    report["latency_s"] = max(service.values())
    report["latency_sum_s"] = math.fsum(service.values())
    report["lane_bits_per_cycle"] = dict(zip(("inputs", "outputs"), lane_bits(facts)))
    return report, ert


@cache
def frontier(workload):
    path = CCAB / f"{workload}.json"
    return path, json.loads(path.read_text())


def stage_pair(source, dest, workload, edit=None, **axes):
    """Copy one archived pair under the new limits and freeze its prediction."""
    text = (source / "input.yaml").read_text()
    if source.name.startswith("wang_vlsi_2022__dpt225_conv2d") and BANKS[0] in text:
        text = text.replace(*BANKS)
    config = yaml.load(text, Loader=Loader)
    facts = json.loads((source / "architecture-facts.json").read_text())
    reconfigure(config, facts, **axes)
    if edit:
        edit(config, facts)
    (dest / "pricing").mkdir(parents=True)
    (dest / "input.yaml").write_text(yaml.dump(config, Dumper=Dumper, sort_keys=False))
    (dest / "architecture-facts.json").write_text(json.dumps(facts, indent=2) + "\n")
    shutil.copy2(source / "reduction.ERT.yaml", dest / "reduction.ERT.yaml")
    for name in ("pricing/ERT.yaml", "pricing/ART.yaml"):
        tables = (source / name).read_text()
        (dest / name).write_text(duplication.rename_tables(tables, config) if "copies" in facts else tables)
    path, artifact = frontier(workload)
    report, ert = predict(config, facts, artifact, read(dest / "pricing/ERT.yaml"), read(dest / "reduction.ERT.yaml"))
    (dest / "shared.ERT.yaml").write_text(yaml.dump(ert, Dumper=Dumper, sort_keys=False))
    report.update(ccab_sha256=base.digest(path), architecture_sha256=base.digest(dest / "input.yaml"),
                  architecture_facts_sha256=base.digest(dest / "architecture-facts.json"),
                  ert_sha256=base.digest(dest / "shared.ERT.yaml"), base_ert_sha256=base.digest(dest / "pricing/ERT.yaml"))
    report["reduction"]["ert_sha256"] = base.digest(dest / "reduction.ERT.yaml")
    (dest / "prediction.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    names = ("input.yaml", "architecture-facts.json", "pricing/ERT.yaml", "pricing/ART.yaml", "reduction.ERT.yaml",
             "shared.ERT.yaml", "prediction.json")
    (dest / "PRE_RUN_SHA256SUMS").write_text("".join(f"{base.digest(dest / name)}  {name}\n" for name in names))
    return report


def score_pair(folder, run):
    """Compare one run with its frozen prediction. Returns the paired row and every entry."""
    prediction = scoring.verify_freeze(folder, frontier(json.loads((folder / "prediction.json").read_text())["case"])[0])
    entries, _ = scoring.compare(prediction, run)
    clock = prediction["clock_seconds"]
    seconds = {row["resource"]: (row["bound"] * clock, row["native"] * clock) for row in entries
               if row["group"] == "latency"}
    bound, native = (math.fsum(seconds[name][side] for name in SEGMENTS) for side in (0, 1))
    entries.append(dict(group="latency", resource="end_to_end_sum", quantity="seconds", unit="s", bound=bound,
                        native=native, bound_over_native=bound / native, holds=bound <= native * (1 + 1e-9)))
    energy, = [row for row in entries if (row["group"], row["resource"]) == ("energy", "end_to_end")]
    row = dict(pair=folder.name, macro=prediction["macro"], workload=prediction["case"], run=run.name,
               macros=prediction["placement"]["provisioned_macros"] * prediction.get("copies", 1), clock_s=clock)
    for name, short in zip(SEGMENTS, ("compute", "link", "external")):
        row[f"{short}_bound_s"], row[f"{short}_cimloop_s"] = seconds[name]
    row.update(sum_bound_s=bound, sum_cimloop_s=native, sum_ratio=bound / native,
               max_bound_s=seconds["end_to_end"][0], max_cimloop_s=seconds["end_to_end"][1],
               max_ratio=seconds["end_to_end"][0] / seconds["end_to_end"][1],
               energy_bound_pj=energy["bound"], energy_cimloop_pj=energy["native"],
               energy_ratio=energy["bound_over_native"],
               lane_within_compute=seconds[LINK][1] <= seconds[COMPUTE][1] * (1 + 1e-9),
               checks=len(entries), violations=sum(not entry["holds"] for entry in entries))
    return row, entries


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("stage")
    stage.add_argument("source", type=Path)
    stage.add_argument("stage", type=Path)
    stage.add_argument("--select", default=".*")
    score = commands.add_parser("score")
    score.add_argument("stage", type=Path)
    score.add_argument("runs", nargs="+")
    score.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "stage":
        args.stage.mkdir(parents=True, exist_ok=True)
        for source in sorted(args.source.iterdir()):
            if (source / "input.yaml").is_file() and re.search(args.select, source.name):
                report = stage_pair(source, args.stage / source.name, source.name.split("__")[1]
                                    if not source.name.startswith("colonnade") else "dpt225_conv2d")
                service = [report["service_s"][name] * 1e3 for name in SEGMENTS]
                print(source.name, "compute/link/external ms", *(f"{value:.5g}" for value in service),
                      f"energy mJ {report['energy_pj'] / 1e9:.5g}")
        return
    rows, details, unscored = [], [], []
    for folder in sorted(path for path in args.stage.iterdir() if (path / "PRE_RUN_SHA256SUMS").is_file()):
        # A finished search without a mapping leaves an empty result file.
        run = next((folder / name for name in args.runs if (folder / name / "exit_code").is_file()
                    and (folder / name / "exit_code").read_text().strip() == "0"
                    and (folder / name / "timeloop-mapper.map+stats.xml").stat().st_size), None)
        if run is None:
            unscored.append(folder.name)
            continue
        row, entries = score_pair(folder, run)
        rows.append(row)
        details.extend(dict(pair=folder.name, **entry) for entry in entries)
    args.out.mkdir(parents=True)
    write(args.out / "paired.csv", rows)
    write(args.out / "entries.csv", details)
    for row in rows:
        print(f"{row['pair']:60s} sum {row['sum_ratio']:.3f} max {row['max_ratio']:.3f} energy {row['energy_ratio']:.3f}"
              f" compute {row['compute_bound_s'] / row['compute_cimloop_s']:.3f} link {row['link_bound_s'] / row['link_cimloop_s']:.3f}"
              f" external {row['external_bound_s'] / row['external_cimloop_s']:.3f} lane<=compute {row['lane_within_compute']}"
              f" violations {row['violations']}/{row['checks']}")
    print("not scored:", unscored or "none")
    raise SystemExit(any(row["violations"] for row in rows))


if __name__ == "__main__":
    main()
