"""Phi-1.5 decode: one query token, 1,024 attended positions, K and V already stored in the macros.

CiMLoop has no decode workload. Its Phi-1.5 decoder layer has six operators at 1,024 output positions (P). Decode runs
the same operators with P = 1. Run as a script to write their CCABs.
"""

import json
from pathlib import Path

CCAB = Path(__file__).resolve().parents[1] / "data/ccab"
LAYERS = 24
TOTAL = "phi_decode"  # all six operators in all decoder layers, one after another
# CiMLoop layer, archived pair with the same input encoding, and sizes. Softmax outputs are non-negative, as in FC6.
OPERATORS = {
    "phi_decode_qkv": ("msft_phi_1_5/024", "phi_144_gemm", dict(C=2048, M=6144, G=1)),
    "phi_decode_query_key": ("msft_phi_1_5/025", "phi_144_gemm", dict(C=64, M=1024, G=32)),
    "phi_decode_attention_value": ("msft_phi_1_5/026", "vgg16_13_fc6", dict(C=1024, M=64, G=32)),
    "phi_decode_projection": ("msft_phi_1_5/027", "phi_144_gemm", dict(C=2048, M=2048, G=1)),
    "phi_decode_fc1": ("msft_phi_1_5/028", "phi_144_gemm", dict(C=2048, M=8192, G=1)),
    "phi_decode_fc2": ("msft_phi_1_5/029", "phi_144_gemm", dict(C=8192, M=2048, G=1)),
}


def ccab(name):
    """With one output position, one step reads every input once and writes every output once, at any legal capacity."""
    size = OPERATORS[name][2]
    weights, inputs, outputs = size["C"] * size["M"] * size["G"], 2 * size["C"] * size["G"], size["M"] * size["G"]
    return dict(
        workload=name, workload_class="attention_bmm" if size["G"] > 1 else "gemm", instance=dict(P=1, **size),
        resident_weight_bytes=weights, precision_bits=dict(Weights=8, Inputs=8, Outputs=4),
        capacity_includes_weights=True, traffic_excludes_weights=True, coverage="Closed form for one output position",
        coordinates=["capacity_half_bytes", "input_half_bytes", "output_half_bytes"],
        frontier=[[2 * weights + inputs + outputs, inputs, outputs]])


if __name__ == "__main__":
    for name in OPERATORS:
        (CCAB / f"{name}.json").write_text(json.dumps(ccab(name), indent=2) + "\n")
