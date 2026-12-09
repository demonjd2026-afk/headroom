"""E8. Which head finds which answer?

For each head and each output slot: how often the position the head attends to most is an input digit
equal to the digit the model is about to write, on the intact model, against chance.

run_evals.py calls e8(). Running this file alone refreshes only E8 in evals/results.json:
    python evals/head_roles.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
from headroom_model import N_DIGITS, N_HEADS, N_LAYERS, SEP  # noqa: E402


def e8(model) -> dict:
    rng = np.random.default_rng(8)
    x = torch.tensor(rng.integers(0, 10, size=(20_000, N_DIGITS)), dtype=torch.long)
    y = x.sort(1).values
    seq = torch.cat([x, torch.full((len(x), 1), SEP), y[:, :-1]], 1)
    with torch.no_grad():
        _, attn = model(seq, None, return_attn=True)
    finds = []
    for layer in range(N_LAYERS):
        for head in range(N_HEADS):
            row = []
            for slot in range(N_DIGITS):
                q = N_DIGITS + slot
                top = attn[layer][:, head, q, :q + 1].argmax(-1)
                tok = seq.gather(1, top[:, None])[:, 0]
                row.append(float(((tok == y[:, slot]) & (top < N_DIGITS)).float().mean()))
            finds.append(row)
    # chance: the share of input positions that hold the digit about to be written (exact, on this sample)
    chance = [float((x == y[:, s:s + 1]).float().mean()) for s in range(N_DIGITS)]
    return {
        "n": len(x), "finds_answer": finds, "chance": chance,
        "method": "finds_answer[layer*4+head][slot] = share of inputs where the head's most-attended position, when "
                  "the model writes that slot, is an input digit equal to the digit written. chance[slot] = share of "
                  "input positions holding that digit. Intact model, 20,000 fixed random inputs.",
    }


if __name__ == "__main__":
    from load import load_torch
    model, _, manifest = load_torch()
    path = ROOT / "evals" / "results.json"
    results = json.loads(path.read_text())
    assert results["weights_sha256"] == manifest["sha256"], "results.json was produced with different weights"
    results["E8_which_head_finds_which_answer"] = e8(model)
    path.write_text(json.dumps(results, indent=1))
    for i, row in enumerate(results["E8_which_head_finds_which_answer"]["finds_answer"]):
        print(f"L{i // N_HEADS + 1} head {i % N_HEADS + 1}", [round(v, 2) for v in row])
    print("chance", [round(v, 2) for v in results["E8_which_head_finds_which_answer"]["chance"]])
