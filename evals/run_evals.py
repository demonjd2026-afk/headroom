"""Headroom evals. Every number the app or README states about the model comes from this file.

  E1  Exhaustive correctness: greedy decoding on all 10^6 possible inputs (no sampling, no test split).
  E2  Implementation parity: torch (float32) vs the independent NumPy float64 reference.
  E3  Additivity: residual stream == embeddings + sum(head outputs) + sum(MLP outputs), exactly,
      so zero-ablating one head removes one additive term (Elhage et al. 2021; Michel et al. 2019).
  E4  Single-head ablation: greedy accuracy with each head removed, on a fixed 100k sample.
  E5  Gradient head importance (Michel et al. 2019) vs measured ablation damage (rank correlation).
  E6  Faithfulness of attention as an attribution (ERASER comprehensiveness / sufficiency,
      DeYoung et al. 2020), against a random-position baseline. This decides what the app is
      allowed to *say* about the light beams (Jain & Wallace 2019; Wiegreffe & Pinter 2019).

  E7  Headroom: greedy accuracy for every one of the 2^8 ways to remove heads, on a fixed 20k sample.
      Sets the thresholds of the two in-app challenges.

  E8  Which head finds which answer: how often each head's most-attended position holds the digit
      the model is about to write, per output slot, against chance.

Run:  python evals/run_evals.py        -> evals/results.json
"""
from __future__ import annotations

import itertools
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "evals"))
from headroom_model import (N_DIGITS, N_HEADS, N_LAYERS, OUT_POSITIONS, SEP, SEQ, VOCAB,  # noqa: E402
                            _ln, make_batch, numpy_forward)
from load import load_torch  # noqa: E402

torch.set_num_threads(2)
model, W, MAN = load_torch()
R: dict = {"weights_sha256": MAN["sha256"]}


@torch.no_grad()
def greedy(x_digits: torch.Tensor, head_mask=None, bs=50_000) -> torch.Tensor:
    """x_digits [N,6] -> predicted y [N,6], feeding the model its own outputs."""
    outs = []
    for i in range(0, len(x_digits), bs):
        x = x_digits[i:i + bs]
        seq = torch.full((len(x), SEQ), 0, dtype=torch.long)
        seq[:, :N_DIGITS] = x
        seq[:, N_DIGITS] = SEP
        ys = []
        for step in range(N_DIGITS):
            t = N_DIGITS + step
            nxt = model(seq[:, :t + 1], head_mask)[:, t].argmax(-1)
            ys.append(nxt)
            if t + 1 < SEQ:
                seq[:, t + 1] = nxt
        outs.append(torch.stack(ys, 1))
    return torch.cat(outs)


# ---- E1 -------------------------------------------------------------------------------------
all_x = torch.tensor(list(itertools.product(range(10), repeat=N_DIGITS)), dtype=torch.long)
pred = greedy(all_x)
truth = all_x.sort(1).values
seq_ok = (pred == truth).all(1)
R["E1_exhaustive"] = {"inputs": len(all_x), "sequences_correct": int(seq_ok.sum()),
                      "sequence_accuracy": float(seq_ok.float().mean()),
                      "token_accuracy": float((pred == truth).float().mean())}
print("E1", R["E1_exhaustive"], flush=True)

# ---- E2 / E3 ----------------------------------------------------------------------------------
rng = np.random.default_rng(7)
seqs = make_batch(rng, 200)[:, :SEQ]
with torch.no_grad():
    tl = model(torch.from_numpy(seqs)).numpy().astype(np.float64)
errs, add_errs, abl_errs = [], [], []
for i in range(200):
    logits, attns, head_outs = numpy_forward(W, seqs[i])
    errs.append(np.abs(logits - tl[i]).max())
    # E3: rebuild the pre-final-LN residual as a sum of parts, then compare logits.
    x = W["tok"][seqs[i]] + W["pos"][:SEQ]
    parts = x.copy()
    for l in range(N_LAYERS):
        x = x + head_outs[l].sum(0)
        parts = parts + sum(head_outs[l][h] for h in range(N_HEADS))
        h2 = _ln(x, W[f"b{l}.ln2_g"], W[f"b{l}.ln2_b"])
        mlp = np.maximum(h2 @ W[f"b{l}.W1"] + W[f"b{l}.b1"], 0) @ W[f"b{l}.W2"] + W[f"b{l}.b2"]
        x = x + mlp
        parts = parts + mlp
    add_errs.append(np.abs(_ln(parts, W["lnf_g"], W["lnf_b"]) @ W["Wu"] - logits).max())
    # masking a head in NumPy must equal masking it in torch
    l, h = i % N_LAYERS, i % N_HEADS
    hm = np.ones((N_LAYERS, N_HEADS)); hm[l, h] = 0
    with torch.no_grad():
        ta = model(torch.from_numpy(seqs[i:i + 1]), torch.tensor(hm, dtype=torch.float32))[0].numpy()
    abl_errs.append(np.abs(numpy_forward(W, seqs[i], hm)[0] - ta).max())
R["E2_parity"] = {"n": 200, "max_abs_logit_err_torch_vs_numpy": float(max(errs)),
                  "max_abs_logit_err_ablated": float(max(abl_errs))}
R["E3_additivity"] = {"n": 200, "max_abs_logit_err_sum_of_parts": float(max(add_errs))}
print("E2", R["E2_parity"], "E3", R["E3_additivity"], flush=True)

# ---- E4 -----------------------------------------------------------------------------------------
idx = torch.from_numpy(np.random.default_rng(11).choice(len(all_x), 100_000, replace=False))
sx, st = all_x[idx], truth[idx]
abl = []
for l in range(N_LAYERS):
    for h in range(N_HEADS):
        hm = torch.ones(N_LAYERS, N_HEADS); hm[l, h] = 0
        p = greedy(sx, hm)
        abl.append({"layer": l, "head": h,
                    "sequence_accuracy": float((p == st).all(1).float().mean()),
                    "token_accuracy": float((p == st).float().mean()),
                    "token_accuracy_by_output_slot": [float(v) for v in (p == st).float().mean(0)]})
        print("E4", abl[-1], flush=True)
R["E4_single_head_ablation"] = {"sample": 100_000, "baseline_sequence_accuracy": float((greedy(sx) == st).all(1).float().mean()),
                                "heads": abl}

# ---- E5 -----------------------------------------------------------------------------------------
full = torch.from_numpy(make_batch(np.random.default_rng(13), 20_000))
mask = torch.ones(N_LAYERS, N_HEADS, requires_grad=True)
imp = torch.zeros(N_LAYERS, N_HEADS)
for i in range(0, len(full), 500):  # expected |dL/dmask| over examples, in minibatches of 1 ex each is costly;
    b = full[i:i + 500]              # we use per-minibatch gradients (a coarser estimate; the README says so)
    loss = F.cross_entropy(model(b[:, :SEQ], mask)[:, OUT_POSITIONS].reshape(-1, VOCAB), b[:, 7:13].reshape(-1))
    g, = torch.autograd.grad(loss, mask)
    imp += g.abs()
imp = (imp / (len(full) / 500)).flatten().numpy()
damage = np.array([1 - a["token_accuracy"] for a in abl])


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


R["E5_gradient_importance"] = {"importance": [float(v) for v in imp], "ablation_damage": [float(v) for v in damage],
                               "spearman": spearman(imp, damage),
                               "note": "8 heads only; gradients taken per 500-example minibatch"}
print("E5", R["E5_gradient_importance"], flush=True)

# ---- E6 -----------------------------------------------------------------------------------------
N6 = 20_000
b = torch.from_numpy(make_batch(np.random.default_rng(17), N6))[:, :SEQ]
with torch.no_grad():
    logits, attns = model(b, return_attn=True)
probs = logits.softmax(-1)
g6 = torch.Generator().manual_seed(19)
e6 = {}
for scorer in ["last_layer_mean_attention", "all_layers_mean_attention", "random"]:
    comp, suff = {k: [] for k in (1, 2, 3)}, {k: [] for k in (1, 2, 3)}
    for t in OUT_POSITIONS:
        j = probs[:, t].argmax(-1)
        p0 = probs[torch.arange(N6), t, j]
        if scorer == "random":
            score = torch.rand(N6, SEQ, generator=g6)
        elif scorer == "last_layer_mean_attention":
            score = attns[-1][:, :, t, :].mean(1).clone()
        else:
            score = torch.stack([a[:, :, t, :].mean(1) for a in attns]).mean(0).clone()
        score[:, t:] = -1.0  # candidates are strictly earlier positions (self is always visible)
        order = score.argsort(-1, descending=True)
        for k in (1, 2, 3):
            top = torch.zeros(N6, SEQ, dtype=torch.bool).scatter_(1, order[:, :k], True)
            with torch.no_grad():
                p_removed = model(b, key_visible=~top)[:, t].softmax(-1)[torch.arange(N6), j]
                p_only = model(b, key_visible=top)[:, t].softmax(-1)[torch.arange(N6), j]
            comp[k].append(p0 - p_removed)
            suff[k].append(p0 - p_only)
    e6[scorer] = {
        "comprehensiveness": {str(k): float(torch.cat(v).mean()) for k, v in comp.items()},
        "sufficiency": {str(k): float(torch.cat(v).mean()) for k, v in suff.items()},
        "aopc_comprehensiveness": float(torch.cat([torch.cat(v) for v in comp.values()]).mean()),
        "aopc_sufficiency": float(torch.cat([torch.cat(v) for v in suff.values()]).mean()),
    }
    print("E6", scorer, e6[scorer], flush=True)
e6["method"] = ("Rationale = top-k earlier positions by score at each output position. Removal hides those positions "
                "as attention sources in every layer; sufficiency hides all other earlier positions. "
                "Higher comprehensiveness and lower sufficiency = more faithful. k in {1,2,3}; n=20000 x 6 positions.")
R["E6_attention_faithfulness"] = e6

# ---- E7 -------------------------------------------------------------------------------------
# Every one of the 2^8 ways to remove heads, measured: how many heads can this model lose?
rng7 = np.random.default_rng(7)
x7 = torch.tensor(rng7.integers(0, 10, size=(20_000, N_DIGITS)), dtype=torch.long)
t7 = x7.sort(1).values
acc7 = []
for bits in range(2 ** (N_LAYERS * N_HEADS)):
    m = torch.tensor([[(bits >> (l * N_HEADS + h)) & 1 for h in range(N_HEADS)] for l in range(N_LAYERS)], dtype=torch.float32)
    acc7.append(float((greedy(x7, m) == t7).all(1).float().mean()))
best = {}
for removed in range(N_LAYERS * N_HEADS + 1):
    cands = [b for b in range(len(acc7)) if bin(b).count("1") == N_LAYERS * N_HEADS - removed]
    b = max(cands, key=lambda c: acc7[c])
    best[str(removed)] = {"mask_bits": b, "accuracy": acc7[b]}
R["E7_all_head_subsets"] = {
    "n": len(x7), "accuracy_by_mask_bits": acc7, "best_by_heads_removed": best,
    "max_removed_at_90pct": max(int(k) for k, v in best.items() if v["accuracy"] >= 0.9),
    "method": "Bit (layer*4+head) of mask_bits is 1 when that head is kept. Greedy accuracy on 20,000 fixed random inputs for all 256 masks.",
}
print("E7", {k: (format(v["mask_bits"], "08b"), round(v["accuracy"], 4)) for k, v in best.items()}, R["E7_all_head_subsets"]["max_removed_at_90pct"], flush=True)

# ---- E8 -------------------------------------------------------------------------------------
from head_roles import e8  # noqa: E402  (evals/head_roles.py; it can also be run alone to refresh only E8)

R["E8_which_head_finds_which_answer"] = e8(model)
print("E8", [[round(v, 2) for v in r] for r in R["E8_which_head_finds_which_answer"]["finds_answer"]], flush=True)

(ROOT / "evals" / "results.json").write_text(json.dumps(R, indent=1))
print("wrote evals/results.json")
