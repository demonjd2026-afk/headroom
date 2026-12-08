"""Train the sorting transformer deterministically and export weights + provenance.

Run:  python model/train.py            (about a minute or two on 2 CPU cores)
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F

from headroom_model import (HeadroomLM, OUT_POSITIONS, SEQ, make_batch, numpy_forward, state_to_numpy,
                            D_MODEL, N_HEADS, D_HEAD, D_MLP, N_LAYERS, VOCAB, SEP)

SEED = 20261208
STEPS = 6000
BATCH = 512
OUT = pathlib.Path(__file__).resolve().parent / "artifacts"


def main():
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rng = np.random.default_rng(SEED)
    model = HeadroomLM()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=STEPS, pct_start=0.1)
    t0 = time.time()
    for step in range(1, STEPS + 1):
        seq = torch.from_numpy(make_batch(rng, BATCH))
        logits = model(seq[:, :SEQ])
        tgt = seq[:, 1:SEQ + 1]
        loss = F.cross_entropy(logits[:, OUT_POSITIONS].reshape(-1, VOCAB), tgt[:, OUT_POSITIONS].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0:
            print(f"step {step:5d} loss {loss.item():.4f}  {time.time() - t0:.0f}s", flush=True)

    # ---- export: one flat little-endian float32 blob + a manifest -------------------------------
    w = state_to_numpy(model)
    names = list(w.keys())
    blob = b"".join(w[n].astype("<f4").tobytes() for n in names)
    (OUT / "headroom.weights").write_bytes(blob)
    manifest = {
        "format": "headroom-weights-v1",
        "dtype": "float32-le",
        "seed": SEED,
        "steps": STEPS,
        "batch": BATCH,
        "config": dict(n_digits=6, sep=SEP, vocab=VOCAB, seq=SEQ, d_model=D_MODEL, n_heads=N_HEADS,
                       d_head=D_HEAD, d_mlp=D_MLP, n_layers=N_LAYERS, ln_eps=1e-5),
        "tensors": [],
        "sha256": hashlib.sha256(blob).hexdigest(),
        "bytes": len(blob),
    }
    off = 0
    for n in names:
        shp = list(w[n].shape)
        cnt = int(np.prod(shp))
        manifest["tensors"].append({"name": n, "shape": shp, "offset": off, "count": cnt})
        off += cnt
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("exported", len(blob), "bytes, sha256", manifest["sha256"][:16])

    # ---- parity: torch vs the independent NumPy reference (must agree before we trust either) --
    model.eval()
    seq = torch.from_numpy(make_batch(np.random.default_rng(1), 64))[:, :SEQ]
    with torch.no_grad():
        ref = model(seq).numpy().astype(np.float64)
    err = max(np.abs(numpy_forward(w, seq[i].numpy())[0] - ref[i]).max() for i in range(64))
    print("max |torch - numpy_f64 reference| on logits:", err)
    assert err < 1e-3, "reference implementation disagrees with torch"


if __name__ == "__main__":
    main()
