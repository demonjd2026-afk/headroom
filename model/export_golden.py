"""Write golden vectors for the Kotlin tests from the float64 NumPy reference and the torch model."""
import itertools, pathlib, sys
import numpy as np, torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from headroom_model import make_batch, numpy_forward, N_LAYERS, N_HEADS, N_DIGITS, SEP, SEQ
from load import load_torch

model, W, _ = load_torch()
out = pathlib.Path(__file__).resolve().parents[1] / "core/src/test/resources"
rng = np.random.default_rng(101)

def fmt(a): return " ".join(f"{v:.9g}" for v in np.asarray(a, dtype=np.float64).ravel())

# forward.txt: tokens | mask | logits | attention
lines = []
for i, seq in enumerate(make_batch(rng, 24)[:, :SEQ]):
    mask = np.ones((N_LAYERS, N_HEADS))
    if i >= 8: mask[rng.integers(N_LAYERS), rng.integers(N_HEADS)] = 0
    if i >= 16: mask[rng.integers(N_LAYERS), rng.integers(N_HEADS)] = 0
    T = SEQ if i % 3 else int(rng.integers(7, SEQ))
    logits, attn, _ = numpy_forward(W, seq[:T], mask)
    lines.append("|".join([" ".join(map(str, seq[:T])), " ".join(str(int(m)) for m in mask.ravel()), fmt(logits), fmt(np.stack(attn))]))
(out / "forward.txt").write_text("\n".join(lines) + "\n")

# greedy.txt: digits | mask | outputs   (torch greedy decode, the same procedure the evals use)
@torch.no_grad()
def greedy(d, mask):
    seq = torch.zeros(1, SEQ, dtype=torch.long); seq[0, :N_DIGITS] = torch.tensor(d); seq[0, N_DIGITS] = SEP
    ys = []
    for s in range(N_DIGITS):
        t = N_DIGITS + s
        n = int(model(seq[:, :t + 1], torch.tensor(mask, dtype=torch.float32))[0, t].argmax())
        ys.append(n)
        if t + 1 < SEQ: seq[0, t + 1] = n
    return ys
lines = []
for i in range(400):
    d = rng.integers(0, 10, N_DIGITS).tolist()
    mask = np.ones((N_LAYERS, N_HEADS))
    for _ in range(i % 4): mask[rng.integers(N_LAYERS), rng.integers(N_HEADS)] = 0
    lines.append("|".join([" ".join(map(str, d)), " ".join(str(int(m)) for m in mask.ravel()), " ".join(map(str, greedy(d, mask)))]))
(out / "greedy.txt").write_text("\n".join(lines) + "\n")
print("golden written")
