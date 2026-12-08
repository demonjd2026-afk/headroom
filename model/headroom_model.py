"""Headroom's tiny transformer: definition, data, and an independent float64 NumPy reference.

Task: sort six digits. Sequence layout (13 tokens):  x1..x6 SEP y1..y6   where y = sorted(x).
The model reads the first 12 tokens and, teacher-forced, predicts tokens 7..12 at positions 6..11.

Design choices that matter for interpretability (Elhage et al., 2021):
  * no biases on Q/K/V/O, so each head's output is a pure additive term in the residual stream
  * per-head output matrices, so zero-ablating one head (Michel et al., 2019) is exact
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_DIGITS = 6
SEP = 10
VOCAB = 11
SEQ = 2 * N_DIGITS  # 12 model inputs (the 13th token is only ever a target)
D_MODEL = 32
N_HEADS = 4
D_HEAD = 8
D_MLP = 64
N_LAYERS = 2
LN_EPS = 1e-5
OUT_POSITIONS = list(range(N_DIGITS, 2 * N_DIGITS))  # positions 6..11 predict y1..y6


def make_batch(rng: np.random.Generator, n: int) -> np.ndarray:
    """n sequences of 13 tokens: digits (drawn with replacement), SEP, sorted digits."""
    x = rng.integers(0, 10, size=(n, N_DIGITS))
    y = np.sort(x, axis=1)
    sep = np.full((n, 1), SEP)
    return np.concatenate([x, sep, y], axis=1).astype(np.int64)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1_g = nn.Parameter(torch.ones(D_MODEL))
        self.ln1_b = nn.Parameter(torch.zeros(D_MODEL))
        self.ln2_g = nn.Parameter(torch.ones(D_MODEL))
        self.ln2_b = nn.Parameter(torch.zeros(D_MODEL))
        s = D_MODEL ** -0.5
        self.Wq = nn.Parameter(torch.randn(N_HEADS, D_MODEL, D_HEAD) * s)
        self.Wk = nn.Parameter(torch.randn(N_HEADS, D_MODEL, D_HEAD) * s)
        self.Wv = nn.Parameter(torch.randn(N_HEADS, D_MODEL, D_HEAD) * s)
        self.Wo = nn.Parameter(torch.randn(N_HEADS, D_HEAD, D_MODEL) * (D_HEAD ** -0.5) / np.sqrt(2))
        self.W1 = nn.Parameter(torch.randn(D_MODEL, D_MLP) * s)
        self.b1 = nn.Parameter(torch.zeros(D_MLP))
        self.W2 = nn.Parameter(torch.randn(D_MLP, D_MODEL) * (D_MLP ** -0.5) / np.sqrt(2))
        self.b2 = nn.Parameter(torch.zeros(D_MODEL))

    def forward(self, x, head_mask=None, return_attn=False, key_visible=None):
        # x: [B, T, D]; head_mask: [H] of 1.0 (keep) / 0.0 (ablate) or None
        # key_visible: [B, T] bool or None. False hides that position as an attention *source*
        # for every other position (a position can always attend to itself). Used only by evals.
        h = F.layer_norm(x, (D_MODEL,), self.ln1_g, self.ln1_b, LN_EPS)
        q = torch.einsum("btd,hde->bhte", h, self.Wq)
        k = torch.einsum("btd,hde->bhte", h, self.Wk)
        v = torch.einsum("btd,hde->bhte", h, self.Wv)
        scores = torch.einsum("bhte,bhse->bhts", q, k) / (D_HEAD ** 0.5)
        T = x.shape[1]
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        allowed = causal.view(1, 1, T, T)
        if key_visible is not None:
            eye = torch.eye(T, dtype=torch.bool, device=x.device)
            allowed = allowed & (key_visible.view(-1, 1, 1, T) | eye.view(1, 1, T, T))
        scores = scores.masked_fill(~allowed, float("-inf"))
        attn = scores.softmax(-1)
        z = torch.einsum("bhts,bhse->bhte", attn, v)
        head_out = torch.einsum("bhte,hed->bhtd", z, self.Wo)  # [B,H,T,D]
        if head_mask is not None:
            head_out = head_out * head_mask.view(1, -1, 1, 1)
        x = x + head_out.sum(1)
        h2 = F.layer_norm(x, (D_MODEL,), self.ln2_g, self.ln2_b, LN_EPS)
        x = x + F.relu(h2 @ self.W1 + self.b1) @ self.W2 + self.b2
        return (x, attn) if return_attn else x


class HeadroomLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Parameter(torch.randn(VOCAB, D_MODEL) * 0.1)
        self.pos = nn.Parameter(torch.randn(SEQ, D_MODEL) * 0.1)
        self.blocks = nn.ModuleList([Block() for _ in range(N_LAYERS)])
        self.lnf_g = nn.Parameter(torch.ones(D_MODEL))
        self.lnf_b = nn.Parameter(torch.zeros(D_MODEL))
        self.Wu = nn.Parameter(torch.randn(D_MODEL, VOCAB) * (D_MODEL ** -0.5))

    def forward(self, tokens, head_mask=None, return_attn=False, key_visible=None):
        # head_mask: [L, H] or None
        x = self.tok[tokens] + self.pos[: tokens.shape[1]]
        attns = []
        for li, blk in enumerate(self.blocks):
            m = None if head_mask is None else head_mask[li]
            if return_attn:
                x, a = blk(x, m, True, key_visible)
                attns.append(a)
            else:
                x = blk(x, m, key_visible=key_visible)
        x = F.layer_norm(x, (D_MODEL,), self.lnf_g, self.lnf_b, LN_EPS)
        logits = x @ self.Wu
        return (logits, attns) if return_attn else logits


# ---------------------------------------------------------------------------------------------
# Independent float64 NumPy reference (this is what the Kotlin port is tested against).
# ---------------------------------------------------------------------------------------------
def _ln(x, g, b):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + LN_EPS) * g + b


def _softmax(s):
    s = s - s.max(-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(-1, keepdims=True)


def numpy_forward(w: dict, tokens: np.ndarray, head_mask: np.ndarray | None = None):
    """tokens: [T] ints. Returns logits [T,V], attn list[L] of [H,T,T], head_out list[L] of [H,T,D]."""
    T = len(tokens)
    x = w["tok"][tokens] + w["pos"][:T]
    attns, head_outs = [], []
    causal = np.tril(np.ones((T, T), dtype=bool))
    for l in range(N_LAYERS):
        p = lambda n: w[f"b{l}.{n}"]
        h = _ln(x, p("ln1_g"), p("ln1_b"))
        q = np.einsum("td,hde->hte", h, p("Wq"))
        k = np.einsum("td,hde->hte", h, p("Wk"))
        v = np.einsum("td,hde->hte", h, p("Wv"))
        s = np.einsum("hte,hse->hts", q, k) / np.sqrt(D_HEAD)
        s = np.where(causal[None], s, -np.inf)
        a = _softmax(s)
        z = np.einsum("hts,hse->hte", a, v)
        ho = np.einsum("hte,hed->htd", z, p("Wo"))
        if head_mask is not None:
            ho = ho * head_mask[l][:, None, None]
        x = x + ho.sum(0)
        h2 = _ln(x, p("ln2_g"), p("ln2_b"))
        x = x + np.maximum(h2 @ p("W1") + p("b1"), 0.0) @ p("W2") + p("b2")
        attns.append(a)
        head_outs.append(ho)
    x = _ln(x, w["lnf_g"], w["lnf_b"])
    return x @ w["Wu"], attns, head_outs


def state_to_numpy(model: HeadroomLM) -> dict:
    sd = {"tok": model.tok, "pos": model.pos, "lnf_g": model.lnf_g, "lnf_b": model.lnf_b, "Wu": model.Wu}
    for l, blk in enumerate(model.blocks):
        for n in ["ln1_g", "ln1_b", "ln2_g", "ln2_b", "Wq", "Wk", "Wv", "Wo", "W1", "b1", "W2", "b2"]:
            sd[f"b{l}.{n}"] = getattr(blk, n)
    return {k: v.detach().cpu().numpy().astype(np.float32).astype(np.float64) for k, v in sd.items()}
