"""Load exported weights back into a torch model (verifies the manifest hash)."""
import hashlib, json, pathlib
import numpy as np, torch
from headroom_model import HeadroomLM

ART = pathlib.Path(__file__).resolve().parent / "artifacts"

def load_numpy():
    man = json.loads((ART / "manifest.json").read_text())
    blob = (ART / "headroom.weights").read_bytes()
    assert hashlib.sha256(blob).hexdigest() == man["sha256"], "weights hash mismatch"
    flat = np.frombuffer(blob, dtype="<f4")
    return {t["name"]: flat[t["offset"]:t["offset"] + t["count"]].reshape(t["shape"]).astype(np.float64)
            for t in man["tensors"]}, man

def load_torch():
    w, man = load_numpy()
    m = HeadroomLM()
    with torch.no_grad():
        for k, v in w.items():
            t = torch.tensor(v, dtype=torch.float32)
            if k.startswith("b"):
                l, n = k[1:].split(".")
                getattr(m.blocks[int(l)], n).copy_(t)
            else:
                getattr(m, k).copy_(t)
    return m.eval(), w, man
