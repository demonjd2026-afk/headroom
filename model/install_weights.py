"""Copy the trained weights and their hash into the Kotlin core's resources. Run after train.py."""
import json, pathlib, shutil
root = pathlib.Path(__file__).resolve().parents[1]
art, res = root / "model/artifacts", root / "core/src/main/resources/headroom"
res.mkdir(parents=True, exist_ok=True)
shutil.copyfile(art / "headroom.weights", res / "headroom.weights")
(res / "headroom.weights.sha256").write_text(json.loads((art / "manifest.json").read_text())["sha256"] + "\n")
print("installed", (res / "headroom.weights").stat().st_size, "bytes")
