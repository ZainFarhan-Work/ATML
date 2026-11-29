"""Pack Kaggle outputs for manual download: results + figures + (optionally) LoRA adapters; merged FP16 checkpoints and big caches are excluded.
    python scripts/pack_outputs.py --work /kaggle/working/out --name task3 [--with-banks-only]
-> <work>/../pa4_<name>_results.zip ; unzip into PA 4/ (it contains results/..., figures/..., checkpoints/task3/<run>/adapter.pt)"""
import argparse, zipfile
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--work", default="out"); ap.add_argument("--name", default="task3"); a = ap.parse_args()
w = Path(a.work); out = w.parent / f"pa4_{a.name}_results.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for sub in ("results", "figures"):
        for f in (w / sub).rglob("*") if (w / sub).exists() else []:
            if f.is_file(): z.write(f, f.relative_to(w))
    for f in (w / "checkpoints").rglob("adapter.pt") if (w / "checkpoints").exists() else []:
        z.write(f, f.relative_to(w))
print(f"wrote {out} ({out.stat().st_size/1e6:.1f} MB)")
