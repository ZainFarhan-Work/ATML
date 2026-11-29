"""Zip what Kaggle needs (no git clone possible): code + configs + the small locked data files. Output: kaggle/bundle/pa4_code.zip
    python scripts/make_kaggle_bundle.py [--tasks task1 task2 task3]
On Kaggle: upload the zip as a Dataset, then in a notebook:
    !unzip -q /kaggle/input/<dataset>/pa4_code.zip -d /kaggle/working/PA4   (or wherever it mounts)
    import os; os.environ['PA4_DATA_DIR']='/kaggle/working/PA4/data'; os.environ['PA4_WORK_DIR']='/kaggle/working/out'
    !cd /kaggle/working/PA4 && pip install -q transformers==4.57.1 huggingface_hub==0.36.2 && python -m task1_compression.run --stage all
Task 3 (needs Kaggle Internet ON + GPU T4/P100 to download the two Qwen models):
    !cd /kaggle/working/PA4 && python -m task3_speculative.run --stage all   # resumable; rerun after a session cut
    !cd /kaggle/working/PA4 && python scripts/pack_outputs.py --work /kaggle/working/out --name task3
Download /kaggle/working/out/results (and figures) afterwards into kaggle/import_from_kaggle/ and copy into results/.
"""
import argparse, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "atml-pa4-datasets" / "data"
CODE = {"task1": ["task1_compression"], "task2": ["task2_attention"], "task3": ["task3_speculative"]}

ap = argparse.ArgumentParser(); ap.add_argument("--tasks", nargs="+", default=["task1"]); a = ap.parse_args()
out = ROOT / "kaggle" / "bundle" / "pa4_code.zip"
out.parent.mkdir(parents=True, exist_ok=True)
dirs = ["common", "configs", "scripts"] + [d for t in a.tasks for d in CODE[t]]
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for d in dirs:
        for f in (ROOT / d).rglob("*"):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
                z.write(f, f.relative_to(ROOT))
    data_sub = {"task1": ["public_locked", "public_manifests"], "task2": ["mqar", "kv_retrieval"], "task3": ["short_form", "public_locked", "public_manifests"]}
    for t in a.tasks:
        for sub in data_sub[t]:
            for f in (DATA / sub).rglob("*") if (DATA / sub).exists() else []:
                if f.is_file():
                    z.write(f, Path("data") / f.relative_to(DATA))
print(f"wrote {out} ({out.stat().st_size/1e6:.1f} MB)")
