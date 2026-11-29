"""Shared helpers: paths (local vs Kaggle), seeding, IO, CUDA-synchronised timing, environment record."""
from __future__ import annotations
import gzip, json, os, platform, random, time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEED = 6304


def data_dir() -> Path:
    """Directory holding public_locked/, mqar/, kv_retrieval/, ... Override with PA4_DATA_DIR (e.g. on Kaggle)."""
    p = os.environ.get("PA4_DATA_DIR")
    return Path(p) if p else ROOT / "atml-pa4-datasets" / "data"


def work_dir() -> Path:
    """Where results/cached/checkpoints/figures are written. Override with PA4_WORK_DIR (e.g. /kaggle/working)."""
    p = os.environ.get("PA4_WORK_DIR")
    return Path(p) if p else ROOT


def wpath(*parts) -> Path:
    p = work_dir().joinpath(*parts)
    return p


def load_yaml(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def load_config(name: str) -> dict:
    cfg = load_yaml(ROOT / "configs" / "base.yaml")
    cfg.update(load_yaml(ROOT / "configs" / f"{name}.yaml"))
    return cfg


def read_jsonl(path) -> list:
    path = Path(path)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf8") as f:
        return [json.loads(l) for l in f if l.strip()]


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    try:
        import torch
        if isinstance(o, torch.Tensor):
            return o.tolist()
        if isinstance(o, torch.dtype):
            return str(o)
    except ImportError:
        pass
    raise TypeError(f"not serialisable: {type(o)}")


def seed_everything(seed: int = SEED):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cuda_sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@contextmanager
def timer(store: dict, key: str, sync: bool = True):
    """Wall-clock timer that synchronises CUDA before and after. Adds seconds to store[key]."""
    if sync:
        cuda_sync()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        if sync:
            cuda_sync()
        store[key] = store.get(key, 0.0) + time.perf_counter() - t0


def env_record() -> dict:
    import torch, transformers
    rec = dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
               cuda=torch.version.cuda, platform=platform.platform())
    try:
        import huggingface_hub
        rec["huggingface_hub"] = huggingface_hub.__version__
    except ImportError:
        pass
    if torch.cuda.is_available():
        rec["device"] = torch.cuda.get_device_name(0)
        rec["device_total_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
    return rec
