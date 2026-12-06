"""Windows DLL & deterministic threading bootstrap for Project 23 (SUSS Effector Atlas)."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data_raw"
DATA_CURATED = PROJECT_ROOT / "data_curated"
PROTOCOL_DIR = PROJECT_ROOT / "protocol"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
MANUSCRIPT_DIR = PROJECT_ROOT / "manuscript"


def bootstrap_env() -> None:
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

    env_root = Path(sys.executable).resolve().parent
    dll_dirs = [
        env_root / "Library" / "bin",
        env_root / "Library" / "mingw-w64" / "bin",
        env_root / "DLLs",
    ]
    current_path = os.environ.get("PATH", "")
    prepend = []
    for d in dll_dirs:
        if d.is_dir():
            s = str(d)
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(s)
                except OSError:
                    pass
            if s not in current_path:
                prepend.append(s)
    if prepend:
        os.environ["PATH"] = os.pathsep.join(prepend) + os.pathsep + current_path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


bootstrap_env()
