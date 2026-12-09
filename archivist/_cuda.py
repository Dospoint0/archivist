"""Preload the CUDA 12 runtime libraries shipped as pip wheels (P-127).

The llama-cpp-python cu124 wheel links against ``libcudart.so.12`` and
``libcublas.so.12``; this machine's system CUDA is 13, so the CUDA 12 libraries
come from the ``nvidia-cuda-runtime-cu12`` and ``nvidia-cublas-cu12`` wheels.
Loading them with ``RTLD_GLOBAL`` before ``llama_cpp`` is imported lets the
dynamic loader resolve its dependencies. Loading a shared library does not
initialise a GPU context or load a model.
"""

from __future__ import annotations

import ctypes
import importlib.util
import threading
from pathlib import Path

__all__ = ["preload_cuda12"]

_LIBRARIES = (
    ("nvidia.cuda_runtime", "libcudart.so.12"),
    ("nvidia.cublas", "libcublasLt.so.12"),
    ("nvidia.cublas", "libcublas.so.12"),
)
_LOCK = threading.Lock()
_LOADED: dict[str, ctypes.CDLL] = {}


def _package_dir(name: str) -> Path | None:
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations)))


def preload_cuda12() -> tuple[str, ...]:
    """Load the CUDA 12 libraries that are installed; return their paths.

    A no-op for packages or files that are absent, and idempotent.
    """
    with _LOCK:
        for package, filename in _LIBRARIES:
            if filename in _LOADED:
                continue
            folder = _package_dir(package)
            if folder is None:
                continue
            path = folder / "lib" / filename
            if not path.is_file():
                continue
            _LOADED[filename] = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
        return tuple(lib._name for lib in _LOADED.values())
