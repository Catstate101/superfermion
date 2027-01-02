"""Lazy compilation and loading of the WarpQ CUDA extension.

The extension (``warpq_master_v2_ext``) is compiled on first use from the
verbatim master sources in :mod:`superfermion.warpq_gpu._cuda_source` with
``torch.utils.cpp_extension.load_inline``.  The exact same name, sources and
flags were used in the verified run-2 T4 audit; the first build takes about a
minute on a Tesla T4 and is afterwards reused from the torch extensions cache
(typically ``~/.cache/torch_extensions``).

Building requires a CUDA build of PyTorch, the NVIDIA CUDA toolkit (``nvcc``)
and ``ninja``.  Importing this module requires none of them.
"""

from __future__ import annotations

import threading
from typing import Any

from ._cuda_source import (
    CPP_DECL,
    CUDA_SRC,
    LOAD_INLINE_FUNCTIONS,
    LOAD_INLINE_NAME,
)

__all__ = ["is_available", "load_extension", "status"]

_LOCK = threading.Lock()
_EXTENSION: Any = None

_INSTALL_HINT = (
    "A CUDA build of PyTorch (torch>=2.0), the CUDA toolkit (nvcc) and ninja are "
    "required. On Colab select a GPU runtime; locally install a CUDA torch wheel "
    "from https://pytorch.org/get-started/locally/, the CUDA toolkit, and "
    "`pip install ninja`."
)


def _torch_status() -> dict[str, Any]:
    info: dict[str, Any] = {
        "torch_installed": False,
        "torch_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "device_name": None,
        "cuda_home": None,
        "extension_loaded": _EXTENSION is not None,
    }
    try:
        import torch
    except ImportError:
        return info
    info["torch_installed"] = True
    info["torch_version"] = torch.__version__
    info["cuda_available"] = bool(torch.cuda.is_available())
    info["cuda_version"] = torch.version.cuda
    if info["cuda_available"]:
        try:
            info["device_name"] = torch.cuda.get_device_name(torch.cuda.current_device())
        except Exception:  # pragma: no cover - driver edge case
            info["device_name"] = None
    try:
        from torch.utils.cpp_extension import CUDA_HOME

        info["cuda_home"] = CUDA_HOME
    except Exception:  # pragma: no cover - optional diagnostic only
        info["cuda_home"] = None
    return info


def is_available() -> bool:
    """Return whether the WarpQ CUDA extension can be built and run here.

    True means: torch is importable, ``torch.cuda.is_available()`` is True and
    either the extension is already loaded or the CUDA toolkit is discoverable
    (``torch.utils.cpp_extension.CUDA_HOME`` is not None).  This check does not
    compile anything; compilation happens lazily in :func:`load_extension`.
    """
    info = _torch_status()
    if not (info["torch_installed"] and info["cuda_available"]):
        return False
    return bool(info["extension_loaded"] or info["cuda_home"])


def status() -> dict[str, Any]:
    """Return a diagnostic snapshot of the torch/CUDA/extension environment."""
    info = _torch_status()
    info["available"] = is_available()
    info["extension_name"] = LOAD_INLINE_NAME
    return info


def load_extension(verbose: bool = False) -> Any:
    """Compile (once per process, cached) and return the extension module.

    Raises
    ------
    RuntimeError
        If PyTorch or a CUDA device or ``nvcc`` is missing, or if the
        compilation itself fails.  The message includes the original error.
    """
    global _EXTENSION
    if _EXTENSION is not None:
        return _EXTENSION
    with _LOCK:
        if _EXTENSION is not None:
            return _EXTENSION
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("superfermion.warpq_gpu requires PyTorch. " + _INSTALL_HINT) from exc
        if not torch.cuda.is_available():
            raise RuntimeError(
                "superfermion.warpq_gpu requires a CUDA device; torch.cuda.is_available() "
                "is False. " + _INSTALL_HINT
            )
        from torch.utils.cpp_extension import CUDA_HOME, load_inline

        if CUDA_HOME is None:
            raise RuntimeError(
                "nvcc / the CUDA toolkit was not found (torch.utils.cpp_extension."
                "CUDA_HOME is None), so the WarpQ kernels cannot be compiled. " + _INSTALL_HINT
            )
        try:
            ext = load_inline(
                name=LOAD_INLINE_NAME,
                cpp_sources=CPP_DECL,
                cuda_sources=CUDA_SRC,
                functions=list(LOAD_INLINE_FUNCTIONS),
                extra_cuda_cflags=["-O3", "--use_fast_math"],
                verbose=verbose,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to compile the WarpQ CUDA extension '{LOAD_INLINE_NAME}'. "
                "nvcc (CUDA toolkit) and ninja are required.\n"
                f"Original error: {exc}"
            ) from exc
        _EXTENSION = ext
        return _EXTENSION
