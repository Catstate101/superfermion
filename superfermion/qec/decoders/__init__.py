"""
Superfermion QEC Decoders - MWPM, Union-Find, BP+OSD, and Neural decoders.
"""
import importlib
import itertools
import logging
import math
import re
import warnings
from functools import cached_property
from typing import Dict, Any, List, Optional, Tuple, Callable, Union, Sequence
import superfermion as sf
import numpy as np

try:
    from superfermion._sf_core import MWPMDecoder as RustMWPM
    from superfermion._sf_core import UnionFindDecoder as RustUnionFind
    _HAS_RUST_DECODERS = True
except ImportError:
    _HAS_RUST_DECODERS = False

try:
    from superfermion._sf_core import DetectorGraphDecoder as RustDetectorGraph
except ImportError:  # older extension without the circuit-level decoder
    RustDetectorGraph = None

logger = logging.getLogger(__name__)


# ── Optional neural-network dependencies ────────────────────────────────────

_NEURAL_DEPS = ("flax", "optax")
_NEURAL_INSTALL_HINT = "pip install flax optax"


def _missing_neural_deps() -> List[str]:
    """Names of the optional neural-network packages that are not importable."""
    missing: List[str] = []
    for module in _NEURAL_DEPS:
        try:
            importlib.import_module(module)
        except Exception:  # noqa: BLE001 - any import failure means 'unavailable'
            missing.append(module)
    return missing


def _require_neural_deps(feature: str) -> None:
    """Raise an actionable error when the optional NN stack is absent.

    The previous failure mode was a bare ``ModuleNotFoundError: No module named
    'flax'`` raised from three levels down, which said nothing about what the
    caller could do (DEC-2).
    """
    missing = _missing_neural_deps()
    if missing:
        raise RuntimeError(
            f"{feature} needs the optional neural-network stack, but "
            f"{', '.join(missing)} could not be imported. Install it with "
            f"`{_NEURAL_INSTALL_HINT}`, or use a non-neural decoder "
            f"(MWPMDecoder, UnionFindDecoder, BPOSD_Decoder)."
        )


# ── Shared validation helpers ───────────────────────────────────────────────

def _build_H(n_data: int, syndrome_qubit_map: List[List[int]]) -> np.ndarray:
    """Build parity-check matrix H from syndrome-to-qubit mapping."""
    n_checks = len(syndrome_qubit_map)
    H = np.zeros((n_checks, n_data), dtype=np.int32)
    for a, qubits in enumerate(syndrome_qubit_map):
        for q in qubits:
            if 0 <= q < n_data:
                H[a, q] = 1
    return H


def _validate_correction(
    H: np.ndarray,
    syndrome: np.ndarray,
    correction: List[Tuple[int, str]],
    n_data: int,
) -> bool:
    """Check that H*e == s (mod 2) for the given correction."""
    if H.shape[1] == 0 or len(syndrome) == 0:
        return True  # Empty check matrix — no validation possible
    correction_vec = np.zeros(n_data, dtype=np.int32)
    for q, _pauli in correction:
        if 0 <= q < n_data:
            correction_vec[q] = 1
    computed = (H @ correction_vec) % 2
    return bool(np.array_equal(computed, syndrome.flatten()))


def _normalize_weights(weights: Any, n_data: int) -> Optional[np.ndarray]:
    """Validate optional per-data-qubit edge costs (non-negative, finite)."""
    if weights is None:
        return None
    arr = np.asarray(weights, dtype=np.float64).ravel()
    if arr.size != n_data:
        raise ValueError(f"weights must have length {n_data}, got {arr.size}")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("weights must be finite and non-negative")
    return arr


def _normalize_erasures(erasures: Any, n_data: int) -> List[int]:
    """Validate a known-location erasure set as unique data-qubit indices."""
    if erasures is None:
        return []
    # Fast path for the common Python list/tuple of ints: avoids building a
    # temporary NumPy array on every single-shot decode.
    if isinstance(erasures, (list, tuple)):
        out: List[int] = []
        seen = set()
        ok = True
        for item in erasures:
            if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
                ok = False
                break
            q = int(item)
            if q < 0 or q >= n_data:
                raise ValueError(
                    f"erasure index {q} out of range for n_data={n_data}"
                )
            if q not in seen:
                seen.add(q)
                out.append(q)
        if ok:
            return out
    flat = np.asarray(erasures, dtype=np.int64).ravel()
    out = []
    seen = set()
    for raw in flat.tolist():
        q = int(raw)
        if q < 0 or q >= n_data:
            raise ValueError(
                f"erasure index {q} out of range for n_data={n_data}"
            )
        if q not in seen:
            seen.add(q)
            out.append(q)
    return out


def _normalize_batch_erasures(
    erasures: Any, n_shots: int, n_data: int
) -> Optional[List[List[int]]]:
    """Normalize batch erasures: ``None``, one fixed mask, or one per shot."""
    if erasures is None:
        return None
    seq = list(erasures)
    if not seq:
        return None
    if all(
        isinstance(e, (int, np.integer)) and not isinstance(e, bool)
        for e in seq
    ):
        fixed = _normalize_erasures(seq, n_data)
        return None if not fixed else [fixed for _ in range(n_shots)]
    if len(seq) != n_shots:
        raise ValueError(
            f"erasures must have one entry per shot ({n_shots}), got {len(seq)}"
        )
    masks = [_normalize_erasures(e, n_data) for e in seq]
    if not any(masks):
        return None
    return masks


def _bposd_fallback(
    n_data: int,
    syndrome_map: List[List[int]],
    syndrome: np.ndarray,
    info: Optional[Dict[str, Any]] = None,
) -> List[Tuple[int, str]]:
    """Fallback decode using BP+OSD (proven correct on small codes).

    ``info``, when supplied, is filled in with what actually happened. The
    previous body ended in ``except Exception: return []``, which made "the
    fallback crashed" indistinguishable from "there is no error to correct" --
    an empty correction looked like a healthy no-op either way (DEC-4).
    """
    try:
        # Lazy import to avoid circular dependency at module level
        from superfermion.qec.decoders import BPOSD_Decoder as _BP
        bp = _BP(
            n_data=n_data,
            syndrome_qubit_map=syndrome_map,
            error_rate=0.05,
            max_iter=50,
            osd_order=1,
        )
        correction = bp.decode(syndrome)
        if info is not None:
            info["fallback_used"] = True
            info["fallback_error"] = None
        return correction
    except Exception as exc:  # noqa: BLE001 - reported, not swallowed
        logger.warning(
            "BP+OSD fallback failed (%s: %s); returning no correction",
            type(exc).__name__,
            exc,
        )
        if info is not None:
            info["fallback_used"] = True
            info["fallback_error"] = f"{type(exc).__name__}: {exc}"
        return []


# ── Minimum-weight guarantee ────────────────────────────────────────────────
#
# The Rust MWPM decoder validates that a correction reproduces the syndrome but
# not that it is *minimum* weight. On a ring (wrap-around) parity-check map its
# internal metric does not wrap, so it returns valid but heavier corrections:
# measured 0/16, 2/64, 12/256, 60/1024 heavier-than-minimum at n = 4/6/8/10
# (DEC-3). Exhaustive validation never catches that, because every answer *is*
# syndrome-valid.
#
# A correction of weight w is provably minimal once no weight-1..w-1 pattern
# reproduces the same syndrome, and w is small in practice, so the exact search
# below costs O(n^(w-1)) -- at most a few hundred XORs for a surface code.

MAX_MIN_WEIGHT_SEARCH = 4
"""Highest correction weight that the capped search will consider."""

MIN_WEIGHT_SEARCH_BUDGET = 200_000
"""Abandon a search level whose combination count exceeds this."""

MIN_WEIGHT_COSET_LIMIT = 256
"""Enumerate the whole solution coset when ``2**dim(ker H)`` is at most this."""


def _column_masks(H: np.ndarray) -> List[int]:
    """Pack each column of ``H`` into one integer bitmask over the checks."""
    H = np.asarray(H)
    if H.ndim != 2 or H.size == 0:
        return []
    masks = []
    for i in range(H.shape[1]):
        mask = 0
        for a in np.nonzero(H[:, i])[0]:
            mask |= 1 << int(a)
        masks.append(mask)
    return masks


def _syndrome_mask(syndrome: np.ndarray) -> int:
    """Pack a syndrome bit-vector into one integer bitmask."""
    mask = 0
    for a, value in enumerate(np.asarray(syndrome).ravel()):
        if int(value) & 1:
            mask |= 1 << a
    return mask


def _gf2_kernel(H: np.ndarray) -> List[int]:
    """Basis of the GF(2) null space of ``H``, one integer bitmask per vector.

    Every solution of ``H e == s`` is ``e0 XOR (a kernel element)`` for any one
    solution ``e0``, so this basis is what makes the minimum-weight search
    exact rather than a bounded scan.
    """
    H = np.asarray(H)
    if H.ndim != 2 or H.size == 0:
        return []
    A = (H % 2).astype(np.uint8).copy()
    rows, cols = A.shape
    pivots: List[int] = []
    r = 0
    for c in range(cols):
        pivot = None
        for i in range(r, rows):
            if A[i, c]:
                pivot = i
                break
        if pivot is None:
            continue
        A[[r, pivot]] = A[[pivot, r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        pivots.append(c)
        r += 1
        if r == rows:
            break
    pivot_set = set(pivots)
    basis: List[int] = []
    for free_col in range(cols):
        if free_col in pivot_set:
            continue
        vec = 1 << free_col
        for i, pivot_col in enumerate(pivots):
            if A[i, free_col]:
                vec |= 1 << pivot_col
        basis.append(vec)
    return basis


def _lower_weight_correction(
    H: np.ndarray, syndrome: np.ndarray, max_weight: int
) -> Optional[List[int]]:
    """Lowest-weight ``e`` with ``H e == syndrome (mod 2)``, for weight <= cap.

    Returns the list of flipped data-qubit indices, or ``None`` when no such
    pattern exists within ``max_weight``. The scan is exhaustive at each weight
    level, so a returned list is genuinely minimum weight among all patterns of
    weight ``<= max_weight``.
    """
    H = np.asarray(H)
    if H.ndim != 2 or H.shape[1] == 0:
        return None
    target = _syndrome_mask(syndrome)
    if target == 0:
        return []
    masks = _column_masks(H)
    usable = [i for i, m in enumerate(masks) if m]
    for level in range(1, min(max_weight, len(usable)) + 1):
        if math.comb(len(usable), level) > MIN_WEIGHT_SEARCH_BUDGET:
            break
        for combo in itertools.combinations(usable, level):
            acc = 0
            for i in combo:
                acc ^= masks[i]
            if acc == target:
                return list(combo)
    return None


def _minimize_correction(
    H: np.ndarray,
    syndrome: np.ndarray,
    correction: List[Tuple[int, str]],
    n_data: int,
    kernel: Optional[List[int]] = None,
) -> Tuple[List[Tuple[int, str]], Dict[str, Any]]:
    """Replace ``correction`` by a strictly lighter syndrome-equivalent one.

    Two strategies, both exact within their regime:

    * ``dim(ker H)`` small -- enumerate the entire solution coset ``e0 + ker H``
      and take its lightest member. This is the true minimum weight, and for a
      ring map ``ker H`` is one-dimensional, so it costs two candidates.
    * ``dim(ker H)`` large -- fall back to an exhaustive scan of patterns up to
      ``MAX_MIN_WEIGHT_SEARCH``.

    Returns ``(correction, info)``; ``info['minimized']`` says whether a
    lighter pattern was found, and ``info['search']`` which strategy ran.
    """
    flipped = sorted({q for q, _pauli in correction if 0 <= q < n_data})
    weight_before = len(flipped)
    info: Dict[str, Any] = {"weight": weight_before, "minimized": False}
    if weight_before == 0 or np.ndim(H) != 2 or np.shape(H)[1] == 0:
        return correction, info

    basis = _gf2_kernel(H) if kernel is None else kernel
    current = 0
    for q in flipped:
        current |= 1 << q
    best_bits, best_weight = current, weight_before

    if (1 << len(basis)) <= MIN_WEIGHT_COSET_LIMIT:
        info["search"] = "coset"
        for subset in range(1, 1 << len(basis)):
            cand = current
            for b, vec in enumerate(basis):
                if subset >> b & 1:
                    cand ^= vec
            w = bin(cand).count("1")
            if w < best_weight:
                best_bits, best_weight = cand, w
    else:
        cap = min(weight_before - 1, MAX_MIN_WEIGHT_SEARCH)
        info["search"] = "combinations"
        info["search_cap"] = cap
        lower = _lower_weight_correction(H, syndrome, cap) if cap >= 1 else None
        if lower is not None and len(lower) < best_weight:
            best_bits = 0
            for q in lower:
                best_bits |= 1 << q
            best_weight = len(lower)

    if best_weight >= weight_before:
        return correction, info
    pauli = next((sym for _q, sym in correction if sym in ("X", "Y", "Z")), "X")
    info.update({
        "weight": best_weight,
        "weight_before": weight_before,
        "minimized": True,
    })
    idx = [i for i in range(best_bits.bit_length()) if best_bits >> i & 1]
    return [(int(q), pauli) for q in idx], info


def _decode_with_rust(
    inner: Any,
    H: np.ndarray,
    syndrome_map: List[List[int]],
    n_data: int,
    s: np.ndarray,
    name: str,
    kernel: Optional[List[int]] = None,
) -> Tuple[List[Tuple[int, str]], Dict[str, Any]]:
    """Shared pipeline for the two Rust-backed decoders.

    Order: Rust decoder -> minimum-weight repair -> BP+OSD fallback. Every step
    is recorded in the returned ``info`` so a caller can tell which backend
    answered, whether the answer was actually validated, and whether the
    fallback itself failed (DEC-3, DEC-4).
    """
    info: Dict[str, Any] = {
        "decoder": name,
        "backend": "none",
        "syndrome_valid": False,
        "fallback_used": False,
        "fallback_error": None,
        "minimized": False,
        "weight": 0,
    }
    result: Optional[List[Tuple[int, str]]] = None
    if inner is not None:
        result = inner.decode([int(x) for x in s])
        if _validate_correction(H, s, result, n_data):
            info["backend"] = "rust"
            info["syndrome_valid"] = True
    if not info["syndrome_valid"]:
        if result is not None:
            # Valid, well-formed, but reproduces the wrong syndrome.
            info["rust_correction_rejected"] = True
        result = _bposd_fallback(n_data, syndrome_map, s, info=info)
        info["backend"] = "bposd-fallback"
        info["syndrome_valid"] = _validate_correction(H, s, result, n_data)
    if kernel is None:
        # Cache the null-space basis in ``info`` so the caller can store it once
        # instead of recomputing an O(n^3) elimination on every decode.
        kernel = _gf2_kernel(H)
        info["_kernel_used"] = kernel
    result, minfo = _minimize_correction(H, s, result, n_data, kernel=kernel)
    info.update(minfo)
    if minfo.get("minimized"):
        info["backend"] = f"{info['backend']}+min-weight"
    return result, info


def _native_syndrome_u8(syndrome: Any) -> Optional[np.ndarray]:
    """Return a contiguous 1-D uint8 array for the fast native binding."""
    if (
        isinstance(syndrome, np.ndarray)
        and syndrome.dtype == np.uint8
        and syndrome.ndim == 1
        and syndrome.flags.c_contiguous
    ):
        return syndrome
    try:
        arr = np.asarray(syndrome)
        if arr.dtype == np.uint8:
            return np.ascontiguousarray(arr).ravel()
        return np.asarray(arr, dtype=np.int32).astype(np.uint8).ravel()
    except Exception:
        return None


def _decode_with_native_fast(
    inner: Any,
    syndrome: Any,
    n_data: int,
    name: str,
    engine: str,
    erasure_list: List[int],
) -> Optional[Tuple[List[Tuple[int, str]], Dict[str, Any]]]:
    """Fast native path: no Python per-bit conversion or extra validation.

    The native decoders certify syndrome validity internally (path toggling for
    graphlike MWPM and GF(2) verification for Union-Find/hypergraph), so a
    non-``None`` result is already a valid correction. Any native failure or
    exception returns ``None`` and the legacy fallback pipeline runs unchanged.
    """
    if inner is None:
        return None
    syn_arr = _native_syndrome_u8(syndrome)
    if syn_arr is None:
        return None
    try:
        if erasure_list:
            fn = getattr(inner, "decode_native_qubits_with_erasures_u8", None)
            if fn is None:
                return None
            qubits = fn(syn_arr, erasure_list)
        else:
            fn = getattr(inner, "decode_native_qubits_u8", None)
            if fn is None:
                return None
            qubits = fn(syn_arr)
    except Exception:
        return None
    if qubits is None:
        return None
    result = [(q, "X") for q in qubits]
    info: Dict[str, Any] = {
        "decoder": name,
        "backend": "rust",
        "engine": engine,
        "syndrome_valid": True,
        "fallback_used": False,
        "fallback_error": None,
        "minimized": True,
        "weight": len(result),
    }
    if erasure_list:
        info["erasures"] = len(erasure_list)
    return result, info


def _decode_with_native(
    inner: Any,
    H: np.ndarray,
    s: np.ndarray,
    n_data: int,
    name: str,
    engine: str,
    erasures: Optional[Sequence[int]] = None,
) -> Optional[Tuple[List[Tuple[int, str]], Dict[str, Any]]]:
    """Try the additive Rust general-graph decoder before the legacy path.

    Returns ``None`` when the extension predates ``decode_native`` or when the
    map/syndrome is outside the native engine; the legacy ``_decode_with_rust``
    pipeline (including its BP+OSD fallback) then runs unchanged.
    """
    if inner is None or not hasattr(inner, "decode_native"):
        return None
    erasure_list = [int(q) for q in erasures] if erasures else []
    try:
        if erasure_list and hasattr(inner, "decode_native_with_erasures"):
            result = inner.decode_native_with_erasures(
                [int(x) for x in s], erasure_list
            )
        else:
            result = inner.decode_native([int(x) for x in s])
    except Exception:
        return None
    if result is None:
        return None
    result = [(int(q), str(p)) for q, p in result]
    if not _validate_correction(H, s, result, n_data):
        return None
    info: Dict[str, Any] = {
        "decoder": name,
        "backend": "rust",
        "engine": engine,
        "syndrome_valid": True,
        "fallback_used": False,
        "fallback_error": None,
        "minimized": True,
        "weight": len(result),
    }
    if erasure_list:
        info["erasures"] = len(erasure_list)
    return result, info


def _record_weighted(info: Dict[str, Any], decoder: Any) -> Dict[str, Any]:
    """Add ``weighted=True`` to a ``last_info`` dict for weighted decoders."""
    weighted = getattr(decoder, "weights", None) is not None
    if not weighted:
        weighted = (
            getattr(decoder, "weights_x", None) is not None
            or getattr(decoder, "weights_z", None) is not None
        )
    if weighted:
        info["weighted"] = True
    return info


def _decode_batch_generic(
    decoder: Any, syndromes: Any, erasures: Any = None
) -> List[List[Tuple[int, str]]]:
    """Decode a batch of syndromes; uses the Rust batch entry when available."""
    batch_in = list(syndromes)
    inner = decoder._inner
    if not batch_in:
        return []
    if erasures is not None:
        seq = list(erasures)
        fixed_like = bool(seq) and all(
            isinstance(e, (int, np.integer)) and not isinstance(e, bool)
            for e in seq
        )
        per_shot_like = (
            len(seq) == len(batch_in)
            and all(isinstance(e, (list, tuple)) for e in seq)
            and any(len(e) for e in seq)
        )
        fixed_ready = inner is not None and hasattr(
            inner, "decode_batch_dense_native_with_erasures"
        )
        per_shot_ready = inner is not None and hasattr(
            inner, "decode_batch_dense_native_with_per_shot_erasures"
        )
        if (fixed_like and fixed_ready) or (per_shot_like and per_shot_ready):
            # Use the native parallel dense batch (already handles both fixed
            # and per-shot masks) and convert rows back to sparse corrections.
            dense = _decode_batch_dense_generic(decoder, batch_in, erasures=seq)
            out = [
                [(int(q), "X") for q in np.nonzero(row)[0]]
                for row in dense
            ]
            info = dict(decoder.last_info)
            info["sparse_output"] = True
            decoder.last_info = info
            return out
    masks = _normalize_batch_erasures(erasures, len(batch_in), decoder.n_data)
    if masks is not None:
        out = [
            decoder.decode_with_info(np.asarray(s, dtype=np.int32).ravel(), erasures=m)[0]
            for s, m in zip(batch_in, masks)
        ]
        decoder.last_info = {
            "decoder": decoder.name,
            "backend": "rust" if inner is not None else "bposd-fallback",
            "engine": "native-graph-batch-fallback",
            "batch_size": len(out),
            "native_decoded": 0,
            "erasures": sum(len(m) for m in masks),
        }
        return out
    if inner is not None and hasattr(inner, "decode_batch_native"):
        arrays = [np.asarray(s, dtype=np.int32).ravel() for s in batch_in]
        try:
            raw = inner.decode_batch_native(
                [np.asarray(arr & 1, dtype=np.uint8).ravel().tolist() for arr in arrays]
            )
        except Exception:
            raw = None
        if raw is not None:
            out: List[List[Tuple[int, str]]] = []
            native_count = 0
            for arr, res in zip(arrays, raw):
                if res is not None:
                    correction = [(int(q), str(p)) for q, p in res]
                    if _validate_correction(decoder._H, arr, correction, decoder.n_data):
                        out.append(correction)
                        native_count += 1
                        continue
                out.append(decoder.decode_with_info(arr)[0])
            decoder.last_info = {
                "decoder": decoder.name,
                "backend": "rust",
                "engine": "native-graph-batch",
                "batch_size": len(out),
                "native_decoded": native_count,
            }
            return out
    return [decoder.decode_with_info(s)[0] for s in batch_in]


def _decode_batch_dense_generic(
    decoder: Any, syndromes: Any, erasures: Any = None
) -> np.ndarray:
    """Decode a batch into a dense ``(n_shots, n_data)`` uint8 matrix.

    Uses the single-call Rust dense batch binding when available (input is a
    contiguous uint8 2-D array; one allocation for the output), falling back
    per shot for unsupported syndromes. Fixed erasure masks stay a single
    batched native call instead of expanding to one Python list per shot.
    """
    arr = np.ascontiguousarray(syndromes, dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1) if arr.size else arr.reshape(0, 0)
    if arr.ndim != 2:
        raise ValueError("syndromes must be a 1-D or 2-D array")
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    n_shots = int(arr.shape[0])
    n_data = int(decoder.n_data)
    if n_shots == 0:
        decoder.last_info = {
            "decoder": decoder.name,
            "backend": "rust",
            "engine": "native-graph-batch-dense",
            "batch_size": 0,
            "native_decoded": 0,
        }
        return np.zeros((0, n_data), dtype=np.uint8)
    fixed: Optional[List[int]] = None
    masks: Optional[List[List[int]]] = None
    raw_masks: Optional[List[Any]] = None
    inner = decoder._inner
    if erasures is not None:
        seq = list(erasures)
        if seq:
            if all(
                isinstance(e, (int, np.integer)) and not isinstance(e, bool)
                for e in seq
            ):
                fixed = _normalize_erasures(seq, n_data)
                if not fixed:
                    fixed = None
            else:
                if len(seq) != n_shots:
                    raise ValueError(
                        f"erasures must have one entry per shot ({n_shots}), "
                        f"got {len(seq)}"
                    )
                if (
                    inner is not None
                    and hasattr(
                        inner,
                        "decode_batch_dense_native_with_per_shot_erasures",
                    )
                    and all(isinstance(e, (list, tuple)) for e in seq)
                    and any(len(e) for e in seq)
                ):
                    # Hand raw per-shot masks to the native batch decoder,
                    # which validates/deduplicates and decodes in parallel
                    # without a Python per-shot loop.
                    raw_masks = seq
                else:
                    masks = [_normalize_erasures(e, n_data) for e in seq]
                    if not any(masks):
                        masks = None
    if fixed:
        if inner is not None and hasattr(
            inner, "decode_batch_dense_native_with_erasures"
        ):
            try:
                dense, failed = inner.decode_batch_dense_native_with_erasures(
                    arr, fixed
                )
            except Exception:
                dense = None
                failed = []
            if dense is not None:
                out = (
                    dense
                    if isinstance(dense, np.ndarray) and dense.dtype == np.uint8
                    else np.array(dense, dtype=np.uint8)
                )
                failed_list = [int(i) for i in failed]
                for shot in failed_list:
                    correction, _info = decoder.decode_with_info(
                        arr[shot], erasures=fixed
                    )
                    row = out[shot]
                    for q, _p in correction:
                        idx = int(q)
                        if 0 <= idx < n_data:
                            row[idx] ^= 1
                decoder.last_info = {
                    "decoder": decoder.name,
                    "backend": "rust",
                    "engine": "native-graph-batch-dense",
                    "batch_size": n_shots,
                    "native_decoded": n_shots - len(failed_list),
                    "erasures": n_shots * len(fixed),
                }
                return out
        out = np.zeros((n_shots, n_data), dtype=np.uint8)
        for shot in range(n_shots):
            correction, _info = decoder.decode_with_info(
                arr[shot], erasures=fixed
            )
            row = out[shot]
            for q, _p in correction:
                idx = int(q)
                if 0 <= idx < n_data:
                    row[idx] ^= 1
        decoder.last_info = {
            "decoder": decoder.name,
            "backend": "rust",
            "engine": "native-graph-batch-dense",
            "batch_size": n_shots,
            "native_decoded": n_shots,
            "erasures": n_shots * len(fixed),
        }
        return out
    if raw_masks is not None:
        try:
            dense, failed, erasure_count = (
                inner.decode_batch_dense_native_with_per_shot_erasures(
                    arr, raw_masks
                )
            )
        except Exception:
            dense = None
            failed = []
            erasure_count = 0
        if dense is not None:
            out = (
                dense
                if isinstance(dense, np.ndarray) and dense.dtype == np.uint8
                else np.array(dense, dtype=np.uint8)
            )
            failed_list = [int(i) for i in failed]
            for shot in failed_list:
                correction, _info = decoder.decode_with_info(
                    arr[shot],
                    erasures=_normalize_erasures(raw_masks[shot], n_data),
                )
                row = out[shot]
                for q, _p in correction:
                    idx = int(q)
                    if 0 <= idx < n_data:
                        row[idx] ^= 1
            decoder.last_info = {
                "decoder": decoder.name,
                "backend": "rust",
                "engine": "native-graph-batch-dense",
                "batch_size": n_shots,
                "native_decoded": n_shots - len(failed_list),
                "erasures": int(erasure_count),
                "per_shot_erasures": True,
            }
            return out
        masks = [_normalize_erasures(e, n_data) for e in raw_masks]
        if not any(masks):
            masks = None
    if masks is not None:
        out = np.zeros((n_shots, n_data), dtype=np.uint8)
        for shot in range(n_shots):
            correction, _info = decoder.decode_with_info(
                arr[shot], erasures=masks[shot]
            )
            row = out[shot]
            for q, _p in correction:
                idx = int(q)
                if 0 <= idx < n_data:
                    row[idx] ^= 1
        decoder.last_info = {
            "decoder": decoder.name,
            "backend": "rust" if inner is not None else "bposd-fallback",
            "engine": "native-graph-batch-dense-fallback",
            "batch_size": n_shots,
            "native_decoded": 0,
            "erasures": sum(len(m) for m in masks),
        }
        return out
    if inner is not None and hasattr(inner, "decode_batch_dense_native"):
        try:
            dense, failed = inner.decode_batch_dense_native(arr)
        except Exception:
            dense = None
            failed = []
        if dense is not None:
            out = (
                dense
                if isinstance(dense, np.ndarray) and dense.dtype == np.uint8
                else np.array(dense, dtype=np.uint8)
            )
            failed_list = [int(i) for i in failed]
            for shot in failed_list:
                correction, _info = decoder.decode_with_info(arr[shot])
                row = out[shot]
                for q, _p in correction:
                    idx = int(q)
                    if 0 <= idx < n_data:
                        row[idx] ^= 1
            decoder.last_info = {
                "decoder": decoder.name,
                "backend": "rust",
                "engine": "native-graph-batch-dense",
                "batch_size": n_shots,
                "native_decoded": n_shots - len(failed_list),
            }
            return out
    out = np.zeros((n_shots, n_data), dtype=np.uint8)
    for shot in range(n_shots):
        correction, _info = decoder.decode_with_info(arr[shot])
        for q, _p in correction:
            idx = int(q)
            if 0 <= idx < n_data:
                out[shot, idx] ^= 1
    decoder.last_info = {
        "decoder": decoder.name,
        "backend": "rust" if inner is not None else "bposd-fallback",
        "engine": "native-graph-batch-dense-fallback",
        "batch_size": n_shots,
        "native_decoded": 0,
    }
    return out


# ── Decoder classes ─────────────────────────────────────────────────────────

class MWPMDecoder:
    """Minimum Weight Perfect Matching Decoder.

    Validates decoder output against H*e == s (mod 2) and falls back to
    BP+OSD if the Rust decoder returns syndrome-inconsistent corrections.

    Args:
        n_data: number of data qubits.
        syndrome_qubit_map: one entry per syndrome bit listing the data
            qubits that check touches, e.g. repetition code length n::

                [[k, k + 1] for k in range(n - 1)]

            (see ``RepetitionCode.syndrome_map()``). Check ``a`` fires iff
            an odd number of its listed qubits errored.

    Example:
        >>> dec = MWPMDecoder.for_repetition(5)
        >>> dec.decode([0, 1, 1, 0])  # error on data qubit 2
        [(2, 'X')]
    """
    def __init__(
        self,
        n_data: int,
        syndrome_qubit_map: List[List[int]],
        weights: Optional[Sequence[float]] = None,
    ):
        self.n_data = n_data
        self.map = syndrome_qubit_map
        # Optional per-data-qubit edge costs (e.g. log((1-p)/p)).
        self.weights = _normalize_weights(weights, n_data)
        if _HAS_RUST_DECODERS:
            if self.weights is None:
                self._inner = RustMWPM(n_data, syndrome_qubit_map)
            else:
                self._inner = RustMWPM(
                    n_data, syndrome_qubit_map, self.weights.tolist()
                )
        else:
            self._inner = None
        # Filled in by every decode() call: which backend answered, whether the
        # answer reproduced the syndrome, and whether a fallback failed.
        self.last_info: Dict[str, Any] = {}
        # Computed once: the solution coset e0 + ker(H) is what makes the
        # minimum-weight repair exact (DEC-3).
        self._kernel: Optional[List[int]] = None

    @cached_property
    def _H(self) -> np.ndarray:
        """Parity-check matrix for validation/fallback, built on first use."""
        return _build_H(self.n_data, self.map)

    @property
    def name(self) -> str:
        return "mwpm"

    @property
    def backend(self) -> str:
        """The backend that produced the most recent correction."""
        return self.last_info.get("backend", "rust" if self._inner else "bposd-fallback")

    @staticmethod
    def for_repetition(
        n: int, weights: Optional[Sequence[float]] = None
    ) -> "MWPMDecoder":
        """Create an MWPM decoder for a repetition code of length n."""
        return MWPMDecoder(
            n_data=n,
            syndrome_qubit_map=[[k, k + 1] for k in range(n - 1)],
            weights=weights,
        )

    def decode(
        self, syndrome: np.ndarray, erasures: Any = None
    ) -> List[Tuple[int, str]]:
        """Decode a syndrome bit-string into a correction."""
        return self.decode_with_info(syndrome, erasures=erasures)[0]

    def decode_with_info(
        self, syndrome: np.ndarray, erasures: Any = None
    ) -> Tuple[List[Tuple[int, str]], Dict[str, Any]]:
        """Decode and report which backend produced the correction (DEC-4)."""
        erasure_list = (
            _normalize_erasures(erasures, self.n_data)
            if erasures is not None
            else []
        )
        native = _decode_with_native_fast(
            self._inner,
            syndrome,
            self.n_data,
            self.name,
            "native-graph-mwpm",
            erasure_list,
        )
        if native is not None:
            result, info = native
            if self.weights is not None:
                info["weighted"] = True
            self.last_info = info
            return result, info
        # Fast path: avoid np.array(..., flatten()) copies when the caller
        # already passes an int array (measured ~5-10us saving per decode).
        if isinstance(syndrome, np.ndarray) and syndrome.dtype == np.int32:
            s = syndrome.ravel()
        else:
            s = np.array(syndrome, dtype=np.int32).flatten()
        result, info = _decode_with_rust(
            self._inner, self._H, self.map, self.n_data, s, self.name,
            kernel=self._kernel,
        )
        self._kernel = info.pop("_kernel_used", self._kernel)
        if self.weights is not None:
            info["weighted"] = True
        if erasure_list:
            info["erasures"] = len(erasure_list)
        self.last_info = info
        return result, info

    def decode_batch(
        self, syndromes: Any, erasures: Any = None
    ) -> List[List[Tuple[int, str]]]:
        """Decode many syndromes at once (native Rust batch fast path)."""
        out = _decode_batch_generic(self, syndromes, erasures=erasures)
        _record_weighted(self.last_info, self)
        return out

    def decode_batch_dense(self, syndromes: Any, erasures: Any = None) -> np.ndarray:
        """Decode many syndromes into a dense ``(n_shots, n_data)`` uint8 array."""
        out = _decode_batch_dense_generic(self, syndromes, erasures=erasures)
        _record_weighted(self.last_info, self)
        return out

class UnionFindDecoder:
    """Fast Union-Find Decoder for Surface/Color codes.

    Validates decoder output against H*e == s (mod 2) and falls back to
    BP+OSD if the Rust decoder returns syndrome-inconsistent corrections.

    Optional per-data-qubit ``weights`` (e.g. ``log((1-p)/p)``) are accepted
    just like :class:`MWPMDecoder`; weighted decoding solves the exact
    minimum-weight matching problem on the given graph.
    """
    def __init__(
        self,
        n_data: int,
        syndrome_qubit_map: List[List[int]],
        weights: Optional[Sequence[float]] = None,
    ):
        self.n_data = n_data
        self.map = syndrome_qubit_map
        # Optional per-data-qubit edge costs (e.g. log((1-p)/p)).
        self.weights = _normalize_weights(weights, n_data)
        if _HAS_RUST_DECODERS:
            if self.weights is None:
                self._inner = RustUnionFind(n_data, syndrome_qubit_map)
            else:
                try:
                    self._inner = RustUnionFind(
                        n_data, syndrome_qubit_map, self.weights.tolist()
                    )
                except TypeError as exc:
                    raise TypeError(
                        "this build of the Rust UnionFindDecoder does not "
                        "accept weights; rebuild the extension or use "
                        "MWPMDecoder"
                    ) from exc
        else:
            self._inner = None
        self.last_info: Dict[str, Any] = {}
        self._kernel: Optional[List[int]] = None

    @cached_property
    def _H(self) -> np.ndarray:
        """Parity-check matrix for validation/fallback, built on first use."""
        return _build_H(self.n_data, self.map)

    @property
    def name(self) -> str:
        return "union_find"

    @property
    def backend(self) -> str:
        """The backend that produced the most recent correction."""
        return self.last_info.get("backend", "rust" if self._inner else "bposd-fallback")

    @staticmethod
    def for_repetition(
        n: int, weights: Optional[Sequence[float]] = None
    ) -> "UnionFindDecoder":
        """Create a Union-Find decoder for a repetition code of length n."""
        return UnionFindDecoder(
            n_data=n,
            syndrome_qubit_map=[[k, k + 1] for k in range(n - 1)],
            weights=weights,
        )

    def decode(self, syndrome: np.ndarray, erasures: Any = None) -> List[Tuple[int, str]]:
        return self.decode_with_info(syndrome, erasures=erasures)[0]

    def decode_with_info(
        self, syndrome: np.ndarray, erasures: Any = None
    ) -> Tuple[List[Tuple[int, str]], Dict[str, Any]]:
        """Decode and report which backend produced the correction (DEC-4)."""
        erasure_list = (
            _normalize_erasures(erasures, self.n_data)
            if erasures is not None
            else []
        )
        native = _decode_with_native_fast(
            self._inner,
            syndrome,
            self.n_data,
            self.name,
            "native-graph-uf",
            erasure_list,
        )
        if native is not None:
            result, info = native
            if self.weights is not None:
                info["weighted"] = True
            self.last_info = info
            return result, info
        # Fast path: avoid np.array(..., flatten()) copies when the caller
        # already passes an int array (measured ~5-10us saving per decode).
        if isinstance(syndrome, np.ndarray) and syndrome.dtype == np.int32:
            s = syndrome.ravel()
        else:
            s = np.array(syndrome, dtype=np.int32).flatten()
        result, info = _decode_with_rust(
            self._inner, self._H, self.map, self.n_data, s, self.name,
            kernel=self._kernel,
        )
        self._kernel = info.pop("_kernel_used", self._kernel)
        if self.weights is not None:
            info["weighted"] = True
        if erasure_list:
            info["erasures"] = len(erasure_list)
        self.last_info = info
        return result, info

    def decode_batch(
        self, syndromes: Any, erasures: Any = None
    ) -> List[List[Tuple[int, str]]]:
        """Decode many syndromes at once (native Rust batch fast path)."""
        out = _decode_batch_generic(self, syndromes, erasures=erasures)
        _record_weighted(self.last_info, self)
        return out

    def decode_batch_dense(self, syndromes: Any, erasures: Any = None) -> np.ndarray:
        """Decode many syndromes into a dense ``(n_shots, n_data)`` uint8 array."""
        out = _decode_batch_dense_generic(self, syndromes, erasures=erasures)
        _record_weighted(self.last_info, self)
        return out

class BPOSD_Decoder:
    """Belief Propagation + Ordered Statistics Decoding.

    Implements the BP+OSD algorithm for quantum error correction:
    1. Belief Propagation (BP) on the Tanner graph — iteratively passes
       messages between check nodes and variable nodes until convergence
       or max iterations.
    2. Ordered Statistics Decoding (OSD) — sorts variables by reliability,
       performs Gaussian elimination modulo 2, and searches the free
       variables for the lightest error consistent with the syndrome.  It
       runs whenever BP fails to converge, and always when ``osd_order >= 1``
       (where the lighter of the BP and OSD solutions wins).

    **This is a minimum-weight decoder up to the OSD search budget.**  BP is
    approximate, so the soft reliabilities it feeds to OSD are heuristic; but
    the OSD stage itself is exact above a threshold.  After Gauss-Jordan
    elimination the syndrome fixes the pivot bits as a function of the free
    (non-pivot) bits, so enumerating every free-bit pattern of weight
    ``<= osd_order`` enumerates every candidate the decoder can reach.  As soon
    as ``osd_order >= n_free`` -- the number of columns outside the pivot set,
    which is ``n_qubits - rank(H)`` -- *and* the coset is small enough to
    enumerate under the cap below (``2**n_free - 1 <= _OSD_MAX_CANDIDATES``,
    i.e. ``n_free <= 17``), the enumeration is exhaustive over the whole
    syndrome coset and returns a representative of least weight.  Past 17 free
    variables the cap turns the search into a budget rather than an exhaustive
    scan: the result is the lightest pattern the budget reached, which need not
    be the lightest that exists.

    Measured against brute-force search over all ``2**n`` error patterns:

    * ``SteaneCode`` (7 qubits, ``rank(H) = 3``, ``n_free = 4``, 28 patterns
      of weight 1-2): ``osd_order=0`` returned a heavier-than-minimum
      representative on 4 of them; ``osd_order >= 1`` returned a
      minimum-weight representative on all 28 (0 mismatches against the
      brute-force decoder).  The logical-failure count moves 19 -> 21, *up*,
      because this code is degenerate: a heavier representative can land in
      the right logical class by luck.  Least weight is the criterion the OSD
      literature defines, not the maximum-likelihood optimum, and this decoder
      now meets that criterion exactly.
    * ``ToricCode2D(size=2)``: 30 logical failures at ``osd_order=0``, 26 at
      ``osd_order >= 1``.

    ``osd_order`` beyond ``n_free`` cannot add candidates once the coset fits
    the budget, and the enumeration is capped at ``_OSD_MAX_CANDIDATES``
    patterns regardless, so a wide code cannot turn one decode into an
    unbounded search.

    The default is ``osd_order=1``.  At ``osd_order=0`` the systematic
    reconstruction alone can land in the wrong logical class on degenerate
    codes -- a single-qubit error on Shor, the repeated surface code, Steane,
    the colour code or the honeycomb ring can be "corrected" by a weight-3
    stabiliser-equivalent pattern that flips the logical operator.  Order 1
    searches all single free-variable flips and removes those failures at a
    small latency cost (a few percent on the codes measured), while
    ``osd_order=-1`` still selects plain BP for callers who want it.

    Args:
        h_matrix: Parity-check matrix (n_checks × n_qubits).
                  If None, builds a repetition-code matrix from
                  n_data + syndrome_qubit_map.
        n_data: Number of data qubits.
        syndrome_qubit_map: List mapping each syndrome bit to
                            connected data qubits [[q0,q1], [q1,q2], ...].
        error_rate: Physical error probability p in (0, 1) (default 0.01).
        max_iter: Maximum BP iterations, >= 0 (default 100).  ``0`` skips BP
            and relies on the OSD stage.
        osd_order: How many free-variable flips OSD enumerates. ``0`` = the
            systematic reconstruction only, ``1`` = all single flips,
            ``>= n_free`` = exact minimum weight (default 1).  A negative
            value selects plain BP, which raises if BP fails to converge to a
            syndrome-consistent estimate.

    Examples:
        >>> decoder = BPOSD_Decoder(n_data=5, syndrome_qubit_map=[[0,1],[1,2],[2,3],[3,4]])
        >>> correction = decoder.decode([0, 1, 1, 0])  # error on qubit 2
        >>> print(correction)
        [(2, 'X')]
    """

    # Ceiling on OSD candidate patterns per decode: a code wide enough for
    # C(n_free, <= osd_order) to exceed this stops early rather than hanging.
    _OSD_MAX_CANDIDATES = 200_000

    def __init__(
        self,
        h_matrix: Optional[np.ndarray] = None,
        n_data: int = 0,
        syndrome_qubit_map: Optional[List[List[int]]] = None,
        error_rate: float = 0.01,
        max_iter: int = 100,
        osd_order: int = 1,
    ):
        if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)):
            raise TypeError(f"max_iter must be an integer, got {max_iter!r}")
        if int(max_iter) < 0:
            raise ValueError(f"max_iter must be >= 0, got {max_iter}")
        if isinstance(osd_order, bool) or not isinstance(osd_order, (int, np.integer)):
            raise TypeError(f"osd_order must be an integer, got {osd_order!r}")
        try:
            p = float(error_rate)
        except (TypeError, ValueError):
            raise ValueError(f"error_rate must be a real number, got {error_rate!r}") from None
        if isinstance(error_rate, bool) or not math.isfinite(p) or not (0.0 < p < 1.0):
            raise ValueError(
                f"error_rate must be strictly between 0 and 1, got {error_rate!r}"
            )
        if int(n_data) < 0:
            raise ValueError(f"n_data must be >= 0, got {n_data}")

        self._h: Optional[np.ndarray] = None
        if h_matrix is not None:
            H = np.asarray(h_matrix, dtype=np.int32)
            if H.ndim != 2:
                raise ValueError(f"h_matrix must be 2-D, got shape {H.shape}")
            if H.size and not np.all((H == 0) | (H == 1)):
                raise ValueError("h_matrix entries must be 0 or 1")
            self._h = H
        self._n_data = int(n_data)
        self._syndrome_map = syndrome_qubit_map or []
        self._p = p
        self._max_iter = int(max_iter)
        self._osd_order = int(osd_order)

        # Build parity-check matrix from syndrome map if not provided
        if self._h is None and self._syndrome_map:
            n_checks = len(self._syndrome_map)
            n_qubits = self._n_data if self._n_data > 0 else n_checks + 1
            self._h = np.zeros((n_checks, n_qubits), dtype=np.int32)
            for a, qubits in enumerate(self._syndrome_map):
                for raw in qubits:
                    q = int(raw)
                    if q < 0 or q >= n_qubits:
                        raise ValueError(
                            f"syndrome_qubit_map qubit {q} out of range for "
                            f"n_data={n_qubits}"
                        )
                    self._h[a, q] = 1

    @staticmethod
    def for_repetition(n: int) -> "BPOSD_Decoder":
        """Create a BP+OSD decoder for a repetition code of length n."""
        syndrome_map = [[i, i + 1] for i in range(n - 1)]
        return BPOSD_Decoder(n_data=n, syndrome_qubit_map=syndrome_map)

    def decode(self, syndrome: np.ndarray) -> List[Tuple[int, str]]:
        """Decode a syndrome to find a valid error correction.

        Args:
            syndrome: Binary syndrome vector (n_checks,).

        Returns:
            List of (qubit_index, pauli_type) correction pairs.  Every returned
            correction reproduces ``syndrome`` (``H @ e == syndrome`` mod 2);
            otherwise this method raises ``ValueError`` instead of returning a
            silently invalid result.  With ``osd_order >= 1`` it is the
            lightest candidate the OSD search can reach, and that search is
            exhaustive once ``osd_order >= n_free`` (``n_qubits - rank(H)``)
            *and* ``2**n_free - 1`` fits the ``_OSD_MAX_CANDIDATES`` cap
            (``n_free <= 17``); the class docstring gives the brute-force
            comparison and what the cap costs.  With ``osd_order=0`` OSD
            scores only the systematic reconstruction when it runs at all, so
            the result is a valid correction but not necessarily a light one;
            the default is ``osd_order=1``.

        Raises:
            ValueError: if no parity-check matrix is configured, the syndrome
                has the wrong length or entries outside {0, 1}, or the
                syndrome is not in the column space of ``h_matrix`` (no
                correction can reproduce it).
        """
        s = np.array(syndrome, dtype=np.int32).flatten()

        if self._h is None:
            raise ValueError(
                "BPOSD_Decoder has no parity-check matrix; pass h_matrix or "
                "a non-empty syndrome_qubit_map"
            )

        H = self._h
        n_checks, n_qubits = H.shape

        if len(s) != n_checks:
            raise ValueError(
                f"syndrome must have length {n_checks}, got {len(s)}"
            )
        if not np.all((s == 0) | (s == 1)):
            raise ValueError("syndrome entries must be 0 or 1")

        # ── Belief Propagation ────────────────────────────────
        # Initialize log-likelihood ratios
        eps = 1e-12
        p_clip = max(min(self._p, 1.0 - eps), eps)
        prior_llr = np.log((1.0 - p_clip) / p_clip)

        # Messages: v2c[i, a] and c2v[a, i]
        v2c = np.zeros((n_qubits, n_checks), dtype=np.float64)
        c2v = np.zeros((n_checks, n_qubits), dtype=np.float64)

        # Build neighbor lists for fast iteration
        v_neighbors = [np.where(H[:, i] == 1)[0].tolist() for i in range(n_qubits)]
        c_neighbors = [np.where(H[a, :] == 1)[0].tolist() for a in range(n_checks)]

        # Initialize v2c messages
        for i in range(n_qubits):
            for a in v_neighbors[i]:
                v2c[i, a] = prior_llr

        converged = False
        error_est = np.zeros(n_qubits, dtype=np.int32)
        for _ in range(self._max_iter):
            # ── Check → Variable messages ──────────────────
            for a in range(n_checks):
                neighbors = c_neighbors[a]
                for i in neighbors:
                    prod = 1.0
                    for j in neighbors:
                        if j != i:
                            prod *= np.tanh(v2c[j, a] * 0.5)
                    prod = np.clip(prod, -0.999999999, 0.999999999)
                    sign = 1.0 - 2.0 * float(s[a])
                    c2v[a, i] = 2.0 * np.arctanh(sign * prod)

            # ── Variable → Check messages + marginals ──────
            error_est = np.zeros(n_qubits, dtype=np.int32)
            for i in range(n_qubits):
                neighbors = v_neighbors[i]
                # Marginal LLR
                total = prior_llr + sum(c2v[b, i] for b in neighbors)
                error_est[i] = 1 if total < 0.0 else 0
                # Update v2c per check
                for a in neighbors:
                    v2c[i, a] = prior_llr + sum(c2v[b, i] for b in neighbors if b != a)

            # Check convergence
            computed_s = (H @ error_est) % 2
            if np.array_equal(computed_s, s):
                converged = True
                break

        # ── Build final error estimate ─────────────────────
        reliability = np.zeros(n_qubits, dtype=np.float64)
        for i in range(n_qubits):
            neighbors = v_neighbors[i]
            total = prior_llr + sum(c2v[b, i] for b in neighbors)
            error_est[i] = 1 if total < 0.0 else 0
            reliability[i] = abs(total)

        # ── OSD ───────────────────────────────────────────
        # When BP converged its estimate already reproduces the syndrome, so
        # it is a valid coset representative -- but not necessarily the
        # lightest one (a stabiliser times the true error is equally valid and
        # decodes to a logical failure).  With ``osd_order >= 1`` OSD therefore
        # always runs and the lighter of the two valid solutions is kept.  At
        # ``osd_order == 0`` a converged BP result is left alone, which keeps
        # the fast path available to callers who ask for it.
        run_osd = (
            self._osd_order >= 0
            and (not converged or self._osd_order >= 1)
        )
        if run_osd:
            osd_est = self._osd_decode(H, s, reliability)
            if (
                converged
                and np.array_equal((H @ error_est) % 2, s)
                and int(np.sum(error_est)) <= int(np.sum(osd_est))
            ):
                pass
            else:
                error_est = osd_est

        if not np.array_equal((H @ error_est) % 2, s):
            raise ValueError(
                "syndrome is not in the column space of the parity-check "
                "matrix; no correction reproduces it"
            )

        # ── Convert error estimate to correction list ──────
        corrections: List[Tuple[int, str]] = []
        for i in range(n_qubits):
            if error_est[i] == 1:
                corrections.append((int(i), "X"))

        return corrections

    def _osd_decode(
        self, H: np.ndarray, syndrome: np.ndarray, reliability: np.ndarray
    ) -> np.ndarray:
        """Ordered Statistics Decoding — Gaussian elimination modulo 2.

        Sorts variables by reliability, transforms H into systematic
        form via Gaussian elimination, then finds the minimum-weight
        error satisfying the syndrome constraint.
        """
        n_checks, n_qubits = H.shape

        # Sort columns by descending reliability
        order = np.argsort(-reliability)
        H_perm = H[:, order].copy()
        s_vec = syndrome.copy().astype(np.int32)

        # Gaussian elimination modulo 2
        pivot_cols: List[int] = []
        col = 0
        for row in range(n_checks):
            found = False
            while col < n_qubits and not found:
                for r in range(row, n_checks):
                    if H_perm[r, col] == 1:
                        if r != row:
                            H_perm[[row, r]] = H_perm[[r, row]]
                            s_vec[[row, r]] = s_vec[[r, row]]
                        pivot_cols.append(col)
                        found = True
                        break
                if not found:
                    col += 1
            if found:
                for r in range(n_checks):
                    if r != row and H_perm[r, col] == 1:
                        H_perm[r] ^= H_perm[row]
                        s_vec[r] ^= s_vec[row]
                col += 1

        # OSD-0: reconstruct error from systematic part
        error_perm = np.zeros(n_qubits, dtype=np.int32)
        for idx, c in enumerate(pivot_cols):
            error_perm[c] = s_vec[idx]

        # OSD-l: enumerate the free (non-pivot) variables.
        #
        # After Gauss-Jordan elimination, column `pivot_cols[k]` is the unit
        # vector e_k, so the syndrome fixes the *pivot* bits once the *free*
        # bits are chosen:  x[pivot_k] = s[k] ^ sum_f A[k, f] x[f].  The free
        # bits are the only degrees of freedom left, and enumerating all of
        # them up to weight `osd_order` searches every candidate OSD-l can
        # reach.  With `osd_order >= n_free` *and* the whole coset under the
        # `_OSD_MAX_CANDIDATES` budget (2**n_free - 1 <= 200_000, n_free <= 17)
        # that enumeration is exhaustive over every solution of the syndrome
        # equation, i.e. exact minimum-weight decoding for that code.  A wider
        # coset stops at the cap, and the result is then the lightest pattern
        # the budget reached rather than the lightest that exists.
        #
        # The previous implementation flipped *pivot* bits and re-tested the
        # syndrome.  That test can never pass -- a pivot column has a 1 in its
        # own row, so flipping it always breaks the syndrome it is supposed to
        # reproduce -- which is why `osd_order` was inert (0 and 30 returned
        # bit-identical failures on Steane).
        n_info = len(pivot_cols)
        pivot_set = set(pivot_cols)
        free_cols = [c for c in range(n_qubits) if c not in pivot_set]
        n_free = len(free_cols)
        if self._osd_order >= 1 and n_free > 0:
            pivot_arr = np.asarray(pivot_cols, dtype=int)
            free_arr = np.asarray(free_cols, dtype=int)
            A = H_perm[:n_info][:, free_arr].astype(np.int32)
            base_info = s_vec[:n_info].astype(np.int32)

            best_error = error_perm.copy()
            best_weight = int(np.sum(best_error))
            max_order = min(int(self._osd_order), n_free)
            budget = self._OSD_MAX_CANDIDATES
            tried = 0
            exhausted = False
            for size in range(1, max_order + 1):
                for combo in itertools.combinations(range(n_free), size):
                    tried += 1
                    if tried > budget:
                        exhausted = True
                        break
                    trial = np.zeros(n_qubits, dtype=np.int32)
                    trial[free_arr[list(combo)]] = 1
                    trial[pivot_arr] = (base_info + A[:, list(combo)].sum(axis=1)) % 2
                    weight = int(np.sum(trial))
                    if weight < best_weight:
                        best_weight = weight
                        best_error = trial
                if exhausted:
                    break

            error_perm = best_error

        # Un-permute
        inv_order = np.argsort(order)
        return error_perm[inv_order]

class NeuralDecoder:
    """Learned Decoder using Neural Networks (ML-based).

    Supports loading pre-trained models, training on syndrome-error
    pairs, and inference for real-time decoding. Uses Flax for
    model definition and training.

    Args:
        n_qubits: Number of data qubits (required for model construction).
        n_checks: Number of syndrome bits.
        hidden_dims: Hidden layer dimensions (default [64, 64]).
        model: Pre-built Flax model (optional, overrides n_qubits/n_checks).

    Examples:
        >>> decoder = NeuralDecoder(n_qubits=5, n_checks=4)
        >>> # Train on synthetic data
        >>> decoder.train(syndromes, errors, epochs=50)
        >>> correction = decoder.decode(syndrome)

        >>> # Load a pre-trained model
        >>> decoder = NeuralDecoder.load_pretrained("surface_d3")
        >>> correction = decoder.decode(syndrome)
    """

    # ── Model Registry ─────────────────────────────────────
    _registry: Dict[str, "Callable[[], NeuralDecoder]"] = {}

    def __init__(
        self,
        n_qubits: int = 0,
        n_checks: int = 0,
        hidden_dims: Optional[List[int]] = None,
        model: Optional[Any] = None,
        n_data: int = 0,
        syndrome_qubit_map: Optional[List[List[int]]] = None,
    ):
        self.n_qubits = n_qubits or n_data or (model.n_qubits if model else 0)
        self.n_checks = n_checks or (model.n_checks if model else 0)
        self.hidden_dims = hidden_dims or [64, 64]
        self._model = model
        self._params: Optional[Dict[str, Any]] = None
        self._trained = model is not None
        # ``syndrome_qubit_map`` / ``n_data`` exist so QECManager can construct
        # this decoder like the others; without them the network output cannot
        # be checked against ``H e == s``, so it is reported as unvalidated.
        self._syndrome_map = syndrome_qubit_map or []
        self._H = (
            _build_H(self.n_qubits, self._syndrome_map) if self._syndrome_map else None
        )
        self._kernel: Optional[List[int]] = None
        self.last_info: Dict[str, Any] = {}
        # Populated by ``load_pretrained`` when the optional NN stack was not
        # importable and a shape-matched heuristic decoder was substituted.
        self._nn_unavailable: List[str] = []

    @property
    def name(self) -> str:
        return "neural"

    def _backend_label(self) -> str:
        """Honest label for the current inference source.

        ``_params is None`` means no JAX network is used at all; parameters
        present without ``_trained`` come from a randomly initialized model
        (the built-in ``load_pretrained`` builders), not from training.
        """
        if self._params is None:
            return "untrained-heuristic"
        return "trained-model" if self._trained else "untrained-jax-model"

    @property
    def backend(self) -> str:
        """The backend that produced the most recent correction."""
        return self.last_info.get("backend", self._backend_label())

    # ── Registry ───────────────────────────────────────────

    @classmethod
    def register(cls, name: str, builder: "Callable[[], NeuralDecoder]") -> None:
        """Register a pre-trained model builder.

        Args:
            name: Model name (e.g., 'surface_d3', 'repetition_d5').
            builder: Callable that returns a trained NeuralDecoder.
        """
        cls._registry[name] = builder

    @classmethod
    def load_pretrained(cls, name: str, strict: bool = False) -> "NeuralDecoder":
        """Load a pre-trained neural decoder by name.

        Args:
            name: Model name from the registry.
            strict: When True, a missing neural-network stack raises. When
                False (default) a usable heuristic decoder with the same shape
                is returned and the substitution is recorded in
                ``last_info['backend']``.

        Returns:
            NeuralDecoder instance. Built-in models whose weights have not been
            trained emit a ``RuntimeWarning`` and report an untrained backend
            label; when the optional stack is unavailable and ``strict`` is
            False a shape-matched heuristic decoder is returned instead.

        Raises:
            KeyError: If model name is not in registry.
            RuntimeError: If the neural stack is missing and ``strict`` is True.

        DEC-2: this used to raise ``ModuleNotFoundError: No module named
        'flax'`` from inside ``_build_model``, making the whole method unusable
        on a machine without the optional NN stack.
        """
        builder = cls._registry.get(name)
        shape = cls._shape_for_model(name)
        if builder is None and shape is None:
            raise KeyError(
                f"Unknown pre-trained model '{name}'. "
                f"Available: {list(cls._registry.keys())}. "
                f"Use NeuralDecoder.register(name, builder) to add models."
            )

        missing = _missing_neural_deps()
        if missing:
            if strict or shape is None:
                _require_neural_deps(f"Loading a pre-trained model ('{name}')")
            n_qubits, n_data, syndrome_map, n_checks = shape
            decoder = cls(
                n_qubits=n_qubits,
                n_checks=n_checks,
                n_data=n_data,
                syndrome_qubit_map=syndrome_map or None,
            )
            decoder._nn_unavailable = list(missing)
            warnings.warn(
                f"NeuralDecoder.load_pretrained('{name}'): "
                f"{', '.join(missing)} not importable, returning a heuristic "
                f"decoder with the same shape ({n_qubits} qubits, "
                f"{n_checks} checks). Outputs are syndrome-checked but not "
                f"learned. Install with `{_NEURAL_INSTALL_HINT}`.",
                RuntimeWarning,
                stacklevel=2,
            )
            return decoder

        if builder is not None:
            decoder = builder()
        else:
            n_qubits, n_data, syndrome_map, n_checks = shape
            if name.startswith("repetition"):
                decoder = cls._build_repetition_model(n_qubits)
            else:
                decoder = cls._build_surface_model(
                    int(name.split("d")[1]), n_data, n_checks
                )
        if not getattr(decoder, "_trained", False):
            warnings.warn(
                f"NeuralDecoder.load_pretrained('{name}'): the built-in JAX "
                f"model uses randomly initialized weights and has not been "
                f"trained; train() it on labelled data or expect heuristic / "
                f"fallback corrections.",
                RuntimeWarning,
                stacklevel=2,
            )
        return decoder

    @classmethod
    def _shape_for_model(
        cls, name: str
    ) -> Optional[Tuple[int, int, List[List[int]], int]]:
        """``(n_qubits, n_data, syndrome_map, n_checks)`` for a built-in name.

        Used to construct a usable decoder even when the neural stack is
        missing, so ``load_pretrained`` never has to fail for a built-in name.
        Only ``repetition_dN`` (N >= 2) and ``surface_dD`` (D >= 2) are valid
        built-in names; malformed names or degenerate distances return None so
        the registry lookup fails cleanly with a KeyError instead of building
        a zero-check network.
        """
        match = re.fullmatch(r"(surface|repetition)_d(\d+)", name)
        if match is None:
            return None
        family, raw_d = match.groups()
        size = int(raw_d)
        if size < 2:
            return None
        if family == "repetition":
            smap = [[k, k + 1] for k in range(size - 1)]
            return size, size, smap, len(smap)
        smap = cls._surface_check_map(size) or []
        if not smap:
            return None
        return size * size, size * size, smap, len(smap)

    @staticmethod
    def _surface_check_map(d: int) -> Optional[List[List[int]]]:
        """Z-check support of the 2D surface code: the X-error sector.

        The decoder outputs X corrections, and X errors are detected by the
        Z-type checks (``H_Z e_X = s_Z``).  The previous implementation stacked
        the X and Z stabilisers into one full-row-rank matrix: the network
        took a mixed syndrome whose width did not match an actual Z-check
        syndrome (8 vs 6 bits for d=3, 24 vs 20 for d=5), and every syndrome
        was forced into a single binary sector even though a CSS code needs
        two independent ones.  Returning only ``z_checks`` makes the network
        input match the syndrome it is fed (``d*(d-1)`` rows: 6 for d=3, 20
        for d=5).
        """
        try:
            from ..codes.topological import SurfaceCode2D

            _x_checks, z_checks = SurfaceCode2D(distance=d).stabilizers()
            return [list(c) for c in z_checks]
        except Exception:  # noqa: BLE001 - shape hint only, never fatal
            return None

    @classmethod
    def list_pretrained(cls) -> List[str]:
        """List all registered pre-trained model names, each exactly once.

        The built-in models are registered at import time, so appending their
        names unconditionally (the previous body) listed every one of them
        twice: ``[..., 'repetition_d3', 'repetition_d5', 'surface_d3',
        'repetition_d3', ...]``. Duplicates are folded here, in registration
        order, so a caller that iterates the list loads each model once.
        (QEC-D7)
        """
        names = list(cls._registry.keys()) + [
            "repetition_d3", "repetition_d5", "surface_d3", "surface_d5",
        ]
        return list(dict.fromkeys(names))

    # ── Decode ─────────────────────────────────────────────

    def predict_proba(self, syndrome: np.ndarray) -> np.ndarray:
        """Per-qubit error probabilities.

        This is exactly what :meth:`decode` used to return. It is kept as a
        separate, honestly-named method because a probability vector is not a
        correction: ``decode([0,1,1,0])`` returned ``[0. 0.6 0.6 0.6 0.]`` and
        0/16 of those vectors were valid corrections (DEC-1).
        """
        s_flat = np.asarray(syndrome).ravel()
        if self.n_checks > 0 and s_flat.size != self.n_checks:
            raise ValueError(
                f"syndrome must have length {self.n_checks}, got {s_flat.size}"
            )
        if self._params is None:
            s = np.array(syndrome, dtype=np.float32).flatten()
            probs = np.zeros(self.n_qubits or len(s) + 1, dtype=np.float32)
            if len(s) > 0:
                for a, val in enumerate(s):
                    if val > 0.5:
                        if a < len(probs):
                            probs[a] = max(probs[a], 0.6)
                        if a + 1 < len(probs):
                            probs[a + 1] = max(probs[a + 1], 0.6)
            return probs

        import jax
        import jax.numpy as jnp
        s = jnp.array(syndrome, dtype=jnp.float32).reshape(1, -1)
        logits = self._model.apply(self._params, s)
        probs = jax.nn.sigmoid(logits)
        return np.asarray(probs.reshape(-1))

    def decode(self, syndrome: np.ndarray) -> List[Tuple[int, str]]:
        """Decode a syndrome into a correction.

        Returns:
            List of ``(qubit_index, pauli)`` pairs, matching every other
            decoder in this module. The previous implementation returned a
            per-qubit probability vector, which no caller could consume as a
            correction (DEC-1).
        """
        return self.decode_with_info(syndrome)[0]

    def decode_with_info(
        self, syndrome: np.ndarray
    ) -> Tuple[List[Tuple[int, str]], Dict[str, Any]]:
        """Decode and report the backend, validity and the raw probabilities."""
        s = np.array(syndrome, dtype=np.int32).flatten()
        if self.n_checks > 0 and s.size != self.n_checks:
            raise ValueError(
                f"syndrome must have length {self.n_checks}, got {s.size}"
            )
        probs = self.predict_proba(s)
        info: Dict[str, Any] = {
            "decoder": self.name,
            "backend": self._backend_label(),
            "syndrome_valid": False,
            "fallback_used": False,
            "fallback_error": None,
            "minimized": False,
            "weight": 0,
            "probabilities": probs,
        }
        candidate: List[Tuple[int, str]] = [
            (int(q), "X") for q in np.nonzero(probs > 0.5)[0]
        ]
        if self._H is None:
            info["note"] = (
                "no syndrome_qubit_map was supplied, so the output cannot be "
                "checked against H e == s"
            )
        else:
            info["syndrome_valid"] = _validate_correction(
                self._H, s, candidate, self.n_qubits
            )
            if not info["syndrome_valid"]:
                # A thresholded probability vector generally does not reproduce
                # the syndrome, so replace it with a genuinely valid pattern.
                info["candidate_rejected"] = True
                exact = _lower_weight_correction(self._H, s, MAX_MIN_WEIGHT_SEARCH)
                if exact is not None:
                    candidate = [(int(q), "X") for q in exact]
                    info["backend"] = f"{info['backend']}+min-weight-search"
                else:
                    candidate = _bposd_fallback(
                        self.n_qubits, self._syndrome_map, s, info=info
                    )
                    info["backend"] = "bposd-fallback"
                info["syndrome_valid"] = _validate_correction(
                    self._H, s, candidate, self.n_qubits
                )
            if self._kernel is None:
                self._kernel = _gf2_kernel(self._H)
            candidate, minfo = _minimize_correction(
                self._H, s, candidate, self.n_qubits, kernel=self._kernel
            )
            info.update(minfo)
        info["weight"] = len({q for q, _p in candidate})
        self.last_info = info
        return candidate, info

    # ── Training ───────────────────────────────────────────

    def train(
        self,
        syndromes: np.ndarray,
        errors: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        learning_rate: float = 0.001,
        validation_split: float = 0.1,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        """Train the neural decoder on syndrome-error pairs.

        Requires JAX, Flax, and optax.

        Args:
            syndromes: Array of syndrome vectors (n_samples, n_checks).
            errors: Array of error vectors (n_samples, n_qubits).
            epochs: Number of training epochs.
            batch_size: Mini-batch size.
            learning_rate: Adam learning rate.
            validation_split: Fraction of data for validation.
            verbose: Print progress.

        Returns:
            Dict with 'train_loss' and 'val_loss' histories.
        """
        _require_neural_deps("NeuralDecoder.train")
        import jax
        import jax.numpy as jnp
        import optax  # verified importable by _require_neural_deps

        syndromes = jnp.array(syndromes, dtype=jnp.float32)
        errors = jnp.array(errors, dtype=jnp.float32)

        n_samples = syndromes.shape[0]
        n_val = int(n_samples * validation_split)
        n_train = n_samples - n_val

        # Shuffle split
        key = jax.random.PRNGKey(42)
        perm = jax.random.permutation(key, n_samples)
        syndromes, errors = syndromes[perm], errors[perm]

        train_syn = syndromes[:n_train]
        train_err = errors[:n_train]
        val_syn = syndromes[n_train:]
        val_err = errors[n_train:] if n_val > 0 else None

        # Build model if needed
        if self._model is None:
            self.n_checks = syndromes.shape[1]
            self.n_qubits = errors.shape[1]
            self._build_model()

        # Initialize parameters
        key, init_key = jax.random.split(key)
        dummy_input = jnp.zeros((1, self.n_checks), dtype=jnp.float32)
        self._params = self._model.init(init_key, dummy_input)

        # Optimizer
        optimizer = optax.adam(learning_rate)
        opt_state = optimizer.init(self._params)

        @jax.jit
        def loss_fn(params, batch_syn, batch_err):
            logits = self._model.apply(params, batch_syn)
            # Binary cross-entropy
            loss = optax.sigmoid_binary_cross_entropy(logits, batch_err).mean()
            return loss

        @jax.jit
        def train_step(params, opt_state, batch_syn, batch_err):
            loss, grads = jax.value_and_grad(loss_fn)(params, batch_syn, batch_err)
            updates, opt_state = optimizer.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
            return params, opt_state, loss

        history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
        n_batches = max(1, n_train // batch_size)

        for epoch in range(epochs):
            # Shuffle training data
            key, subkey = jax.random.split(key)
            perm = jax.random.permutation(subkey, n_train)
            train_syn = train_syn[perm]
            train_err = train_err[perm]

            epoch_loss = 0.0
            for b in range(n_batches):
                start = b * batch_size
                end = min(start + batch_size, n_train)
                batch_syn = train_syn[start:end]
                batch_err = train_err[start:end]
                self._params, opt_state, loss = train_step(
                    self._params, opt_state, batch_syn, batch_err
                )
                epoch_loss += float(loss)

            avg_loss = epoch_loss / max(1, n_batches)
            history["train_loss"].append(avg_loss)

            # Validation
            if val_syn is not None and val_err is not None and len(val_syn) > 0:
                val_loss = float(loss_fn(self._params, val_syn, val_err))
                history["val_loss"].append(val_loss)
            else:
                history["val_loss"].append(avg_loss)

            if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1):
                v_str = f" val={history['val_loss'][-1]:.4f}" if history["val_loss"] else ""
                logger.info("  Epoch %d/%d  loss=%.4f%s", epoch + 1, epochs, avg_loss, v_str)

        self._trained = True
        return history

    def _build_model(self) -> None:
        """Build a feedforward neural network model."""
        _require_neural_deps("NeuralDecoder._build_model")
        from flax import linen as nn

        class DecoderMLP(nn.Module):
            n_qubits: int
            hidden_dims: List[int]

            @nn.compact
            def __call__(self, x):
                for dim in self.hidden_dims:
                    x = nn.Dense(dim)(x)
                    x = nn.relu(x)
                    x = nn.Dropout(rate=0.1, deterministic=True)(x)
                x = nn.Dense(self.n_qubits)(x)
                return x

        self._model = DecoderMLP(
            n_qubits=self.n_qubits, hidden_dims=self.hidden_dims
        )

    @classmethod
    def _build_repetition_model(cls, n: int) -> "NeuralDecoder":
        """Build a randomly initialized model for repetition code of length n.

        The weights are NOT trained; ``_trained`` stays False so the backend
        label and load warning report this honestly.
        """
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
            raise ValueError(f"repetition model length must be an integer, got {n!r}")
        n = int(n)
        if n < 2:
            raise ValueError(f"repetition model requires n >= 2, got {n}")
        import jax
        import jax.numpy as jnp
        decoder = cls(
            n_qubits=n,
            n_checks=n - 1,
            hidden_dims=[32, 32],
            # Repetition check k couples data qubits k and k+1, so the output
            # is now checkable against H e == s instead of merely returned.
            syndrome_qubit_map=[[k, k + 1] for k in range(max(0, n - 1))],
        )
        decoder._build_model()
        key = jax.random.PRNGKey(0)
        dummy = jnp.zeros((1, n - 1), dtype=jnp.float32)
        decoder._params = decoder._model.init(key, dummy)
        return decoder

    @classmethod
    def _build_surface_model(cls, d: int, n_data: int = 0, n_checks: int = 0) -> "NeuralDecoder":
        """Build a randomly initialized model for surface code of distance d.

        The weights are NOT trained; ``_trained`` stays False so the backend
        label and load warning report this honestly.
        """
        if (
            isinstance(d, bool)
            or not isinstance(d, (int, np.integer))
            or int(d) < 2
        ):
            raise ValueError(
                f"surface model distance must be an integer >= 2, got {d!r}"
            )
        d = int(d)
        import jax
        import jax.numpy as jnp
        syndrome_map = cls._surface_check_map(d) or []
        n_data = n_data or d * d
        # Keep the network input width equal to the number of rows of the
        # validation matrix; the old hard-coded 12 disagreed with the
        # stabilisers that SurfaceCode2D(3) actually exposes.
        if syndrome_map:
            n_checks = len(syndrome_map)
        elif n_checks <= 0:
            # Z-check sector of SurfaceCode2D: d rows x (d - 1) pairs.
            n_checks = d * (d - 1)
        if n_data <= 0 or n_checks <= 0:
            raise ValueError(
                f"surface model d={d} needs positive n_data and n_checks, "
                f"got n_data={n_data}, n_checks={n_checks}"
            )
        decoder = cls(
            n_qubits=n_data,
            n_checks=n_checks,
            hidden_dims=[128, 128, 64],
            n_data=n_data,
            syndrome_qubit_map=syndrome_map or None,
        )
        decoder._build_model()
        key = jax.random.PRNGKey(42)
        dummy = jnp.zeros((1, n_checks), dtype=jnp.float32)
        decoder._params = decoder._model.init(key, dummy)
        return decoder


# ── CSS-sector decoder ──────────────────────────────────────────────────────

_CSS_SECTOR_INFO_KEYS = (
    "backend", "engine", "fallback_used", "syndrome_valid",
    "minimized", "weight", "weighted", "erasures",
)


def _css_sector_summary(info: Dict[str, Any]) -> Dict[str, Any]:
    """Small per-sector info block kept inside CSSDecoder.last_info."""
    return {key: info[key] for key in _CSS_SECTOR_INFO_KEYS if key in info}


class CSSDecoder:
    """Independent X-error and Z-error decoding for CSS codes.

    A CSS code has X-type checks (rows of ``H_X``) and Z-type checks (rows of
    ``H_Z``). Z errors flip X checks and X errors flip Z checks, so the two
    Pauli sectors decode independently:

    * ``syndrome_x`` (X-check outcomes, length ``len(x_checks)``) is decoded by
      ``self.z_decoder`` built from ``x_checks`` into Z corrections.
    * ``syndrome_z`` (Z-check outcomes, length ``len(z_checks)``) is decoded by
      ``self.x_decoder`` built from ``z_checks`` into X corrections.

    Corrections on the same qubit are combined into a single ``Y`` entry.
    ``None`` for one syndrome means an all-zero syndrome for that sector.

    Args:
        x_checks: supports of the X stabilizers (rows of ``H_X``).
        z_checks: supports of the Z stabilizers (rows of ``H_Z``).
        n_data: number of data qubits; inferred from the check supports when
            omitted.
        decoder_cls: sector decoder class, defaults to :class:`MWPMDecoder`.
        weights_x: optional per-qubit edge costs for the X-error sector
            (decoded from Z checks).
        weights_z: optional per-qubit edge costs for the Z-error sector
            (decoded from X checks).
    """

    def __init__(
        self,
        x_checks: Sequence[Sequence[int]],
        z_checks: Sequence[Sequence[int]],
        n_data: Optional[int] = None,
        decoder_cls: Optional[Callable[..., Any]] = None,
        weights_x: Optional[Sequence[float]] = None,
        weights_z: Optional[Sequence[float]] = None,
    ):
        x_rows = [list(map(int, row)) for row in x_checks]
        z_rows = [list(map(int, row)) for row in z_checks]
        inferred = -1
        for row in x_rows + z_rows:
            for q in row:
                if q < 0:
                    raise ValueError(f"check support contains negative qubit {q}")
                inferred = max(inferred, q)
        if n_data is None:
            if inferred < 0:
                raise ValueError(
                    "n_data is required when both check lists are empty"
                )
            n_data = inferred + 1
        n_data = int(n_data)
        if n_data <= 0:
            raise ValueError(f"n_data must be positive, got {n_data}")
        if inferred >= n_data:
            raise ValueError(
                f"check support references qubit {inferred} >= n_data={n_data}"
            )
        self.n_data = n_data
        self.x_checks = x_rows
        self.z_checks = z_rows
        self.decoder_cls = MWPMDecoder if decoder_cls is None else decoder_cls
        self.weights_x = _normalize_weights(weights_x, n_data)
        self.weights_z = _normalize_weights(weights_z, n_data)
        # Z checks detect X errors; X checks detect Z errors.
        self.x_decoder = self._make_sector(z_rows, self.weights_x)
        self.z_decoder = self._make_sector(x_rows, self.weights_z)
        self.last_info: Dict[str, Any] = {
            "decoder": self.name,
            "backend": "rust" if _HAS_RUST_DECODERS else "bposd-fallback",
            "engine": "css-sectors",
            "syndrome_valid": True,
            "fallback_used": False,
            "weight": 0,
        }

    def _make_sector(
        self, checks: List[List[int]], weights: Optional[np.ndarray]
    ) -> Any:
        if weights is None:
            return self.decoder_cls(self.n_data, checks)
        try:
            return self.decoder_cls(self.n_data, checks, weights=weights)
        except TypeError as exc:
            raise TypeError(
                f"{getattr(self.decoder_cls, '__name__', self.decoder_cls)} "
                "does not accept weights; use MWPMDecoder for a weighted CSS "
                "decoder"
            ) from exc

    @property
    def name(self) -> str:
        return "css"

    @property
    def backend(self) -> str:
        return self.last_info.get("backend", "rust")

    @staticmethod
    def _sector_syndrome(syndrome: Any, n_checks: int, label: str) -> np.ndarray:
        if syndrome is None:
            return np.zeros(n_checks, dtype=np.int32)
        arr = np.asarray(syndrome, dtype=np.int32).ravel()
        if arr.size != n_checks:
            raise ValueError(
                f"{label} must have {n_checks} bits, got {arr.size}"
            )
        return arr

    @staticmethod
    def _decode_sector(
        decoder: Any, syndrome: np.ndarray, erasures: List[int]
    ) -> Tuple[List[Tuple[int, str]], Dict[str, Any]]:
        if erasures:
            return decoder.decode_with_info(syndrome, erasures=erasures)
        return decoder.decode_with_info(syndrome)

    @staticmethod
    def _combine(
        x_correction: Sequence[Tuple[int, str]],
        z_correction: Sequence[Tuple[int, str]],
    ) -> List[Tuple[int, str]]:
        x_flips = {int(q) for q, _pauli in x_correction}
        z_flips = {int(q) for q, _pauli in z_correction}
        combined: List[Tuple[int, str]] = []
        for q in sorted(x_flips | z_flips):
            if q in x_flips and q in z_flips:
                combined.append((q, "Y"))
            elif q in x_flips:
                combined.append((q, "X"))
            else:
                combined.append((q, "Z"))
        return combined

    def decode(
        self,
        syndrome_x: Any = None,
        syndrome_z: Any = None,
        erasures_x: Any = None,
        erasures_z: Any = None,
    ) -> List[Tuple[int, str]]:
        """Decode the two CSS sectors into a combined Pauli correction."""
        return self.decode_with_info(
            syndrome_x, syndrome_z, erasures_x=erasures_x, erasures_z=erasures_z
        )[0]

    def decode_with_info(
        self,
        syndrome_x: Any = None,
        syndrome_z: Any = None,
        erasures_x: Any = None,
        erasures_z: Any = None,
    ) -> Tuple[List[Tuple[int, str]], Dict[str, Any]]:
        """Decode both sectors and report validity/fallback for each sector."""
        x_syn = self._sector_syndrome(
            syndrome_x, len(self.x_checks), "syndrome_x"
        )
        z_syn = self._sector_syndrome(
            syndrome_z, len(self.z_checks), "syndrome_z"
        )
        er_x = _normalize_erasures(erasures_x, self.n_data)
        er_z = _normalize_erasures(erasures_z, self.n_data)
        # X-check syndrome -> Z errors; Z-check syndrome -> X errors.
        z_corr, info_z_check = self._decode_sector(
            self.z_decoder, x_syn, er_z
        )
        x_corr, info_x_check = self._decode_sector(
            self.x_decoder, z_syn, er_x
        )
        combined = self._combine(x_corr, z_corr)
        summary_x = _css_sector_summary(info_x_check)
        summary_z = _css_sector_summary(info_z_check)
        backends = {
            info_x_check.get("backend"), info_z_check.get("backend")
        }
        info: Dict[str, Any] = {
            "decoder": self.name,
            "backend": "rust" if backends == {"rust"} else "mixed",
            "engine": "css-sectors",
            "syndrome_valid": bool(
                info_x_check.get("syndrome_valid", True)
                and info_z_check.get("syndrome_valid", True)
            ),
            "fallback_used": bool(
                info_x_check.get("fallback_used", False)
                or info_z_check.get("fallback_used", False)
            ),
            "fallback_error": (
                info_x_check.get("fallback_error")
                or info_z_check.get("fallback_error")
            ),
            "weight": len(combined),
            "x_error_sector": summary_x,
            "z_error_sector": summary_z,
        }
        if er_x:
            info["erasures_x"] = len(er_x)
        if er_z:
            info["erasures_z"] = len(er_z)
        if self.weights_x is not None or self.weights_z is not None:
            info["weighted"] = True
        self.last_info = info
        return combined, info

    def _normalize_batch(
        self, syndromes_x: Any, syndromes_z: Any
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        def prep(arr: Any, n_checks: int, name: str) -> Optional[np.ndarray]:
            if arr is None:
                return None
            a = np.asarray(arr, dtype=np.uint8)
            if a.size == 0:
                return np.zeros((0, n_checks), dtype=np.uint8)
            if a.ndim == 1:
                a = a.reshape(1, -1)
            if a.ndim != 2:
                raise ValueError(f"{name} must be a 1-D or 2-D array")
            if a.shape[1] != n_checks:
                raise ValueError(
                    f"{name} must have {n_checks} columns, got {a.shape[1]}"
                )
            return a

        x_arr = prep(syndromes_x, len(self.x_checks), "syndromes_x")
        z_arr = prep(syndromes_z, len(self.z_checks), "syndromes_z")
        if x_arr is None and z_arr is None:
            raise ValueError(
                "at least one of syndromes_x or syndromes_z is required"
            )
        if x_arr is not None and z_arr is not None:
            if x_arr.shape[0] != z_arr.shape[0]:
                raise ValueError(
                    f"syndrome batch sizes differ: {x_arr.shape[0]} vs "
                    f"{z_arr.shape[0]}"
                )
        n_shots = (
            int(x_arr.shape[0]) if x_arr is not None else int(z_arr.shape[0])
        )
        if x_arr is None:
            x_arr = np.zeros((n_shots, len(self.x_checks)), dtype=np.uint8)
        if z_arr is None:
            z_arr = np.zeros((n_shots, len(self.z_checks)), dtype=np.uint8)
        return x_arr, z_arr, n_shots

    def decode_batch_dense(
        self,
        syndromes_x: Any = None,
        syndromes_z: Any = None,
        erasures_x: Any = None,
        erasures_z: Any = None,
    ) -> np.ndarray:
        """Decode a batch into a ``(n_shots, n_data)`` uint8 Pauli matrix.

        Entries are ``0`` (I), ``1`` (X), ``2`` (Z) or ``3`` (Y), i.e.
        ``dense_x | (dense_z << 1)``.
        """
        x_arr, z_arr, n_shots = self._normalize_batch(
            syndromes_x, syndromes_z
        )
        if n_shots == 0:
            self.last_info = {
                "decoder": self.name,
                "backend": "rust" if _HAS_RUST_DECODERS else "bposd-fallback",
                "engine": "css-batch-dense",
                "batch_size": 0,
                "native_decoded": 0,
                "fallback_used": False,
                "syndrome_valid": True,
            }
            _record_weighted(self.last_info, self)
            return np.zeros((0, self.n_data), dtype=np.uint8)
        if erasures_x is None:
            dense_x = self.x_decoder.decode_batch_dense(z_arr)
        else:
            dense_x = self.x_decoder.decode_batch_dense(
                z_arr, erasures=erasures_x
            )
        if erasures_z is None:
            dense_z = self.z_decoder.decode_batch_dense(x_arr)
        else:
            dense_z = self.z_decoder.decode_batch_dense(
                x_arr, erasures=erasures_z
            )
        dense_x = np.asarray(dense_x, dtype=np.uint8) & 1
        dense_z = np.asarray(dense_z, dtype=np.uint8) & 1
        out = dense_x | (dense_z << 1)
        info_x = dict(getattr(self.x_decoder, "last_info", {}))
        info_z = dict(getattr(self.z_decoder, "last_info", {}))
        backends = {info_x.get("backend"), info_z.get("backend")}
        self.last_info = {
            "decoder": self.name,
            "backend": "rust" if backends == {"rust"} else "mixed",
            "engine": "css-batch-dense",
            "batch_size": n_shots,
            "native_decoded": min(
                int(info_x.get("native_decoded", n_shots)),
                int(info_z.get("native_decoded", n_shots)),
            ),
            "fallback_used": bool(
                info_x.get("fallback_used", False)
                or info_z.get("fallback_used", False)
            ),
            "syndrome_valid": True,
            "x_error_sector": _css_sector_summary(info_x),
            "z_error_sector": _css_sector_summary(info_z),
        }
        _record_weighted(self.last_info, self)
        return out

    def decode_batch(
        self,
        syndromes_x: Any = None,
        syndromes_z: Any = None,
        erasures_x: Any = None,
        erasures_z: Any = None,
    ) -> List[List[Tuple[int, str]]]:
        dense = self.decode_batch_dense(
            syndromes_x, syndromes_z,
            erasures_x=erasures_x, erasures_z=erasures_z,
        )
        out: List[List[Tuple[int, str]]] = []
        for row in dense:
            corr: List[Tuple[int, str]] = []
            for q in np.nonzero(row)[0]:
                code = int(row[q])
                pauli = "X" if code == 1 else "Z" if code == 2 else "Y"
                corr.append((int(q), pauli))
            out.append(corr)
        return out


# ── Circuit-level detector error model decoder ──────────────────────────────


class _HypergraphBPOSD:
    """BP + OSD decoder for detector error models with hyperedges.

    ``DetectorErrorModelDecoder`` uses the Rust weighted-MWPM graph path when
    every DEM component touches at most two detectors.  General detector
    error models (for example color codes or circuits built with
    ``decompose_errors=False``) contain mechanisms touching three or more
    detectors; those cannot be represented by a matching graph.  This class
    decodes the full parity-check matrix ``H`` (detectors x mechanisms) with
    sum-product belief propagation followed by ordered-statistics decoding
    (OSD) when BP does not converge (or when ``osd_order >= 1``, to refine the
    BP solution).

    Each mechanism keeps its own DEM probability, so OSD compares candidates
    with the negative log-likelihood ``sum(log((1 - p) / p) * e)`` instead of
    Hamming weight.  ``osd_order == 0`` uses the systematic OSD-0 solution
    when OSD runs; ``osd_order >= 1`` additionally tests every single
    free-column flip (OSD-1).  A negative ``osd_order`` skips OSD entirely.
    """

    def __init__(
        self,
        n_detectors: int,
        n_observables: int,
        columns: List[Tuple[int, int, float]],
        max_iter: int = 50,
        osd_order: int = 1,
    ) -> None:
        self.n_detectors = int(n_detectors)
        self.n_observables = int(n_observables)
        self.n_mechanisms = len(columns)
        self.max_iter = max(0, int(max_iter))
        self.osd_order = int(osd_order)
        self.obs_masks: List[int] = [int(obs_mask) for _d, obs_mask, _p in columns]
        ps = np.empty(self.n_mechanisms, dtype=np.float64)
        H = np.zeros(
            (self.n_detectors, self.n_mechanisms), dtype=np.uint8
        )
        for j, (det_mask, _obs_mask, p) in enumerate(columns):
            mask = int(det_mask)
            while mask:
                lsb = mask & -mask
                d = lsb.bit_length() - 1
                mask ^= lsb
                H[d, j] = 1
            ps[j] = float(p)
        self.H = H
        ps = np.clip(ps, 1e-12, 1.0 - 1e-12)
        self.prior = np.log((1.0 - ps) / ps)

        ei, ej = np.nonzero(H)
        self.ei = ei.astype(np.intp)
        self.ej = ej.astype(np.intp)
        self.n_edges = int(ei.size)
        counts = np.bincount(self.ei, minlength=self.n_detectors)
        self.active_rows = np.flatnonzero(counts)
        self.row_to_active = np.full(self.n_detectors, -1, dtype=np.intp)
        self.row_to_active[self.active_rows] = np.arange(
            self.active_rows.size, dtype=np.intp
        )
        if self.n_edges:
            self.e_active = self.row_to_active[self.ei]
        else:
            self.e_active = np.empty(0, dtype=np.intp)
        self.starts = np.zeros(self.active_rows.size, dtype=np.intp)
        if self.active_rows.size > 1:
            self.starts[1:] = np.cumsum(counts[self.active_rows])[:-1]

    def _syndrome_of(self, error: np.ndarray) -> np.ndarray:
        """Return ``H @ error mod 2`` using the sparse edge list."""
        if self.n_edges == 0:
            return np.zeros(self.n_detectors, dtype=np.int64)
        weights = error[self.ej].astype(np.float64)
        return (
            np.bincount(
                self.ei, weights=weights, minlength=self.n_detectors
            ).astype(np.int64)
            & 1
        )

    def _bp(
        self, syndrome: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, bool, int]:
        total = self.prior.copy()
        e_hard = (total < 0.0).astype(np.uint8)
        if self.n_edges == 0 or self.max_iter == 0:
            converged = bool(
                np.array_equal(self._syndrome_of(e_hard), syndrome)
            )
            return e_hard, total, converged, 0

        n_active = self.active_rows.size
        s_active = syndrome[self.active_rows].astype(np.int64)
        v2c = self.prior[self.ej].copy()
        c2v = np.zeros(self.n_edges, dtype=np.float64)
        converged = False
        iters = 0
        for it in range(self.max_iter):
            iters = it + 1
            sign = np.where(v2c < 0.0, -1.0, 1.0)
            logabs = np.log(
                np.maximum(np.tanh(0.5 * np.abs(v2c)), 1e-300)
            )
            total_log = np.add.reduceat(logabs, self.starts)
            neg = (
                np.bincount(
                    self.e_active,
                    weights=(v2c < 0.0).astype(np.float64),
                    minlength=n_active,
                ).astype(np.int64)
                & 1
            )
            neg ^= s_active
            total_sign = np.where(neg == 0, 1.0, -1.0)
            log_excl = total_log[self.e_active] - logabs
            mag = np.minimum(
                np.exp(np.clip(log_excl, -745.0, 0.0)), 1.0 - 1e-12
            )
            sgn_excl = total_sign[self.e_active] * sign
            c2v = 2.0 * np.arctanh(
                np.clip(sgn_excl * mag, -(1.0 - 1e-12), 1.0 - 1e-12)
            )
            sums = np.bincount(
                self.ej, weights=c2v, minlength=self.n_mechanisms
            )
            total = self.prior + sums
            e_hard = (total < 0.0).astype(np.uint8)
            if np.array_equal(self._syndrome_of(e_hard), syndrome):
                converged = True
                break
            v2c = total[self.ej] - c2v
        return e_hard, total, converged, iters

    def _osd(
        self, syndrome: np.ndarray, total: np.ndarray
    ) -> Optional[np.ndarray]:
        m, n = self.H.shape
        order = np.argsort(total, kind="stable")
        Hp = np.ascontiguousarray(self.H[:, order])
        sv = syndrome.astype(np.uint8).copy()
        pivots: List[int] = []
        row = 0
        for col in range(n):
            if row >= m:
                break
            nz = np.flatnonzero(Hp[row:, col])
            if nz.size == 0:
                continue
            pivot_row = row + int(nz[0])
            if pivot_row != row:
                tmp = Hp[row].copy()
                Hp[row] = Hp[pivot_row]
                Hp[pivot_row] = tmp
                tmp_b = sv[row]
                sv[row] = sv[pivot_row]
                sv[pivot_row] = tmp_b
            others = np.flatnonzero(Hp[:, col])
            if others.size > 1:
                others = others[others != row]
                Hp[others] ^= Hp[row]
                sv[others] ^= sv[row]
            pivots.append(col)
            row += 1
        rank = row
        if rank < m and np.any(sv[rank:]):
            return None

        e_perm = np.zeros(n, dtype=np.uint8)
        if pivots:
            e_perm[np.asarray(pivots, dtype=np.intp)] = sv[:rank]
        base = np.zeros(n, dtype=np.uint8)
        base[order] = e_perm
        best = base
        best_cost = float(self.prior @ base)

        if self.osd_order >= 1 and rank < n:
            pivot_mask = np.zeros(n, dtype=bool)
            if pivots:
                pivot_mask[np.asarray(pivots, dtype=np.intp)] = True
            free_cols = np.flatnonzero(~pivot_mask)
            A = Hp[:rank][:, free_cols]
            pivot_orig = (
                order[np.asarray(pivots, dtype=np.intp)]
                if pivots
                else np.empty(0, dtype=np.intp)
            )
            w = self.prior[pivot_orig] * (
                1.0 - 2.0 * sv[:rank].astype(np.float64)
            )
            delta = (
                self.prior[order[free_cols]]
                + A.T.astype(np.float64) @ w
            )
            best_flip = int(np.argmin(delta))
            if delta[best_flip] < 0.0:
                trial = base.copy()
                trial[order[free_cols[best_flip]]] = 1
                toggle = A[:, best_flip].astype(bool)
                if np.any(toggle):
                    trial[pivot_orig[toggle]] ^= 1
                if np.array_equal(self._syndrome_of(trial), syndrome):
                    cost = float(self.prior @ trial)
                    if cost < best_cost:
                        best = trial
        return best

    def decode(
        self, syndrome: np.ndarray
    ) -> Optional[Tuple[int, int, int, bool, bool]]:
        """Decode one detector syndrome.

        Returns ``(observable_mask, n_selected, iterations, converged,
        osd_used)`` or ``None`` when the syndrome has no solution.
        """
        s = np.asarray(syndrome, dtype=np.uint8).ravel()
        e_bp, total, converged, iters = self._bp(s)
        osd_used = False
        if self.osd_order < 0:
            e = e_bp if converged else None
        elif converged and self.osd_order == 0:
            e = e_bp
        else:
            e_osd = self._osd(s, total)
            osd_used = True
            if e_osd is None:
                e = e_bp if converged else None
            elif converged:
                cost_bp = float(self.prior @ e_bp)
                cost_osd = float(self.prior @ e_osd)
                e = e_bp if cost_bp <= cost_osd else e_osd
            else:
                e = e_osd
        if e is None or not np.array_equal(self._syndrome_of(e), s):
            return None
        pred_mask = 0
        for j in np.flatnonzero(e):
            pred_mask ^= self.obs_masks[int(j)]
        return (
            int(pred_mask),
            int(np.count_nonzero(e)),
            int(iters),
            bool(converged),
            bool(osd_used),
        )


class DetectorErrorModelDecoder:
    """Circuit-level MWPM/hypergraph BP+OSD decoder over a Stim DEM.

    Flattened DEM error instructions are split on separators into graphlike
    components; each component contributes an edge between two detectors or
    between one detector and the boundary. Edge weights are
    ``ln((1 - p) / p)`` (clamped at 0 for ``p >= 0.5``). Parallel mechanisms
    on the same detector pair are merged with the independent-error parity
    formula ``p' = p1 * (1 - p2) + p2 * (1 - p1)`` and their observable masks
    are OR'ed. Components touching no detector (pure logical errors) are not
    represented by any matching graph and are skipped (counted in
    ``stats['zero_detector_components']``).

    When the DEM contains error components touching more than two detectors
    (color codes, or a circuit requested with ``decompose_errors=False``),
    matching is impossible.  The decoder then recombines all ``^``-separated
    components of each error instruction (detectors and observables XOR
    across components, matching Stim's sampler semantics) into one physical
    mechanism per instruction and decodes the resulting detector x mechanism
    parity-check matrix with belief propagation + ordered-statistics decoding
    (see :class:`_HypergraphBPOSD`).  A circuit whose ``decompose_errors=True``
    conversion fails (Stim cannot decompose some error, e.g. color code d=5)
    automatically falls back to ``decompose_errors=False`` and this hypergraph
    engine.  ``stats['engine']`` reports which path was selected.

    Args:
        source: a ``stim.DetectorErrorModel`` or a ``stim.Circuit``. Circuits
            are converted with ``detector_error_model`` using
            ``decompose_errors``.
        decompose_errors: passed to ``Circuit.detector_error_model`` when the
            source is a circuit (default ``True``).
        osd_order: OSD level for the hypergraph BP+OSD engine (default 1).
            ``0`` runs OSD-0 when BP does not converge; ``>= 1`` also tests
            every single free-column flip (OSD-1) and refines converged BP
            solutions; a negative value disables OSD.  Ignored by the
            graphlike matching path.
        max_iter: maximum belief-propagation iterations for the hypergraph
            engine (default 50).  Ignored by the graphlike matching path.

    Raises:
        ValueError: more than 64 observables, an unsupported DEM target, or an
            error probability outside ``[0, 1)``.
    """

    def __init__(
        self,
        source: Any,
        decompose_errors: bool = True,
        osd_order: int = 1,
        max_iter: int = 50,
    ):
        import stim  # noqa: F401 - required to iterate Stim DEM objects

        auto_undecomposed = False
        if RustDetectorGraph is None:
            raise RuntimeError(
                "DetectorErrorModelDecoder needs "
                "superfermion._sf_core.DetectorGraphDecoder; rebuild the "
                "Rust extension"
            )
        if isinstance(source, str):
            dem = stim.DetectorErrorModel(source)
        elif hasattr(source, "detector_error_model"):
            try:
                dem = source.detector_error_model(
                    decompose_errors=decompose_errors
                )
            except ValueError:
                if not decompose_errors:
                    raise
                # Stim could not decompose every error into graphlike pieces.
                # Build the exact undecomposed model and let the hypergraph
                # BP+OSD engine handle it instead of failing to construct.
                dem = source.detector_error_model(decompose_errors=False)
                auto_undecomposed = True
        elif hasattr(source, "flattened"):
            # stim.Circuit also exposes .flattened(), so circuits must be
            # checked for .detector_error_model first.
            dem = source
        else:
            raise TypeError(
                "DetectorErrorModelDecoder expects a stim.DetectorErrorModel "
                "or stim.Circuit"
            )
        n_det = int(dem.num_detectors)
        n_obs = int(dem.num_observables)
        if n_obs > 64:
            raise ValueError(
                "DetectorErrorModelDecoder supports at most 64 observables, "
                f"got {n_obs}"
            )
        fast = None
        from_dem_text = getattr(RustDetectorGraph, "from_dem_text", None)
        if from_dem_text is not None:
            fast = from_dem_text(n_det, n_obs, str(dem))
        if fast is not None:
            (
                inner,
                n_errors,
                n_components,
                skipped_zero,
                n_groups,
                n_edges,
            ) = fast
            self.n_detectors = n_det
            self.n_observables = n_obs
            self.num_edges = int(n_edges)
            self.stats: Dict[str, Any] = {
                "n_detectors": n_det,
                "n_observables": n_obs,
                "error_instructions": int(n_errors),
                "components": int(n_components),
                "zero_detector_components": int(skipped_zero),
                "merged_groups": int(n_groups),
                "edges": int(n_edges),
                "engine": "detector-graph-mwpm",
                "auto_undecomposed": auto_undecomposed,
            }
            self._inner = inner
            self._hyper: Optional[_HypergraphBPOSD] = None
            self._engine = "detector-graph-mwpm"
            self._auto_undecomposed = auto_undecomposed
            self.last_info = {}
            return
        flat = dem.flattened()
        n_det = int(flat.num_detectors)
        n_obs = int(flat.num_observables)
        if n_obs > 64:
            raise ValueError(
                "DetectorErrorModelDecoder supports at most 64 observables, "
                f"got {n_obs}"
            )
        parsed: List[Tuple[float, List[Tuple[List[int], int]]]] = []
        n_errors = 0
        has_hyperedge = False
        for inst in flat:
            if inst.type != "error":
                continue
            args = inst.args_copy()
            if not args:
                continue
            p = float(args[0])
            if not math.isfinite(p) or p < 0.0 or p >= 1.0:
                raise ValueError(
                    f"error probability must be finite and in [0, 1), got {p}"
                )
            n_errors += 1
            components: List[List[Any]] = [[]]
            for target in inst.targets_copy():
                if target.is_separator():
                    components.append([])
                else:
                    components[-1].append(target)
            if p == 0.0:
                continue
            parsed_components: List[Tuple[List[int], int]] = []
            for component in components:
                dets: List[int] = []
                obs_mask = 0
                for target in component:
                    if target.is_relative_detector_id():
                        d = int(target.val)
                        if d in dets:
                            dets.remove(d)
                        else:
                            dets.append(d)
                    elif target.is_logical_observable_id():
                        idx = int(target.val)
                        if idx >= 64:
                            raise ValueError(
                                "DetectorErrorModelDecoder supports at most "
                                f"64 observables, got index {idx}"
                            )
                        obs_mask ^= 1 << idx
                    else:
                        raise ValueError(
                            f"unsupported DEM target in error instruction: "
                            f"{target!r}"
                        )
                if len(dets) > 2:
                    has_hyperedge = True
                parsed_components.append((dets, obs_mask))
            parsed.append((p, parsed_components))

        if has_hyperedge:
            mechanisms: Dict[Tuple[int, int], float] = {}
            n_zero = 0
            n_hyper_mechs = 0
            for p, parsed_components in parsed:
                det_mask = 0
                obs_mask = 0
                for dets, comp_obs in parsed_components:
                    for d in dets:
                        det_mask ^= 1 << d
                    obs_mask ^= comp_obs
                if det_mask == 0:
                    n_zero += 1
                    continue
                if det_mask.bit_count() > 2:
                    n_hyper_mechs += 1
                key = (det_mask, obs_mask)
                old_p = mechanisms.get(key)
                if old_p is None:
                    mechanisms[key] = p
                else:
                    mechanisms[key] = old_p * (1.0 - p) + p * (1.0 - old_p)
            columns = [
                (det_mask, obs_mask, prob)
                for (det_mask, obs_mask), prob in sorted(mechanisms.items())
            ]
            self._hyper = _HypergraphBPOSD(
                n_det,
                n_obs,
                columns,
                max_iter=max_iter,
                osd_order=osd_order,
            )
            self._inner = None
            self._engine = "hypergraph-bposd"
            self._auto_undecomposed = auto_undecomposed
            self.n_detectors = n_det
            self.n_observables = n_obs
            self.num_edges = 0
            self.num_mechanisms = len(columns)
            self.stats: Dict[str, Any] = {
                "n_detectors": n_det,
                "n_observables": n_obs,
                "error_instructions": n_errors,
                "mechanisms": len(columns),
                "hyperedge_mechanisms": n_hyper_mechs,
                "zero_detector_mechanisms": n_zero,
                "engine": "hypergraph-bposd",
                "auto_undecomposed": auto_undecomposed,
            }
            self.last_info: Dict[str, Any] = {}
            return

        groups: Dict[Tuple[int, int], List[Any]] = {}
        n_components = 0
        skipped_zero = 0
        for p, parsed_components in parsed:
            for dets, obs_mask in parsed_components:
                n_components += 1
                if not dets:
                    # Pure logical error: no detector syndrome, so no edge.
                    skipped_zero += 1
                    continue
                if len(dets) == 1:
                    u, v = dets[0], n_det
                else:
                    u, v = sorted(dets)
                key = (u, v)
                entry = groups.get(key)
                if entry is None:
                    groups[key] = [p, obs_mask]
                else:
                    old_p, old_obs = entry
                    entry[0] = old_p * (1.0 - p) + p * (1.0 - old_p)
                    entry[1] = old_obs | obs_mask
        edge_u: List[int] = []
        edge_v: List[int] = []
        edge_weights: List[float] = []
        edge_obs: List[int] = []
        for (u, v), (p, obs_mask) in sorted(groups.items()):
            weight = math.log((1.0 - p) / p) if p < 0.5 else 0.0
            edge_u.append(int(u))
            edge_v.append(int(v))
            edge_weights.append(float(weight))
            edge_obs.append(int(obs_mask))
        self.n_detectors = n_det
        self.n_observables = n_obs
        self.num_edges = len(edge_u)
        self.stats: Dict[str, Any] = {
            "n_detectors": n_det,
            "n_observables": n_obs,
            "error_instructions": n_errors,
            "components": n_components,
            "zero_detector_components": skipped_zero,
            "merged_groups": len(groups),
            "edges": len(edge_u),
            "engine": "detector-graph-mwpm",
            "auto_undecomposed": auto_undecomposed,
        }
        self._inner = RustDetectorGraph(
            n_det, n_obs, edge_u, edge_v, edge_weights, edge_obs
        )
        self._hyper = None
        self._engine = "detector-graph-mwpm"
        self._auto_undecomposed = auto_undecomposed
        self.num_mechanisms = len(edge_u)
        self.last_info: Dict[str, Any] = {}

    @property
    def name(self) -> str:
        return "detector_graph"

    @property
    def backend(self) -> str:
        default = "python" if self._hyper is not None else "rust"
        return self.last_info.get("backend", default)

    def _syndrome_list(self, syndrome: Any) -> List[int]:
        arr = np.asarray(syndrome)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        flat_arr = arr.ravel()
        if flat_arr.size != self.n_detectors:
            raise ValueError(
                f"detector syndrome must have length {self.n_detectors}, "
                f"got {flat_arr.size}"
            )
        if flat_arr.size:
            if not np.all((flat_arr == 0) | (flat_arr == 1)):
                raise ValueError("detector syndrome entries must be 0 or 1")
        return [int(b) for b in flat_arr]

    def _hyper_decode_with_info(
        self, bits: List[int]
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        result = self._hyper.decode(np.asarray(bits, dtype=np.uint8))
        info: Dict[str, Any] = {
            "decoder": self.name,
            "backend": "python",
            "engine": "hypergraph-bposd",
            "syndrome_valid": result is not None,
            "fallback_used": False,
            "fallback_error": None,
            "n_detectors": self.n_detectors,
            "n_observables": self.n_observables,
            "n_defects": int(sum(bits)),
            "weight": None,
        }
        if result is None:
            self.last_info = info
            return None, info
        mask, n_selected, iterations, converged, osd_used = result
        prediction = np.array(
            [(mask >> obs) & 1 for obs in range(self.n_observables)],
            dtype=np.uint8,
        )
        info["weight"] = int(n_selected)
        info["prediction_mask"] = int(mask)
        info["bp_iterations"] = int(iterations)
        info["bp_converged"] = bool(converged)
        info["osd_used"] = bool(osd_used)
        self.last_info = info
        return prediction, info

    def decode_with_info(
        self, syndrome: Any
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        bits = self._syndrome_list(syndrome)
        if self._hyper is not None:
            return self._hyper_decode_with_info(bits)
        weight: Optional[float] = None
        decode_with_weight = getattr(self._inner, "decode_with_weight", None)
        if callable(decode_with_weight):
            result = decode_with_weight(bits)
            if result is None:
                mask = None
            else:
                mask = int(result[0])
                weight = float(result[1])
        else:
            # Older extension without weight reporting.
            mask = self._inner.decode(bits)
        info: Dict[str, Any] = {
            "decoder": self.name,
            "backend": "rust",
            "engine": "detector-graph-mwpm",
            "syndrome_valid": mask is not None,
            "fallback_used": False,
            "fallback_error": None,
            "n_detectors": self.n_detectors,
            "n_observables": self.n_observables,
            "n_defects": int(sum(bits)),
            "weight": weight,
        }
        if mask is None:
            self.last_info = info
            return None, info
        prediction = np.array(
            [(int(mask) >> obs) & 1 for obs in range(self.n_observables)],
            dtype=np.uint8,
        )
        if weight is None:
            # Legacy fallback: observable-mask popcount, not a matching cost.
            info["weight"] = float(prediction.sum())
        info["prediction_mask"] = int(mask)
        self.last_info = info
        return prediction, info

    def decode(self, syndrome: Any) -> np.ndarray:
        """Decode one detector syndrome into a uint8 observable prediction."""
        prediction, info = self.decode_with_info(syndrome)
        if prediction is None:
            if self._hyper is not None:
                raise ValueError(
                    "detector syndrome has no valid hypergraph correction"
                )
            raise ValueError(
                "detector syndrome has no perfect matching to the graph "
                "boundary"
            )
        return prediction

    def decode_batch_dense(
        self, syndromes: Any, raise_on_failure: bool = True
    ) -> np.ndarray:
        """Decode a 2-D detector-syndrome batch into a uint8 prediction matrix.

        Returns shape ``(n_shots, n_observables)``. Failed shots raise
        ``ValueError`` when ``raise_on_failure`` is True (default); otherwise
        their rows stay zero and ``last_info['failed_shots']`` lists them.
        """
        arr = np.asarray(syndromes)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1) if arr.size else arr.reshape(0, self.n_detectors)
        if arr.ndim != 2:
            raise ValueError("syndromes must be a 1-D or 2-D array")
        if arr.shape[1] != self.n_detectors:
            raise ValueError(
                f"detector syndromes must have {self.n_detectors} columns, "
                f"got {arr.shape[1]}"
            )
        if arr.size:
            # Fast path for the common uint8 input: uint8 entries cannot be
            # negative, so max() <= 1 is exactly "every entry is 0 or 1" and
            # avoids allocating temporary boolean masks over the full batch.
            if arr.dtype == np.uint8:
                if arr.max() > 1:
                    raise ValueError("detector syndrome entries must be 0 or 1")
            elif not np.all((arr == 0) | (arr == 1)):
                raise ValueError("detector syndrome entries must be 0 or 1")
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
        if self._hyper is not None:
            return self._hyper_decode_batch_dense(arr, raise_on_failure)
        shots = int(arr.shape[0])
        predictions, failed = self._inner.decode_batch_dense_observables(arr)
        failed_list = [int(i) for i in failed]
        self.last_info = {
            "decoder": self.name,
            "backend": "rust",
            "engine": "detector-graph-batch-dense",
            "batch_size": shots,
            "native_decoded": shots - len(failed_list),
            "failed_shots": failed_list,
            "syndrome_valid": not failed_list,
            "fallback_used": False,
            "fallback_error": None,
        }
        if failed_list and raise_on_failure:
            raise ValueError(
                f"{len(failed_list)} detector syndrome shot(s) have no "
                f"perfect matching (first indices: {failed_list[:5]})"
            )
        return predictions

    def _hyper_decode_batch_dense(
        self, arr: np.ndarray, raise_on_failure: bool
    ) -> np.ndarray:
        shots = int(arr.shape[0])
        predictions = np.zeros(
            (shots, self.n_observables), dtype=np.uint8
        )
        failed_list: List[int] = []
        for i in range(shots):
            result = self._hyper.decode(arr[i])
            if result is None:
                failed_list.append(i)
                continue
            mask = result[0]
            for obs in range(self.n_observables):
                predictions[i, obs] = (mask >> obs) & 1
        self.last_info = {
            "decoder": self.name,
            "backend": "python",
            "engine": "hypergraph-bposd-batch",
            "batch_size": shots,
            "native_decoded": shots - len(failed_list),
            "failed_shots": failed_list,
            "syndrome_valid": not failed_list,
            "fallback_used": False,
            "fallback_error": None,
        }
        if failed_list and raise_on_failure:
            raise ValueError(
                f"{len(failed_list)} detector syndrome shot(s) have no "
                f"valid hypergraph correction (first indices: "
                f"{failed_list[:5]})"
            )
        return predictions

    def decode_batch(self, syndromes: Any) -> List[np.ndarray]:
        dense = self.decode_batch_dense(syndromes)
        return [row.copy() for row in dense]


# ── Register built-in pre-trained models ────────────────────
NeuralDecoder.register("repetition_d3", lambda: NeuralDecoder._build_repetition_model(3))
NeuralDecoder.register("repetition_d5", lambda: NeuralDecoder._build_repetition_model(5))
NeuralDecoder.register(
    "surface_d3", lambda: NeuralDecoder._build_surface_model(3, 9)
)
NeuralDecoder.register(
    "surface_d5", lambda: NeuralDecoder._build_surface_model(5, 25)
)

__all__ = [
    "MWPMDecoder", "UnionFindDecoder", "BPOSD_Decoder", "NeuralDecoder",
    "CSSDecoder", "DetectorErrorModelDecoder",
]
