"""Shared utilities for the head-to-head tensor-network benchmark.

Methodology constants live here so prepare / worker / orchestrator / report all
agree on conventions (little-endian statevectors, pinned thread env, hashing).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]  # .../sfdocs/superfermion (importable superfermion/)
DOCS_ROOT = BENCH_DIR.parents[2]
INPUTS_DIR = BENCH_DIR / "inputs"
RESULTS_DIR = BENCH_DIR / "results"
MANIFEST_PATH = BENCH_DIR / "manifest.json"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PREFIX = "@@BENCH@@"
PROTOCOL_VERSION = "sf-tn-h2h-v1"
SCHEMA_MANIFEST = "sf-tn-h2h-manifest-v1"
SCHEMA_RECORD = "sf-tn-h2h-record-v1"
SCHEMA_VALIDATION = "sf-tn-h2h-validation-v1"
SCHEMA_SCORECARD = "sf-tn-h2h-scorecard-v1"

PYTHON_EXE = r"D:\sf_bench_venv\Scripts\python.exe"
JULIA_EXE = r"D:\sf_bench_venv\julia_env\pyjuliapkg\install\bin\julia.exe"
JULIA_PROJECT = r"D:\sf_bench_venv\julia_env"
JULIA_DEPOT = r"D:\sf_julia_depot"
TMP_DIR = r"D:\sf_bench_tmp"

PINNED_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
    "SF_THREADS": "1",
    "JULIA_NUM_THREADS": "1",
    "MPLBACKEND": "Agg",
    "PYTHONHASHSEED": "0",
    "TEMP": TMP_DIR,
    "TMP": TMP_DIR,
    "TMPDIR": TMP_DIR,
    "JULIA_DEPOT_PATH": JULIA_DEPOT,
}

STATUSES = ("ok", "over_budget", "error", "not_offered")
WIN_SPEEDUP = 1.25
MEMORY_REGRESSION_RATIO = 2.0


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_hash(manifest: Dict[str, Any]) -> str:
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return sha256_text(canonical_json(body))


def save_json(path: str | os.PathLike, obj: Any, *, indent: int | None = 2) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=indent, sort_keys=False, ensure_ascii=True, allow_nan=False)
    p.write_text(text + "\n", encoding="utf-8")


def load_json(path: str | os.PathLike) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not math.isfinite(v):
            raise ValueError(f"non-finite float in result: {v!r}")
        return v
    if isinstance(obj, (np.complexfloating, complex)):
        return {"re": sanitize(float(np.real(obj))), "im": sanitize(float(np.imag(obj)))}
    if obj is None or isinstance(obj, str):
        return obj
    raise TypeError(f"not JSON-sanitizable: {type(obj).__name__}")


def real_scalar(value: Any) -> float:
    """Convert a scalar-ish numeric result (complex / 0-d array) to a float."""
    arr = np.asarray(value)
    if arr.dtype.kind == "c":
        v = complex(arr.reshape(-1)[0])
        if abs(v.imag) > 1e-8 * max(1.0, abs(v.real)):
            raise ValueError(f"expected real scalar, got {v!r}")
        return float(v.real)
    return float(np.real(arr.reshape(-1)[0]))


# ---------------------------------------------------------------------------
# Statevector conventions (little-endian: qubit 0 is the LSB)
# ---------------------------------------------------------------------------

_REV_CACHE: Dict[int, np.ndarray] = {}


def rev_idx(n: int) -> np.ndarray:
    n = int(n)
    if n not in _REV_CACHE:
        _REV_CACHE[n] = np.array(
            [int(format(i, f"0{n}b")[::-1], 2) for i in range(1 << n)], dtype=np.int64
        )
    return _REV_CACHE[n]


def bitrev_perm(k: int) -> np.ndarray:
    k = int(k)
    return np.array([int(format(i, f"0{k}b")[::-1], 2) for i in range(1 << k)], dtype=np.int64)


def normalize(vec: Any) -> np.ndarray:
    v = np.asarray(vec, dtype=np.complex128).reshape(-1)
    nrm = float(np.linalg.norm(v))
    return v / nrm if nrm > 0 else v


def probabilities(vec: Any, *, normalize_in: bool = True) -> np.ndarray:
    v = np.asarray(vec, dtype=np.complex128).reshape(-1)
    p = np.abs(v) ** 2
    if normalize_in:
        s = float(p.sum())
        return p / s if s > 0 else p
    return p


def tvd_amp(ref: Any, vec: Any) -> float:
    a = probabilities(ref, normalize_in=True)
    b = probabilities(vec, normalize_in=True)
    if a.size != b.size:
        raise ValueError(f"state size mismatch: {a.size} vs {b.size}")
    return float(0.5 * np.sum(np.abs(a - b)))


def normalized_fidelity(ref: Any, vec: Any) -> float:
    a = normalize(ref)
    b = normalize(vec)
    if a.size != b.size:
        raise ValueError(f"state size mismatch: {a.size} vs {b.size}")
    return float(abs(np.vdot(a, b)) ** 2)


def relative_norm_error(ref: Any, vec: Any) -> float:
    a = np.asarray(ref, dtype=np.complex128).reshape(-1)
    b = np.asarray(vec, dtype=np.complex128).reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0:
        return abs(nb - na)
    return abs(nb - na) / na


def z_from_little_probs(p: np.ndarray, q: int) -> float:
    idx = np.arange(p.size, dtype=np.int64)
    signs = np.where(((idx >> int(q)) & 1) == 0, 1.0, -1.0)
    return float(np.dot(p, signs))


def zz_from_little_probs(p: np.ndarray, q0: int, q1: int) -> float:
    idx = np.arange(p.size, dtype=np.int64)
    same = (((idx >> int(q0)) & 1) == ((idx >> int(q1)) & 1))
    signs = np.where(same, 1.0, -1.0)
    return float(np.dot(p, signs))


def little_apply(n: int, U: np.ndarray, qubits: Sequence[int], vec: np.ndarray) -> np.ndarray:
    """Apply a k-qubit little-endian gate matrix to a little-endian statevector."""
    k = len(qubits)
    t = np.asarray(vec, dtype=np.complex128).reshape((2,) * n)
    qaxes = [n - 1 - int(q) for q in qubits]
    gate_axes = list(reversed(qaxes))
    rest = [a for a in range(n) if a not in qaxes]
    perm = rest + gate_axes
    arr = t.transpose(perm)
    rest_shape = arr.shape[: len(rest)]
    mat = arr.reshape(int(np.prod(rest_shape)) if rest_shape else 1, 2 ** k)
    out = (mat @ np.asarray(U, dtype=np.complex128).T).reshape(rest_shape + (2,) * k)
    return out.transpose(np.argsort(perm)).reshape(-1)


# ---------------------------------------------------------------------------
# Gate matrices (little-endian operator basis over the listed qubits)
# ---------------------------------------------------------------------------

def gate_matrix(name: str, params: Sequence[float] = ()) -> np.ndarray:
    name = str(name).lower()
    p = [float(x) for x in params]
    if name == "h":
        return np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2.0)
    if name == "x":
        return np.array([[0, 1], [1, 0]], dtype=np.complex128)
    if name == "z":
        return np.array([[1, 0], [0, -1]], dtype=np.complex128)
    if name == "ry":
        th = p[0]
        c, s = math.cos(th / 2.0), math.sin(th / 2.0)
        return np.array([[c, -s], [s, c]], dtype=np.complex128)
    if name == "rzz":
        th = p[0]
        e = complex(math.cos(th / 2.0), math.sin(th / 2.0))
        return np.diag(np.array([np.conj(e), e, e, np.conj(e)], dtype=np.complex128))
    if name in ("cp", "cphase"):
        phi = p[0]
        return np.diag(np.array([1, 1, 1, complex(math.cos(phi), math.sin(phi))], dtype=np.complex128))
    if name == "cz":
        return np.diag(np.array([1, 1, 1, -1], dtype=np.complex128))
    if name in ("cx", "cnot"):
        return np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=np.complex128)
    if name == "swap":
        return np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)
    raise ValueError(f"unsupported gate {name!r}")


def quimb_gate(U: np.ndarray, nq: int) -> np.ndarray:
    U = np.asarray(U, dtype=np.complex128)
    if int(nq) == 1:
        return U
    perm = bitrev_perm(int(nq))
    return U[np.ix_(perm, perm)]


def gate_list_dense(n: int, gates: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Exact little-endian statevector from |0> under a gate-spec list."""
    vec = np.zeros(1 << int(n), dtype=np.complex128)
    vec[0] = 1.0
    for g in gates:
        U = gate_matrix(g["name"], g.get("params", []))
        vec = little_apply(int(n), U, g["qubits"], vec)
    return vec


def probs_from_little(vec: np.ndarray) -> np.ndarray:
    return probabilities(vec, normalize_in=True)


# ---------------------------------------------------------------------------
# Process / environment metadata
# ---------------------------------------------------------------------------

def rss_info() -> Dict[str, Any]:
    out: Dict[str, Any] = {"rss_mb": None, "peak_rss_mb": None}
    try:
        import psutil

        mi = psutil.Process(os.getpid()).memory_info()
        out["rss_mb"] = round(float(mi.rss) / 2 ** 20, 3)
        pw = getattr(mi, "peak_wset", None)
        if pw:
            out["peak_rss_mb"] = round(float(pw) / 2 ** 20, 3)
    except Exception:
        pass
    if out["peak_rss_mb"] is None:
        try:
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb
            )
            if out["rss_mb"] is None:
                out["rss_mb"] = round(pmc.WorkingSetSize / 2 ** 20, 3)
            out["peak_rss_mb"] = round(pmc.PeakWorkingSetSize / 2 ** 20, 3)
        except Exception:
            pass
    return out


def platform_info() -> Dict[str, Any]:
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }


# ---------------------------------------------------------------------------
# Labeled tensor adapters (used by prepare_inputs; kept for auditability)
# ---------------------------------------------------------------------------

def ttn_labeled(ttn: Any):
    n = int(ttn.n_qubits)
    tensors = []
    for idx, t in enumerate(ttn.tensors):
        arr = np.asarray(t, dtype=np.complex128)
        if idx == ttn.root:
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            inds = [("bond", ttn.left[idx]), ("bond", ttn.right[idx])]
        elif ttn.is_leaf[idx]:
            inds = [("bond", idx), ("phys", int(ttn.leaf_site[idx]))]
        else:
            inds = [("bond", idx), ("bond", ttn.left[idx]), ("bond", ttn.right[idx])]
        tensors.append((idx, arr, inds))
    output = [("phys", q) for q in range(n)]
    return tensors, output


def peps_labeled(peps: Any):
    tensors = []
    for x in range(peps.Lx):
        for y in range(peps.Ly):
            t = np.asarray(peps.tensors[peps._site(x, y)], dtype=np.complex128)
            labels, axes_keep = peps._internal_labels(x, y)
            drop = tuple(ax for ax in range(5) if ax not in axes_keep)
            arr = np.squeeze(t, axis=drop) if drop else t
            tensors.append(((x, y), arr, list(labels)))
    output = [("p", x, y) for x in range(peps.Lx) for y in range(peps.Ly)]
    return tensors, output


def peps3d_labeled(peps3d: Any):
    tensors = []
    for x in range(peps3d.Lx):
        for y in range(peps3d.Ly):
            for z in range(peps3d.Lz):
                t = np.asarray(peps3d.tensors[peps3d._site(x, y, z)], dtype=np.complex128)
                labels, axes_keep = peps3d._internal_labels(x, y, z)
                drop = tuple(ax for ax in range(7) if ax not in axes_keep)
                arr = np.squeeze(t, axis=drop) if drop else t
                tensors.append(((x, y, z), arr, list(labels)))
    output = [
        ("p", x, y, z)
        for x in range(peps3d.Lx)
        for y in range(peps3d.Ly)
        for z in range(peps3d.Lz)
    ]
    return tensors, output


def mera_labeled(mera: Any):
    net = mera._build_network()
    tensors = [
        (name, np.asarray(net.tensors[name], dtype=np.complex128), list(net.inds[name]))
        for name in net.tensors
    ]
    output = [("phys", q) for q in range(int(mera.n_qubits))]
    return tensors, output


def label_to_str(lab: Any) -> str:
    if isinstance(lab, (tuple, list)):
        return ":".join(str(x) for x in lab)
    return str(lab)


def stringify_labeled(tensors, output_inds):
    str_tensors = []
    for k, (name, data, inds) in enumerate(tensors):
        str_tensors.append([str(name), np.asarray(data, dtype=np.complex128), [label_to_str(x) for x in inds]])
    return str_tensors, [label_to_str(x) for x in output_inds]


def heisenberg_terms(n: int, coupling: float = 0.25) -> Dict[str, float]:
    n = int(n)
    terms: Dict[str, float] = {}
    for i in range(n - 1):
        for p in ("X", "Y", "Z"):
            label = ["I"] * n
            label[i] = p
            label[i + 1] = p
            terms["".join(label)] = float(coupling)
    return terms


def tfim_terms(n: int, zz: float = 1.0, x: float = 0.5) -> Dict[str, float]:
    n = int(n)
    terms: Dict[str, float] = {}
    for i in range(n):
        label = ["I"] * n
        label[i] = "X"
        terms["".join(label)] = float(x)
    for i in range(n - 1):
        label = ["I"] * n
        label[i] = "Z"
        label[i + 1] = "Z"
        terms["".join(label)] = float(zz)
    return terms


# ---------------------------------------------------------------------------
# Correctness check evaluation (shared by worker/orchestrator/report)
# ---------------------------------------------------------------------------

def evaluate_check(metrics: Dict[str, Any], check: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Evaluate one manifest check against a metrics dictionary."""
    metric_name = str(check["metric"])
    op = str(check["op"])
    tol = float(check.get("tol", 0.0))
    ref = check.get("ref", None)
    detail: Dict[str, Any] = {
        "metric": metric_name,
        "op": op,
        "tol": tol,
        "ref": ref,
        "value": None,
        "passed": False,
    }
    if metric_name not in metrics:
        detail["error"] = f"missing metric {metric_name!r}"
        return False, detail
    raw = metrics[metric_name]
    detail["value"] = raw
    try:
        if op == "eq_bool":
            if not isinstance(raw, bool):
                raise TypeError(f"expected bool metric, got {type(raw).__name__}")
            ok = bool(raw) == bool(ref)
        else:
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError("non-finite metric value")
            if op == "abs_diff_le":
                ok = abs(val - float(ref)) <= tol
            elif op == "abs_le":
                ok = abs(val) <= tol
            elif op == "le":
                ok = val <= tol
            elif op == "ge":
                ok = val >= tol
            elif op == "rel_diff_le":
                refv = float(ref)
                denom = max(abs(refv), 1e-300)
                ok = abs(val - refv) / denom <= tol
            elif op == "abs_diff_ge":
                ok = abs(val - float(ref)) >= tol
            else:
                raise ValueError(f"unknown check op {op!r}")
    except Exception as exc:  # noqa: BLE001
        detail["error"] = f"{type(exc).__name__}: {exc}"
        return False, detail
    detail["passed"] = bool(ok)
    return bool(ok), detail


def evaluate_checks(row: Dict[str, Any], metrics: Dict[str, Any], label: str = "") -> Tuple[bool, List[Dict[str, Any]], str]:
    """Evaluate all checks of a manifest row. Returns (all_ok, details, failure_summary)."""
    details: List[Dict[str, Any]] = []
    failures: List[str] = []
    for check in row.get("checks", []):
        ok, detail = evaluate_check(metrics, check)
        detail["phase"] = label
        details.append(detail)
        if not ok:
            failures.append(
                f"{check['metric']}: value={detail.get('value')!r} op={check['op']} "
                f"tol={check['tol']} ref={check.get('ref')!r}"
            )
    return (len(failures) == 0), details, "; ".join(failures)


def verify_inputs(manifest: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Verify every prepared input file against the manifest SHA-256 table."""
    problems: List[str] = []
    table = manifest.get("inputs_sha256", {})
    for rel, expected in table.items():
        path = INPUTS_DIR / rel
        if not path.is_file():
            problems.append(f"missing input file {rel}")
            continue
        actual = sha256_file(path)
        if actual != expected:
            problems.append(f"sha256 mismatch for {rel}: {actual} != {expected}")
    return (len(problems) == 0), problems
