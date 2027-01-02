"""CUDA execution engine for the WarpQ master extension (``warpq_master_v2_ext``).

Validating wrappers around the five C++ entry points of the compiled
extension.  PyTorch is imported lazily, so importing this module works on
machines without torch; only calling a GPU function requires a CUDA build.

Qubit and gate conventions (identical to the WarpQ CUDA kernels)
-----------------------------------------------------------------
* Basis-state index ``idx`` stores qubit ``q`` in bit ``q`` (qubit 0 is the
  least-significant bit).
* ``RY(t) = [[cos(t/2), -sin(t/2)], [sin(t/2), cos(t/2)]]``,
  ``RZ(t) = diag(e^{-i t/2}, e^{+i t/2})``,
  ``RX(t) = [[cos(t/2), -i sin(t/2)], [-i sin(t/2), cos(t/2)]]``,
  standard ``H``, ``X``, ``Y``, ``Z``,
  ``CX(control, target)``, ``CZ = diag(1, 1, 1, -1)`` and
  ``RZZ(t) = exp(-i t/2 * Z (x) Z)``.
* A Pauli term is encoded as bit masks: ``xmask`` marks qubits carrying X or
  Y, ``zmask`` marks qubits carrying Z or Y, and ``ycnt`` is the number of Y
  factors (only ``ycnt mod 4`` enters the kernel).
* All arithmetic is single precision (``float32`` / ``complex64``).  This is
  not a float64 reference simulator: measured drift versus float64 was
  ~4e-6..8e-5 up to n=24 and ~8e-4 at n=26-28 on the T4 audit.
* The extension keeps persistent GPU workspaces between calls (``g_v6_
  workspace`` for ``cz_ring_forward`` above 12 qubits, ``g_workspace_buf``
  for ``execute_generic`` above 12 qubits).  They stay allocated for the
  lifetime of the process.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from enum import IntEnum
from typing import Any

import numpy as np

from ._runtime import import_torch, require_int, require_real, resolve_device
from .extension import load_extension

__all__ = [
    "OpCode",
    "encode_ops",
    "encode_pauli_sum",
    "cz_ring_forward",
    "cz_ring_adjoint",
    "execute_generic",
    "cz_ring_chunk",
    "z_sum_chunk",
]

_OP_NAMES = {
    "h": 0,
    "x": 1,
    "y": 2,
    "z": 3,
    "rx": 4,
    "ry": 5,
    "rz": 6,
    "cx": 7,
    "cz": 8,
    "rzz": 9,
}
_PARAMETRIC = frozenset({4, 5, 6, 9})
_TWO_QUBIT = frozenset({7, 8, 9})
_MIN_QUBITS_RING = 5
_MAX_QUBITS_RING = 28
_MAX_QUBITS_ADJOINT = 11
_MAX_QUBITS_GENERIC = 30
_MAX_PAULI_QUBIT = 29
_MAX_CHUNK_QUBITS = 62

_PAULI_TOKEN = re.compile(r"\s*([XYZIxyz])\s*(\d*)")


class OpCode(IntEnum):
    """Bytecode opcodes understood by :func:`execute_generic`."""

    H = 0
    X = 1
    Y = 2
    Z = 3
    RX = 4
    RY = 5
    RZ = 6
    CX = 7
    CZ = 8
    RZZ = 9


def _coerce_op(op: object, index: int) -> int:
    if isinstance(op, OpCode):
        return int(op)
    if isinstance(op, str):
        key = op.strip().lower()
        if key not in _OP_NAMES:
            raise ValueError(
                f"gate {index}: unknown gate name {op!r}; expected one of {sorted(_OP_NAMES)}"
            )
        return _OP_NAMES[key]
    code = require_int(op, f"gate {index} opcode")
    if not 0 <= code <= 9:
        raise ValueError(f"gate {index}: opcode must be in [0, 9], got {code}")
    return code


def encode_ops(gates: Iterable[Sequence[Any]]) -> np.ndarray:
    """Encode a gate list into the ``[G, 4]`` int32 bytecode matrix.

    Each gate is a 4-sequence ``(op, q0, q1, pidx)``:

    * ``op`` -- :class:`OpCode`, its integer value, or a case-insensitive gate
      name (``h x y z rx ry rz cx cz rzz``),
    * ``q0`` -- first qubit index (``>= 0``),
    * ``q1`` -- second qubit index for ``cx``/``cz``/``rzz``; use ``None`` or
      ``-1`` for one-qubit gates,
    * ``pidx`` -- parameter-column index for ``rx``/``ry``/``rz``/``rzz``
      (required, ``>= 0``); use ``None`` or ``-1`` for fixed gates.

    Returns
    -------
    numpy.ndarray
        ``int32`` array of shape ``(G, 4)``.  Qubit bounds are checked later by
        :func:`execute_generic` because they depend on ``n_qubits``.
    """
    rows: list[list[int]] = []
    for index, gate in enumerate(gates):
        if isinstance(gate, (str, bytes)) or not isinstance(gate, Sequence):
            raise TypeError(f"gate {index} must be a 4-sequence (op, q0, q1, pidx)")
        if len(gate) != 4:
            raise ValueError(
                f"gate {index} must have 4 entries (op, q0, q1, pidx), got {len(gate)}"
            )
        raw_op, raw_q0, raw_q1, raw_pidx = gate
        op = _coerce_op(raw_op, index)
        q0 = require_int(raw_q0, f"gate {index} q0")
        if q0 < 0:
            raise ValueError(f"gate {index}: q0 must be >= 0, got {q0}")
        if op in _TWO_QUBIT:
            if raw_q1 is None:
                raise ValueError(f"gate {index} ({OpCode(op).name}) requires a second qubit q1")
            q1 = require_int(raw_q1, f"gate {index} q1")
            if q1 < 0:
                raise ValueError(f"gate {index}: q1 must be >= 0, got {q1}")
            if q1 == q0:
                raise ValueError(
                    f"gate {index} ({OpCode(op).name}) needs distinct qubits, got q0=q1={q0}"
                )
        else:
            q1 = -1
            if raw_q1 is not None:
                provided = require_int(raw_q1, f"gate {index} q1")
                if provided != -1:
                    raise ValueError(
                        f"gate {index} ({OpCode(op).name}) is a one-qubit gate; "
                        f"q1 must be None or -1, got {provided}"
                    )
        if op in _PARAMETRIC:
            if raw_pidx is None:
                raise ValueError(
                    f"gate {index} ({OpCode(op).name}) requires a parameter index pidx"
                )
            pidx = require_int(raw_pidx, f"gate {index} pidx")
            if pidx < 0:
                raise ValueError(f"gate {index} ({OpCode(op).name}) requires pidx >= 0, got {pidx}")
        else:
            pidx = -1
            if raw_pidx is not None:
                provided = require_int(raw_pidx, f"gate {index} pidx")
                if provided != -1:
                    raise ValueError(
                        f"gate {index} ({OpCode(op).name}) is not parameterized; "
                        f"pidx must be None or -1, got {provided}"
                    )
        rows.append([op, q0, q1, pidx])
    return np.asarray(rows, dtype=np.int32).reshape(len(rows), 4)


def _validate_ops_matrix(ops: np.ndarray) -> np.ndarray:
    arr = np.asarray(ops)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"encoded ops must have shape (G, 4), got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"encoded ops must have an integer dtype, got {arr.dtype}")
    arr = np.ascontiguousarray(arr, dtype=np.int32)
    if arr.shape[0]:
        codes = arr[:, 0]
        if int(codes.min()) < 0 or int(codes.max()) > 9:
            raise ValueError("encoded ops contain opcodes outside [0, 9]")
        if int(arr[:, 1].min()) < 0 or int(arr[:, 2].min()) < -1:
            raise ValueError("encoded ops contain invalid qubit indices")
        two = np.isin(codes, (7, 8, 9))
        if np.any(two):
            if int(arr[two, 2].min()) < 0:
                raise ValueError("two-qubit gates require q1 >= 0")
            if np.any(arr[two, 1] == arr[two, 2]):
                raise ValueError("two-qubit gates require distinct q0 and q1")
        if np.any(arr[~two, 2] != -1):
            raise ValueError("one-qubit gates must store q1 = -1")
        param = np.isin(codes, (4, 5, 6, 9))
        if np.any(arr[param, 3] < 0):
            raise ValueError("parameterized gates require pidx >= 0")
        if np.any(arr[~param, 3] != -1):
            raise ValueError("non-parameterized gates must store pidx = -1")
        if int(arr[:, 3].min()) < -1:
            raise ValueError("encoded ops contain invalid parameter indices")
    return arr


def _parse_pauli_label(label: object, index: int, n_qubits: int | None) -> tuple[int, int, int]:
    if not isinstance(label, str):
        raise TypeError(
            f"term {index}: label must be a string like 'Z0 Z1', got {type(label).__name__}"
        )
    text = label.strip()
    if not text or text.lower() == "i":
        return 0, 0, 0
    xmask = zmask = ycnt = 0
    seen = 0
    position = 0
    while position < len(text):
        match = _PAULI_TOKEN.match(text, position)
        if match is None:
            raise ValueError(
                f"term {index}: cannot parse Pauli label {label!r} at position {position}"
            )
        symbol = match.group(1).upper()
        digits = match.group(2)
        if symbol == "I":
            if digits:
                raise ValueError(
                    f"term {index}: identity 'I' must not carry a qubit index in {label!r}"
                )
            position = match.end()
            continue
        if not digits:
            raise ValueError(f"term {index}: Pauli {symbol} needs a qubit index in {label!r}")
        q = int(digits)
        if q > _MAX_PAULI_QUBIT:
            raise ValueError(f"term {index}: qubit index must be <= {_MAX_PAULI_QUBIT}, got {q}")
        if n_qubits is not None and q >= n_qubits:
            raise ValueError(f"term {index}: qubit {q} is outside n_qubits={n_qubits}")
        bit = 1 << q
        if seen & bit:
            raise ValueError(f"term {index}: qubit {q} appears more than once in {label!r}")
        seen |= bit
        if symbol == "X":
            xmask |= bit
        elif symbol == "Z":
            zmask |= bit
        else:  # Y
            xmask |= bit
            zmask |= bit
            ycnt += 1
        position = match.end()
    return xmask, zmask, ycnt


def _real_coeff(value: object, index: int) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, complex, np.integer, np.floating, np.complexfloating)
    ):
        raise TypeError(
            f"term {index}: coefficient must be a real number, got {type(value).__name__}"
        )
    number = complex(value)
    if number.imag != 0.0:
        raise ValueError(
            f"term {index}: coefficient must be real, got imaginary part {number.imag!r}"
        )
    return require_real(number.real, f"term {index} coefficient")


def encode_pauli_sum(
    terms: Mapping[str, Any] | Iterable[Sequence[Any]],
    *,
    n_qubits: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode a weighted Pauli sum into the four mask arrays of the kernel.

    Parameters
    ----------
    terms
        Either a mapping ``{label: coefficient}`` or an iterable of
        ``(label, coefficient)`` pairs.  A label is whitespace-separated Pauli
        tokens such as ``"Z0 Z1"`` (``"Z0Z1"`` also parses); ``""`` or ``"I"``
        is the identity.  Coefficients must be finite real numbers (complex
        values are accepted only when the imaginary part is exactly zero).
        A qubit may not appear twice within one term.
    n_qubits
        If given, every label qubit must be ``< n_qubits``.

    Returns
    -------
    (coeffs, xmask, zmask, ycnt)
        ``float32 [M]`` and three ``int32 [M]`` arrays, ready to pass (or be
        passed as the encoded tuple) to :func:`execute_generic`.
    """
    if isinstance(terms, Mapping):
        items = list(terms.items())
    else:
        items = []
        for index, item in enumerate(terms):
            if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 2:
                raise TypeError(f"term {index} must be a (label, coefficient) pair")
            items.append((item[0], item[1]))
    if n_qubits is not None:
        n_qubits = require_int(n_qubits, "n_qubits")
        if n_qubits < 1:
            raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
    coeffs: list[float] = []
    xm_list: list[int] = []
    zm_list: list[int] = []
    yc_list: list[int] = []
    for index, (label, coeff) in enumerate(items):
        c = _real_coeff(coeff, index)
        xm, zm, yc = _parse_pauli_label(label, index, n_qubits)
        coeffs.append(c)
        xm_list.append(xm)
        zm_list.append(zm)
        yc_list.append(yc)
    return (
        np.asarray(coeffs, dtype=np.float32),
        np.asarray(xm_list, dtype=np.int32),
        np.asarray(zm_list, dtype=np.int32),
        np.asarray(yc_list, dtype=np.int32),
    )


def _shape_of(value: object) -> tuple[int, ...]:
    shape = getattr(value, "shape", None)
    if shape is not None:
        return tuple(int(dim) for dim in shape)
    return tuple(int(dim) for dim in np.asarray(value).shape)


def _validate_batch_shape(
    ry_shape: tuple[int, ...],
    rz_shape: tuple[int, ...],
    *,
    fn_name: str,
    max_n: int,
    min_n: int = _MIN_QUBITS_RING,
) -> tuple[bool, int, int, int]:
    if ry_shape != rz_shape:
        raise ValueError(
            f"{fn_name}: theta_ry and theta_rz must have the same shape, "
            f"got {ry_shape} and {rz_shape}"
        )
    if len(ry_shape) == 2:
        squeeze = True
        layers, n_qubits = ry_shape
        batch = 1
    elif len(ry_shape) == 3:
        squeeze = False
        batch, layers, n_qubits = ry_shape
    else:
        raise ValueError(f"{fn_name}: expected theta shape [L, N] or [B, L, N], got {ry_shape}")
    if batch < 1:
        raise ValueError(f"{fn_name}: batch size must be >= 1, got B={batch}")
    if layers < 1:
        raise ValueError(f"{fn_name}: layer count must be >= 1, got L={layers}")
    if not min_n <= n_qubits <= max_n:
        raise ValueError(f"{fn_name}: supports N in [{min_n}, {max_n}] qubits, got N={n_qubits}")
    return squeeze, batch, layers, n_qubits


def _validate_real_numeric(value: object, name: str) -> None:
    if hasattr(value, "detach") and hasattr(value, "dtype"):
        text = str(value.dtype)
        if "complex" in text or "bool" in text:
            raise TypeError(f"{name} must be real numeric, got tensor dtype {value.dtype}")
        return
    arr = np.asarray(value)
    if not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
        raise TypeError(f"{name} must be a real numeric array, got dtype {arr.dtype}")


def _to_cuda_float(torch: Any, value: object, name: str, device: Any) -> Any:
    _validate_real_numeric(value, name)
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device, dtype=torch.float32).contiguous()
    arr = np.asarray(value)
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device)


def _ring_operands(
    theta_ry: object,
    theta_rz: object,
    device: Any,
    *,
    fn_name: str,
    max_n: int,
) -> tuple[Any, Any, Any, Any, bool]:
    squeeze, _, _, _ = _validate_batch_shape(
        _shape_of(theta_ry),
        _shape_of(theta_rz),
        fn_name=fn_name,
        max_n=max_n,
    )
    dev = resolve_device(device)
    torch = import_torch()
    ry = _to_cuda_float(torch, theta_ry, "theta_ry", dev)
    rz = _to_cuda_float(torch, theta_rz, "theta_rz", dev)
    if squeeze:
        ry = ry.unsqueeze(0)
        rz = rz.unsqueeze(0)
    return torch, dev, ry, rz, squeeze


def cz_ring_forward(theta_ry: Any, theta_rz: Any, *, device: Any = None) -> Any:
    """Evaluate the ring-CZ ansatz ``<sum_i Z_i>`` for a batch of circuits.

    The ansatz has ``L`` layers; each layer applies ``RY(theta_ry[l, q])``
    then ``RZ(theta_rz[l, q])`` on every qubit ``q`` followed by ``CZ`` on
    the ring edges ``(q, q + 1)`` for ``q = 0..N-2`` and the closing edge
    ``(N - 1, 0)``.

    Parameters
    ----------
    theta_ry, theta_rz
        ``float`` tensors/arrays of shape ``[B, L, N]`` or ``[L, N]``
        (treated as ``B = 1``), ``5 <= N <= 28``.  Inputs are cast to
        ``float32`` and moved to the CUDA device.
    device
        Optional CUDA device (e.g. ``"cuda:0"``); defaults to the current one.

    Returns
    -------
    torch.Tensor
        ``float32`` on the CUDA device, shape ``[B]`` (or a 0-d scalar tensor
        when the input was ``[L, N]``).

    Notes
    -----
    * For ``N > 12`` the kernel uses a persistent static GPU workspace
      (``B * 2**N * 8`` bytes, never freed by the extension).
    * Single precision with ``--use_fast_math``: audit parity versus float64
      was ~4e-6..8e-5 for ``N <= 24`` and ~8e-4 at ``N = 26..28``.
    """
    torch, dev, ry, rz, squeeze = _ring_operands(
        theta_ry, theta_rz, device, fn_name="cz_ring_forward", max_n=_MAX_QUBITS_RING
    )
    ext = load_extension()
    with torch.cuda.device(dev):
        out = ext.warpq_v6_forward(ry, rz)
    return out[0] if squeeze else out


def cz_ring_adjoint(theta_ry: Any, theta_rz: Any, *, device: Any = None) -> tuple[Any, Any, Any]:
    """Return ``(value, grad_ry, grad_rz)`` via the fused CUDA adjoint kernel.

    Same ansatz and input shapes as :func:`cz_ring_forward`, but only
    ``5 <= N <= 11`` is supported (shared-memory adjoint kernel).

    Returns
    -------
    (value, grad_ry, grad_rz)
        ``float32`` CUDA tensors.  For ``[B, L, N]`` input the shapes are
        ``[B]``, ``[B, L, N]``, ``[B, L, N]``; for ``[L, N]`` input they are
        ``()``, ``[L, N]``, ``[L, N]``.
    """
    torch, dev, ry, rz, squeeze = _ring_operands(
        theta_ry, theta_rz, device, fn_name="cz_ring_adjoint", max_n=_MAX_QUBITS_ADJOINT
    )
    ext = load_extension()
    with torch.cuda.device(dev):
        value, grad_ry, grad_rz = ext.warpq_cuda_adjoint(ry, rz)
    if squeeze:
        return value[0], grad_ry[0], grad_rz[0]
    return value, grad_ry, grad_rz


def _is_encoded_pauli(terms: object) -> bool:
    return (
        isinstance(terms, (tuple, list))
        and len(terms) == 4
        and all(isinstance(part, np.ndarray) or hasattr(part, "detach") for part in terms)
    )


def _to_cpu_numpy(value: object) -> np.ndarray:
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        return np.asarray(value.detach().cpu().numpy())
    return np.asarray(value)


def _validate_pauli_arrays(
    parts: tuple[Any, Any, Any, Any] | Sequence[Any], n_qubits: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(parts) != 4:
        raise ValueError("encoded Pauli terms must be a 4-tuple (coeffs, xmask, zmask, ycnt)")
    coeffs = _to_cpu_numpy(parts[0])
    xm = _to_cpu_numpy(parts[1])
    zm = _to_cpu_numpy(parts[2])
    yc = _to_cpu_numpy(parts[3])
    for arr, name in (
        (coeffs, "pauli coeffs"),
        (xm, "pauli xmask"),
        (zm, "pauli zmask"),
        (yc, "pauli ycnt"),
    ):
        if arr.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    count = coeffs.shape[0]
    if xm.shape[0] != count or zm.shape[0] != count or yc.shape[0] != count:
        raise ValueError("pauli arrays must all have the same length")
    if np.iscomplexobj(coeffs) or not (
        np.issubdtype(coeffs.dtype, np.floating) or np.issubdtype(coeffs.dtype, np.integer)
    ):
        raise TypeError(f"pauli coeffs must be real numeric, got dtype {coeffs.dtype}")
    coeffs = np.ascontiguousarray(coeffs, dtype=np.float32)
    if not np.all(np.isfinite(coeffs)):
        raise ValueError("pauli coeffs must be finite")
    for arr, name in ((xm, "pauli xmask"), (zm, "pauli zmask"), (yc, "pauli ycnt")):
        if not np.issubdtype(arr.dtype, np.integer):
            raise TypeError(f"{name} must have an integer dtype, got {arr.dtype}")
    xm = np.ascontiguousarray(xm, dtype=np.int32)
    zm = np.ascontiguousarray(zm, dtype=np.int32)
    yc = np.ascontiguousarray(yc, dtype=np.int32)
    if count:
        if int(xm.min()) < 0 or int(zm.min()) < 0 or int(yc.min()) < 0:
            raise ValueError("pauli masks and ycnt must be non-negative")
        limit = 1 << n_qubits
        if int(xm.max()) >= limit or int(zm.max()) >= limit:
            raise ValueError(f"pauli masks reference qubits outside [0, {n_qubits})")
    return coeffs, xm, zm, yc


def execute_generic(
    gates: Any,
    params: Any,
    pauli_terms: Any,
    n_qubits: int,
    *,
    device: Any = None,
) -> Any:
    """Run arbitrary gate bytecode and evaluate an arbitrary Pauli-sum expectation.

    Parameters
    ----------
    gates
        Either the output of :func:`encode_ops` (``int32`` array ``[G, 4]``) or
        an iterable accepted by :func:`encode_ops`.
    params
        Real tensor/array of shape ``[B, P]`` or ``[P]`` (treated as ``B = 1``).
        ``P`` may be ``0`` only as ``[B, 0]`` and only when no gate references
        a parameter.  Angles are used exactly as given (no implicit scaling).
    pauli_terms
        Either a weighted Pauli sum accepted by :func:`encode_pauli_sum` or a
        4-tuple ``(coeffs, xmask, zmask, ycnt)`` of arrays/tensors.
    n_qubits
        Number of qubits ``N``, ``1 <= N <= 30``.  ``N <= 12`` runs in shared
        memory (SRAM kernel); ``N > 12`` uses the persistent HBM workspace
        (``B * 2**N * 8`` bytes, never freed by the extension) with automatic
        low-11-qubit tile fusion.
    device
        Optional CUDA device; defaults to the current one.

    Returns
    -------
    torch.Tensor
        ``float32`` on the CUDA device, shape ``[B]`` (0-d scalar when
        ``params`` was 1-D).

    Notes
    -----
    The input state is ``|0...0>``.  Parameter indices ``pidx`` must satisfy
    ``pidx < P`` for every gate.  This is a single-precision engine.
    """
    n = require_int(n_qubits, "n_qubits")
    if not 1 <= n <= _MAX_QUBITS_GENERIC:
        raise ValueError(
            f"execute_generic supports N in [1, {_MAX_QUBITS_GENERIC}] qubits, got N={n}"
        )

    if isinstance(gates, np.ndarray):
        ops = _validate_ops_matrix(gates)
    else:
        ops = encode_ops(gates)
    if ops.shape[0]:
        if int(ops[:, 1].max()) >= n:
            raise ValueError(f"gate qubit index {int(ops[:, 1].max())} is outside n_qubits={n}")
        two = np.isin(ops[:, 0], (7, 8, 9))
        if np.any(two) and int(ops[two, 2].max()) >= n:
            raise ValueError(
                f"two-qubit gate index {int(ops[two, 2].max())} is outside n_qubits={n}"
            )

    params_shape = _shape_of(params)
    if len(params_shape) == 1:
        params_1d = True
        batch, n_params = 1, params_shape[0]
        if n_params < 1:
            raise ValueError(
                "1-D params must have at least one entry (shape [P]); "
                "use shape [B, 0] for parameter-free circuits"
            )
    elif len(params_shape) == 2:
        params_1d = False
        batch, n_params = params_shape
        if batch < 1:
            raise ValueError(f"batch size must be >= 1, got B={batch}")
        if n_params < 0:
            raise ValueError(f"parameter count must be >= 0, got P={n_params}")
    else:
        raise ValueError(f"params must have shape [P] or [B, P], got {params_shape}")
    _validate_real_numeric(params, "params")
    if ops.shape[0]:
        max_pidx = int(ops[:, 3].max())
        if max_pidx >= n_params:
            raise ValueError(f"gate parameter index {max_pidx} is out of range for P={n_params}")

    if _is_encoded_pauli(pauli_terms):
        coeffs_np, xm_np, zm_np, yc_np = _validate_pauli_arrays(pauli_terms, n)
    else:
        coeffs_np, xm_np, zm_np, yc_np = encode_pauli_sum(pauli_terms, n_qubits=n)

    dev = resolve_device(device)
    torch = import_torch()

    ops_cpu = torch.from_numpy(ops.copy())
    ops_gpu = ops_cpu.to(dev)

    if isinstance(params, torch.Tensor):
        params_cuda = params.detach().to(device=dev, dtype=torch.float32).contiguous()
    else:
        params_np = np.ascontiguousarray(np.asarray(params), dtype=np.float32)
        params_cuda = torch.from_numpy(params_np).to(dev)
    if params_1d:
        params_cuda = params_cuda.unsqueeze(0)
    if n_params == 0:
        params_cuda = torch.zeros((batch, 1), dtype=torch.float32, device=dev)

    pc = torch.from_numpy(coeffs_np).to(dev)
    px = torch.from_numpy(xm_np).to(dev)
    pz = torch.from_numpy(zm_np).to(dev)
    py = torch.from_numpy(yc_np).to(dev)

    ext = load_extension()
    with torch.cuda.device(dev):
        out = ext.warpq_execute_generic(ops_gpu, ops_cpu, params_cuda, pc, px, pz, py, int(n))
    return out[0] if params_1d else out


def _validate_chunk_inputs(state: object, base_offset: int, n_qubits: int) -> tuple[int, int]:
    base = require_int(base_offset, "base_offset")
    n = require_int(n_qubits, "n_qubits")
    if not 1 <= n <= _MAX_CHUNK_QUBITS:
        raise ValueError(f"n_qubits must be in [1, {_MAX_CHUNK_QUBITS}], got {n}")
    if base < 0:
        raise ValueError(f"base_offset must be >= 0, got {base}")
    if not hasattr(state, "data_ptr") or not hasattr(state, "is_cuda"):
        raise TypeError("state must be a torch.Tensor")
    return base, n


def _validate_chunk_tensor(torch: Any, state: Any, base: int, n: int) -> None:
    if not state.is_cuda:
        raise ValueError("state must be a CUDA tensor")
    if state.dtype != torch.complex64:
        raise TypeError(f"state must have dtype torch.complex64, got {state.dtype}")
    if state.dim() != 1 or not state.is_contiguous():
        raise ValueError("state must be a 1-D contiguous tensor holding one chunk")
    if base + state.numel() > (1 << n):
        raise ValueError(f"chunk [{base}, {base + state.numel()}) exceeds 2**{n} amplitudes")


def cz_ring_chunk(state: Any, base_offset: int, n_qubits: int) -> None:
    """Apply the CZ-ring sign in place to one contiguous ``complex64`` chunk.

    The chunk holds amplitudes at global state indices
    ``[base_offset, base_offset + state.numel())`` of an ``n_qubits``-qubit
    state vector; each amplitude receives the sign of the ring CZ circuit
    (``(-1) ** (#adjacent occupied pairs on the ring)``).  Low-level building
    block used by ``run_unified_dense``; exposed for testing/advanced use.
    """
    base, n = _validate_chunk_inputs(state, base_offset, n_qubits)
    torch = import_torch()
    _validate_chunk_tensor(torch, state, base, n)
    ext = load_extension()
    with torch.cuda.device(state.device):
        ext.warpq_cz_ring_chunk(state, int(base), int(n))


def z_sum_chunk(state: Any, base_offset: int, n_qubits: int) -> float:
    """Evaluate ``<sum_i Z_i>`` on one contiguous ``complex64`` chunk.

    Same indexing contract as :func:`cz_ring_chunk`.  Returns a Python float
    (the kernel accumulates in double precision).
    """
    base, n = _validate_chunk_inputs(state, base_offset, n_qubits)
    torch = import_torch()
    _validate_chunk_tensor(torch, state, base, n)
    ext = load_extension()
    with torch.cuda.device(state.device):
        return float(ext.warpq_z_sum_chunk(state, int(base), int(n)))
