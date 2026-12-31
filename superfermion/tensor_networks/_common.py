"""Shared utilities for the Superfermion tensor-network subpackage.

All tensor-network classes use the Superfermion little-endian convention for
state vectors: basis index ``i = sum_q s_q * 2**q`` (qubit 0 is the least
significant bit), and Pauli strings are written leftmost = qubit 0, matching
``superfermion.observables`` and ``RunResult.expectation``.

This module is additive: it does not import or modify existing Superfermion
internals beyond public helpers (gate matrices, observable containers).
"""

from __future__ import annotations

from typing import Any, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

try:  # opt_einsum is present in the benchmark environment; numpy is fallback
    import opt_einsum as _opt_einsum
except Exception:  # pragma: no cover
    _opt_einsum = None

PAULI_LETTERS = ("I", "X", "Y", "Z")
PAULI_CODES = {"I": 0, "X": 1, "Y": 2, "Z": 3}

# Squared Schmidt weight below which a removed singular value is treated as
# numerical noise rather than a genuine truncation event.  Zero-weight rank
# pruning is exact and does not increment truncation counters.
TRUNCATION_WEIGHT_TOL = 1e-14
_INF = float("inf")

_I2 = np.eye(2, dtype=np.complex128)
_X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
_Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
_Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
_PAULI_MATS = (_I2, _X2, _Y2, _Z2)


def pauli_matrix(code: Any) -> np.ndarray:
    """Return the 2x2 matrix for a Pauli code (0..3) or letter ('I','X','Y','Z').

    Invalid letters, non-integer values, and codes outside ``0..3`` raise
    :class:`ValueError` with the accepted spellings.
    """
    if isinstance(code, str):
        key = code.upper()
        if key not in PAULI_CODES:
            raise ValueError(
                f"invalid Pauli letter {code!r}; accepted letters are "
                f"{PAULI_LETTERS}"
            )
        return _PAULI_MATS[PAULI_CODES[key]]
    if isinstance(code, (bool, np.bool_)) or not isinstance(code, (int, np.integer)):
        raise ValueError(
            f"invalid Pauli code {code!r}; expected a letter in {PAULI_LETTERS} "
            "or an integer in 0..3 (0=I, 1=X, 2=Y, 3=Z)"
        )
    idx = int(code)
    if idx < 0 or idx > 3:
        raise ValueError(
            f"invalid Pauli code {code!r}; integer codes must be in 0..3 "
            "(0=I, 1=X, 2=Y, 3=Z)"
        )
    return _PAULI_MATS[idx]


# ---------------------------------------------------------------------------
# Little-endian tensor <-> vector helpers
# ---------------------------------------------------------------------------

def vec_to_tensor(vec: np.ndarray, n_qubits: int) -> np.ndarray:
    """Reshape a little-endian state vector into a rank-n tensor.

    The returned tensor has shape ``(2,) * n_qubits`` with **axis q = qubit q**
    (axis 0 is qubit 0, not the most significant bit).
    """
    vec = np.asarray(vec, dtype=np.complex128).reshape(-1)
    if vec.size != 2 ** n_qubits:
        raise ValueError(f"vector length {vec.size} != 2**{n_qubits}")
    t = vec.reshape((2,) * n_qubits)
    return np.transpose(t, tuple(range(n_qubits - 1, -1, -1)))


def tensor_to_vec(tensor: np.ndarray, n_qubits: int | None = None) -> np.ndarray:
    """Inverse of :func:`vec_to_tensor`: axes q = qubit q -> little-endian vector."""
    tensor = np.asarray(tensor, dtype=np.complex128)
    if n_qubits is None:
        n_qubits = tensor.ndim
    if tensor.shape != (2,) * n_qubits:
        raise ValueError(
            f"expected tensor shape {(2,) * n_qubits}, got {tensor.shape}"
        )
    return np.transpose(tensor, tuple(range(n_qubits - 1, -1, -1))).reshape(-1)


def basis_index(bit_tuple: Sequence[int]) -> int:
    """Little-endian integer for bits ordered (qubit 0, qubit 1, ...)."""
    return int(sum((int(b) & 1) << q for q, b in enumerate(bit_tuple)))


def bit_tuple(index: int, n_qubits: int) -> Tuple[int, ...]:
    """Bits (qubit 0, ..., qubit n-1) of a little-endian basis index."""
    return tuple((int(index) >> q) & 1 for q in range(n_qubits))


def counts_key_from_bits(bits: Sequence[int]) -> str:
    """Superfermion counts key: leftmost character is qubit n-1."""
    return "".join(str(int(b)) for b in reversed(bits))


def bits_from_counts_key(key: str) -> Tuple[int, ...]:
    """Inverse of :func:`counts_key_from_bits`."""
    return tuple(int(c) for c in reversed(key))


# ---------------------------------------------------------------------------
# Parameter / index validation helpers
# ---------------------------------------------------------------------------

def validate_qubit_indices(qubits: Any, n_qubits: int) -> List[int]:
    """Validate a sequence of qubit indices against ``[0, n_qubits)``.

    Rejects non-integer entries (including ``bool``), negative indices, and
    out-of-range indices with :class:`ValueError`.  Returns a plain list of
    Python ``int`` values.
    """
    # Hot-path fast lanes for plain lists/tuples of Python ints (gate loops
    # call this per gate); all other inputs take the fully generic checks.
    if type(qubits) is list or type(qubits) is tuple:
        items = qubits
    else:
        try:
            items = list(qubits)
        except TypeError as exc:
            raise ValueError(
                f"qubit indices must be a sequence of integers, got {qubits!r}"
            ) from exc
    n = n_qubits if type(n_qubits) is int else int(n_qubits)
    out: List[int] = []
    for item in items:
        if type(item) is int:
            q = item
        elif isinstance(item, (bool, np.bool_)) or not isinstance(
            item, (int, np.integer)
        ):
            raise ValueError(
                f"qubit index {item!r} must be an integer in [0, {n_qubits})"
            )
        else:
            q = int(item)
        if q < 0 or q >= n:
            raise ValueError(f"qubit index {q} out of range [0, {n_qubits})")
        out.append(q)
    return out


def validate_bond_cutoff(
    max_bond: int | None, cutoff: float
) -> Tuple[int | None, float]:
    """Validate truncation parameters (``max_bond`` >= 1, ``cutoff`` finite >= 0)."""
    if (
        type(max_bond) is int
        and max_bond >= 1
        and type(cutoff) is float
        and 0.0 <= cutoff < _INF
    ):
        # Fast lane for the dominant call pattern (valid int cap + finite
        # non-negative float budget); rejects nothing the slow path accepts.
        return max_bond, cutoff
    cap: int | None = None
    if max_bond is not None:
        if isinstance(max_bond, (bool, np.bool_)) or not isinstance(
            max_bond, (int, np.integer)
        ):
            raise ValueError(
                f"max_bond must be an integer >= 1 or None, got {max_bond!r}"
            )
        cap = int(max_bond)
        if cap < 1:
            raise ValueError(f"max_bond must be >= 1, got {max_bond!r}")
    if isinstance(cutoff, (bool, np.bool_)):
        raise ValueError(f"cutoff must be a finite number >= 0, got {cutoff!r}")
    try:
        cut = float(cutoff)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"cutoff must be a finite number >= 0, got {cutoff!r}"
        ) from exc
    if not np.isfinite(cut) or cut < 0.0:
        raise ValueError(f"cutoff must be a finite number >= 0, got {cutoff!r}")
    return cap, cut


def validate_prune_tol(prune_tol: float) -> float:
    """Validate ``prune_tol`` (finite, >= 0)."""
    if type(prune_tol) is float and 0.0 <= prune_tol < _INF:
        return prune_tol
    if isinstance(prune_tol, (bool, np.bool_)):
        raise ValueError(f"prune_tol must be a finite number >= 0, got {prune_tol!r}")
    try:
        tol = float(prune_tol)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"prune_tol must be a finite number >= 0, got {prune_tol!r}"
        ) from exc
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError(f"prune_tol must be a finite number >= 0, got {prune_tol!r}")
    return tol


# ---------------------------------------------------------------------------
# SVD truncation
# ---------------------------------------------------------------------------

def choose_schmidt_keep(
    s: np.ndarray,
    max_bond: int | None = None,
    cutoff: float = 0.0,
    *,
    prune_tol: float = 0.0,
) -> int:
    """Number of leading singular values to retain for a spectrum ``s``.

    ``prune_tol`` drops trailing values <= ``prune_tol * s[0]`` (always keeping
    at least one).  ``cutoff`` is a cumulative discarded-weight budget: the
    smallest prefix ``k >= 1`` is kept whose discarded squared singular weights
    satisfy ``sum(s[k:]**2) <= cutoff * sum(s**2)``.  ``max_bond`` caps the
    kept rank.  Parameters are expected to be pre-validated by the caller.
    """
    keep = int(s.size)
    if prune_tol and prune_tol > 0.0 and keep and s[0] > 0.0:
        threshold = float(prune_tol) * s[0]
        # singular values are sorted descending: avoid array work when the
        # smallest value already passes the pruning threshold
        if not (s[-1] > threshold):
            significant = int(np.count_nonzero(s > threshold))
            if significant < 1:
                significant = 1
            if significant < keep:
                keep = significant
    if cutoff and cutoff > 0.0 and keep:
        s2 = s * s
        total = float(np.sum(s2))
        if total > 0.0:
            budget = float(cutoff) * total
            target = total - budget
            prefix = np.cumsum(s2)
            idx = int(np.searchsorted(prefix, target, side="left"))
            keep_c = idx + 1
        else:
            keep_c = 1
        if keep_c < 1:
            keep_c = 1
        if keep_c < keep:
            keep = keep_c
    if max_bond is not None and int(max_bond) < keep:
        keep = int(max_bond)
    if keep < 1:
        keep = 1
    return keep


def svd_truncate(
    matrix: np.ndarray,
    max_bond: int | None = None,
    cutoff: float = 0.0,
    *,
    prune_tol: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """SVD with Schmidt-rank cap, discarded-weight budget, and accounting.

    Returns ``(U, S, Vh, dropped)`` where ``dropped = sum(S_discarded**2)``
    (absolute squared singular weight removed from the input matrix).  Real
    ``float64`` inputs stay ``float64`` (so real MPO tensors keep half the
    storage of ``complex128``); all other inputs are promoted to
    ``complex128``.

    ``cutoff`` is a cumulative discarded-weight budget: retain the smallest
    prefix of singular values whose discarded squared weight is at most
    ``cutoff * sum(s**2)`` (at least one value is always kept).  ``max_bond``
    must be ``>= 1`` or ``None`` and ``cutoff`` must be finite and ``>= 0``;
    invalid values raise :class:`ValueError`.

    ``prune_tol`` (default 0.0 preserves the historical behaviour) drops
    trailing singular values below ``prune_tol * s[0]``.  This removes
    numerical-zero slots produced by unitary routing SWAPs without affecting
    the exact Schmidt spectrum.
    """
    cap, cut = validate_bond_cutoff(max_bond, cutoff)
    tol = validate_prune_tol(prune_tol)
    if not (
        isinstance(matrix, np.ndarray)
        and matrix.dtype in (np.complex128, np.float64)
    ):
        matrix = np.asarray(matrix, dtype=np.complex128)
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    keep = choose_schmidt_keep(s, cap, cut, prune_tol=tol)
    if keep >= int(s.size):
        return u, s, vh, 0.0
    dropped = float(np.sum(s[keep:] ** 2))
    return u[:, :keep], s[:keep], vh[:keep, :], dropped


def is_unitary(u: np.ndarray, tol: float = 1e-10) -> bool:
    u = np.asarray(u, dtype=np.complex128)
    d = u.shape[0]
    return u.shape == (d, d) and np.allclose(u.conj().T @ u, np.eye(d), atol=tol)


def isometry_residual(
    tensor: np.ndarray,
    input_axes: Sequence[int],
    output_axes: Sequence[int],
) -> float:
    """Max abs deviation of sum_input conj(T) T from identity on output axes."""
    t = np.asarray(tensor, dtype=np.complex128)
    in_axes = tuple(input_axes)
    out_axes = tuple(output_axes)
    m = np.transpose(t, in_axes + out_axes)
    d_in = int(np.prod([t.shape[a] for a in in_axes])) if in_axes else 1
    d_out = int(np.prod([t.shape[a] for a in out_axes])) if out_axes else 1
    m = m.reshape(d_in, d_out)
    gram = m.conj().T @ m
    return float(np.max(np.abs(gram - np.eye(d_out)))) if d_out else 0.0


# ---------------------------------------------------------------------------
# Observable parsing (compatible with Superfermion observables)
# ---------------------------------------------------------------------------

def _codes_from_any(value: Any) -> List[int] | None:
    """Convert a Pauli label or code sequence to a list of 0..3 codes."""
    if isinstance(value, str):
        upper = value.upper()
        try:
            return [PAULI_CODES[ch] for ch in upper]
        except KeyError as exc:
            ch = str(exc.args[0])
            pos = upper.find(ch)
            raise ValueError(
                f"invalid Pauli character {ch!r} at position {pos} of {value!r}"
            ) from None
    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            return None
        items = value.tolist()
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return None
    if not items:
        return None
    codes: List[int] = []
    for item in items:
        if isinstance(item, (bool, np.bool_)):
            return None
        if isinstance(item, str) and len(item) == 1 and item.upper() in PAULI_CODES:
            codes.append(PAULI_CODES[item.upper()])
            continue
        if not isinstance(item, (int, np.integer)):
            return None
        if not 0 <= int(item) <= 3:
            return None
        codes.append(int(item))
    return codes


def _term_from_sequence_item(item: Any) -> Tuple[List[int], complex] | None:
    """Parse one ``(codes, re, im)`` / ``(label, coef)`` engine-style term."""
    if not isinstance(item, (list, tuple)) or len(item) not in (2, 3):
        return None
    head = item[0]
    codes = _codes_from_any(head)
    if codes is None:
        return None
    if len(item) == 2:
        try:
            coeff = complex(item[1])
        except (TypeError, ValueError):
            return None
        return codes, coeff
    try:
        return codes, complex(float(np.real(item[1])), float(np.real(item[2])))
    except (TypeError, ValueError):
        return None


def _parse_terms_raw(observable: Any) -> List[Tuple[List[int], complex]]:
    """Internal recursive observable parser."""
    # strings: single Pauli label, qubit 0 = leftmost
    if isinstance(observable, str):
        return [(_codes_from_any(observable), 1.0 + 0.0j)]

    # numpy integer code array -> one unit-weight term
    if isinstance(observable, np.ndarray) and observable.dtype.kind in "iu":
        codes = _codes_from_any(observable)
        if codes is not None:
            return [(codes, 1.0 + 0.0j)]

    # mappings {label: coeff}
    if isinstance(observable, Mapping):
        terms = []
        for label, coeff in observable.items():
            codes = _codes_from_any(label)
            if codes is None:
                raise TypeError(f"invalid Pauli label {label!r} in observable mapping")
            terms.append((codes, complex(coeff)))
        return terms

    # sequences: labels / objects / engine tuples
    if isinstance(observable, (list, tuple)):
        items = list(observable)
        if not items:
            return []
        # engine terms first
        engine = [_term_from_sequence_item(it) for it in items]
        if all(t is not None for t in engine):
            return [(c, v) for c, v in engine]  # type: ignore[misc]
        # list of labels / observable objects
        terms: List[Tuple[List[int], complex]] = []
        all_objects = True
        for it in items:
            if isinstance(it, str):
                terms.append((_codes_from_any(it), 1.0 + 0.0j))
            elif hasattr(it, "pauli_str") or hasattr(it, "terms") or isinstance(it, Mapping):
                terms.extend(_parse_terms_raw(it))
            else:
                all_objects = False
                break
        if all_objects:
            return terms
        raise TypeError(
            "Cannot convert observable sequence: expected Pauli labels, "
            "PauliString/SparsePauliOp terms, or engine form "
            f"[(paulis, coef_re, coef_im)]; got {[type(x).__name__ for x in items]}"
        )

    # single PauliString-like object
    if hasattr(observable, "pauli_str"):
        label = observable.pauli_str
        coeff = getattr(observable, "coeffs", getattr(observable, "coeff", 1.0))
        return [(_codes_from_any(label), complex(coeff))]

    # SparsePauliOp-like with ._terms list of (label, coeff)
    if hasattr(observable, "_terms") and not hasattr(observable, "terms"):
        terms = []
        for label, coeff in observable._terms:
            terms.append((_codes_from_any(label), complex(coeff)))
        return terms

    # Hamiltonian / SparsePauliOp-like with .terms
    if hasattr(observable, "terms"):
        terms = []
        for term in observable.terms:
            if hasattr(term, "pauli_str"):
                coeff = getattr(term, "coeffs", getattr(term, "coeff", 1.0))
                terms.append((_codes_from_any(term.pauli_str), complex(coeff)))
            elif isinstance(term, (tuple, list)) and len(term) >= 2:
                codes = _codes_from_any(term[0])
                if codes is None:
                    raise TypeError(f"cannot parse observable term {term!r}")
                terms.append((codes, complex(term[1])))
            elif isinstance(term, str):
                terms.append((_codes_from_any(term), 1.0 + 0.0j))
            else:
                raise TypeError(f"cannot parse observable term of type {type(term).__name__}")
        return terms

    # single engine tuple like (codes, re, im)
    single = _term_from_sequence_item(observable)
    if single is not None:
        return [single]

    raise TypeError(
        f"Cannot convert observable of type {type(observable).__name__}: "
        "expected str, dict, SparsePauliOp, PauliString, Hamiltonian, "
        "sequence of Pauli labels/objects, or Rust term list "
        "[(paulis, coef_re, coef_im)]."
    )


def parse_observable(
    observable: Any,
    n_qubits: int | None = None,
    *,
    check_width: bool = True,
) -> List[Tuple[Tuple[int, ...], complex]]:
    """Normalise any Superfermion observable spelling to ``[(codes, coeff)]``.

    ``codes[q]`` is the Pauli code on qubit ``q`` (0=I, 1=X, 2=Y, 3=Z);
    ``coeff`` is a Python complex.  If ``n_qubits`` is given, term widths are
    validated to match exactly (matching ``RunResult.expectation`` semantics).

    Accepted spellings:

    * ``str``: one Pauli label, leftmost character = qubit 0 (e.g. ``"XZ"``).
    * ``Mapping``: ``{label: coeff}`` (empty mapping produces no terms).
    * sequence of labels / PauliString-like / SparsePauliOp-like objects /
      mappings: each item contributes its term(s) with weight 1 for bare
      labels.
    * engine term tuples ``(codes, coeff)`` or ``(codes, re, im)`` where
      ``codes`` is a label string, a code sequence, or an integer code array.
    * a single PauliString-like or SparsePauliOp-like object, or a numpy
      integer code array (one unit-weight term).

    Ambiguity note: a 2-element sequence of Pauli labels such as
    ``("X", "Z")`` is interpreted as *two* single-qubit terms, not as one
    two-qubit label; pass the single string ``"XZ"`` for a two-qubit term.
    Empty mappings/sequences produce an empty term list (``MPO.from_pauli_terms``
    rejects observables with no terms).  Width validation is only performed
    when ``n_qubits`` is not ``None`` and ``check_width`` is true.
    """
    raw = _parse_terms_raw(observable)
    out: List[Tuple[Tuple[int, ...], complex]] = []
    for codes, coeff in raw:
        if n_qubits is not None and check_width and len(codes) != int(n_qubits):
            label = "".join(PAULI_LETTERS[c] for c in codes)
            raise ValueError(
                f"observable term {label!r} acts on {len(codes)} wire(s) but "
                f"{int(n_qubits)} qubit(s) are required (character 0 = qubit 0)."
            )
        out.append((tuple(codes), complex(coeff)))
    return out


def terms_to_labels(
    terms: Iterable[Tuple[Sequence[int], complex]]
) -> List[Tuple[str, complex]]:
    """Convert parsed terms to ``(label, coeff)`` for display / debugging."""
    return [("".join(PAULI_LETTERS[int(c)] for c in codes), complex(v)) for codes, v in terms]


# ---------------------------------------------------------------------------
# Dense state-vector Pauli application/expectation (for small-n paths)
# ---------------------------------------------------------------------------

def apply_two_qubit_axes(
    tensor: np.ndarray,
    U: np.ndarray,
    axis_a: int,
    axis_b: int,
) -> np.ndarray:
    """Apply a little-endian 2-qubit gate ``U`` to two axes of a tensor.

    ``U`` is indexed little-endian over ``(axis_a, axis_b)`` (bit 0 = axis_a,
    bit 1 = axis_b): ``U[o_a + 2*o_b, i_a + 2*i_b]``.  All other axes pass
    through untouched.  Implemented with string subscripts so it works for any
    tensor rank supported by ``numpy.einsum``.
    """
    T = np.asarray(tensor, dtype=np.complex128)
    U = np.asarray(U, dtype=np.complex128)
    if U.shape != (4, 4):
        raise ValueError(f"two-qubit gate must be 4x4, got {U.shape}")
    ndim = T.ndim
    if axis_a == axis_b or not (0 <= axis_a < ndim) or not (0 <= axis_b < ndim):
        raise ValueError(f"invalid gate axes ({axis_a}, {axis_b}) for rank {ndim}")
    letters_pool = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if ndim + 4 > len(letters_pool):
        raise ValueError(f"tensor rank {ndim} too large for einsum helper")
    base = list(letters_pool[:ndim])
    in_a, in_b = letters_pool[ndim], letters_pool[ndim + 1]
    out_a, out_b = letters_pool[ndim + 2], letters_pool[ndim + 3]
    sub_in = list(base)
    sub_in[axis_a] = in_a
    sub_in[axis_b] = in_b
    sub_out = list(base)
    sub_out[axis_a] = out_a
    sub_out[axis_b] = out_b
    U_t = U.reshape(2, 2, 2, 2)  # (o_b, o_a, i_b, i_a)
    sub_U = out_b + out_a + in_b + in_a
    return np.einsum(
        f"{''.join(sub_in)},{sub_U}->{''.join(sub_out)}",
        T,
        U_t,
        optimize=True,
    )


def apply_pauli_term_dense(
    vec: np.ndarray, codes: Sequence[int], n_qubits: int
) -> np.ndarray:
    """Apply a unit-weight Pauli string to a little-endian dense state vector."""
    v = np.asarray(vec, dtype=np.complex128).reshape(-1).copy()
    if v.size != 2 ** n_qubits:
        raise ValueError(f"vector length {v.size} != 2**{n_qubits}")
    if len(codes) != n_qubits:
        raise ValueError("Pauli string width must equal n_qubits")
    idx = np.arange(v.size, dtype=np.int64)
    # apply in reverse qubit order (operators on different qubits commute)
    for q in range(n_qubits - 1, -1, -1):
        code = int(codes[q])
        if code == 0:
            continue
        mask = 1 << q
        if code == 1:  # X
            v = v[idx ^ mask]
        elif code == 3:  # Z
            bits = (idx >> q) & 1
            v = v * (1.0 - 2.0 * bits)
        elif code == 2:  # Y: output phase i*(2*bit_out - 1), input flipped
            bits = (idx >> q) & 1
            v = v[idx ^ mask] * (1j * (2.0 * bits - 1.0))
        else:  # pragma: no cover
            raise ValueError(f"invalid Pauli code {code}")
    return v


def expectation_dense_terms(
    vec: np.ndarray,
    terms: Sequence[Tuple[Sequence[int], complex]],
    n_qubits: int,
) -> complex:
    """``<vec| sum_k c_k P_k |vec>`` for parsed terms."""
    v = np.asarray(vec, dtype=np.complex128).reshape(-1)
    total = 0.0 + 0.0j
    for codes, coeff in terms:
        if all(int(c) == 0 for c in codes):
            total += coeff * np.vdot(v, v)
            continue
        pv = apply_pauli_term_dense(v, codes, n_qubits)
        total += coeff * np.vdot(v, pv)
    return total


def apply_observable_dense(
    vec: np.ndarray,
    terms: Sequence[Tuple[Sequence[int], complex]],
    n_qubits: int,
) -> np.ndarray:
    """Return ``O |vec>`` for parsed terms."""
    v = np.asarray(vec, dtype=np.complex128).reshape(-1)
    out = np.zeros_like(v)
    for codes, coeff in terms:
        if all(int(c) == 0 for c in codes):
            out += coeff * v
        else:
            out += coeff * apply_pauli_term_dense(v, codes, n_qubits)
    return out


def real_if_close(value: complex, tol: float = 1e-10) -> float | complex:
    """Return a float when the imaginary part is negligible (Hermitian obs)."""
    value = complex(value)
    if abs(value.imag) <= tol * max(1.0, abs(value)):
        return float(value.real)
    return value


def sample_counts_from_probabilities(
    probs: np.ndarray, shots: int, n_qubits: int, seed: int | None = None
) -> dict[str, int]:
    """Sample measurement counts with Superfermion key ordering.

    Validates ``n_qubits >= 1``, ``probs.size == 2**n_qubits``, and a
    non-negative integer ``shots`` count before sampling; ``shots == 0``
    returns an empty dictionary.
    """
    if isinstance(n_qubits, (bool, np.bool_)) or not isinstance(
        n_qubits, (int, np.integer)
    ):
        raise ValueError(f"n_qubits must be an integer >= 1, got {n_qubits!r}")
    nq = int(n_qubits)
    if nq < 1:
        raise ValueError(f"n_qubits must be >= 1, got {n_qubits!r}")
    if isinstance(shots, (bool, np.bool_)):
        raise ValueError(f"shots must be a non-negative integer, got {shots!r}")
    if isinstance(shots, (int, np.integer)):
        n_shots = int(shots)
    elif isinstance(shots, (float, np.floating)) and float(shots).is_integer():
        n_shots = int(shots)
    else:
        raise ValueError(f"shots must be a non-negative integer, got {shots!r}")
    if n_shots < 0:
        raise ValueError(f"shots must be >= 0, got {shots!r}")
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    expected = 1 << nq
    if probs.size != expected:
        raise ValueError(
            f"probability vector length {probs.size} != 2**{nq} (n_qubits={nq})"
        )
    probs = np.clip(probs, 0.0, None)
    s = probs.sum()
    if s <= 0:
        raise ValueError("cannot sample from an all-zero probability distribution")
    if n_shots == 0:
        return {}
    probs = probs / s
    rng = np.random.default_rng(seed)
    draws = rng.choice(probs.size, size=n_shots, p=probs)
    counts: dict[str, int] = {}
    for i in draws:
        key = format(int(i), f"0{nq}b")
        counts[key] = counts.get(key, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Circuit gate extraction
# ---------------------------------------------------------------------------

def iter_circuit_gates(
    circuit: Any,
    params: Mapping[str, Any] | None = None,
    *,
    skip_measure: bool = True,
    skip_barrier: bool = True,
):
    """Yield ``(name, qubits, U_little)`` for each unitary gate of a circuit.

    ``U_little`` is indexed little-endian over the returned ``qubits`` list:
    bit ``i`` of the matrix index belongs to ``qubits[i]``.  This matches
    ``Circuit.to_unitary`` conventions and differs from
    ``GateRecord.to_unitary`` (which puts ``qubits[0]`` at the MSB), so the
    matrix is bit-reversed here.

    Measurement records are skipped (matching shots=0 unitary evolution);
    ``Reset`` raises ``NotImplementedError`` because a reset is not unitary.
    """
    if params:
        bind_params = dict(params)
        bind = getattr(circuit, "bind", None)
        if not callable(bind):
            raise TypeError(
                f"params were provided but circuit of type "
                f"{type(circuit).__name__} has no bind(params) method"
            )
        try:
            circuit = bind(bind_params)
        except Exception as exc:
            keys = ", ".join(sorted(str(k) for k in bind_params))
            raise ValueError(
                f"failed to bind circuit parameters ({keys!r}): {exc}"
            ) from exc
    gates = getattr(circuit, "_gates", None)
    if gates is None:
        raise TypeError("expected a superfermion.Circuit (with ._gates)")

    from superfermion.gates.matrices import gate_unitary_matrix

    for rec in gates:
        name = str(getattr(rec, "name", "")).lower()
        qubits = list(getattr(rec, "qubits", []))
        if name in ("barrier",):
            if skip_barrier:
                continue
            raise NotImplementedError("barrier gates are not tensor-network operations")
        if name in ("measure", "measure_all"):
            if skip_measure:
                continue
            raise NotImplementedError("measurement records are not unitary gates")
        if name == "reset":
            raise NotImplementedError(
                "Reset is a non-unitary channel and cannot be applied to a pure "
                "tensor network; use a density-matrix MPO or sample the circuit."
            )
        if name == "id":
            continue
        # unwrap symbolic parameters when bound; reject unbound symbols early
        raw_params = []
        for p in getattr(rec, "params", []) or []:
            if hasattr(p, "value"):
                p = p.value
            if hasattr(p, "name") and not isinstance(p, (int, float, np.number, complex)):
                raise ValueError(
                    f"unbound parameter {p!r}: pass params={{...}} when evolving a "
                    "symbolic circuit on a tensor network"
                )
            if isinstance(p, (bool, np.bool_)):
                raise ValueError(f"gate {name!r} parameter {p!r} must be a real number")
            try:
                p_complex = complex(p)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"gate {name!r} has non-numeric parameter {p!r}"
                ) from exc
            if abs(p_complex.imag) > 1e-12 * max(1.0, abs(p_complex.real)):
                raise ValueError(
                    f"gate {name!r} parameter {p!r} has a non-zero imaginary part; "
                    "tensor-network gate extraction requires real parameters"
                )
            raw_params.append(float(p_complex.real))
        matrix = getattr(rec, "matrix", None)
        try:
            local = gate_unitary_matrix(name.upper(), raw_params)
        except Exception as exc:
            if matrix is not None:
                local = np.asarray(matrix, dtype=np.complex128)
            else:
                raise NotImplementedError(
                    f"gate {name!r} is not supported by the tensor-network gate "
                    "extractor"
                ) from exc
        local = np.asarray(local, dtype=np.complex128)
        k = len(qubits)
        if local.shape != (2 ** k, 2 ** k):
            raise ValueError(
                f"gate {name!r} matrix shape {local.shape} does not match "
                f"{k} qubit(s)"
            )
        if k <= 1:
            u_little = local
        else:
            perm = np.array(
                [int(format(i, f"0{k}b")[::-1], 2) for i in range(2 ** k)],
                dtype=np.int64,
            )
            u_little = local[np.ix_(perm, perm)]
        yield name, qubits, u_little


__all__ = [
    "PAULI_LETTERS",
    "PAULI_CODES",
    "TRUNCATION_WEIGHT_TOL",
    "validate_qubit_indices",
    "validate_bond_cutoff",
    "validate_prune_tol",
    "choose_schmidt_keep",
    "pauli_matrix",
    "vec_to_tensor",
    "tensor_to_vec",
    "basis_index",
    "bit_tuple",
    "counts_key_from_bits",
    "bits_from_counts_key",
    "svd_truncate",
    "is_unitary",
    "isometry_residual",
    "parse_observable",
    "terms_to_labels",
    "apply_two_qubit_axes",
    "apply_pauli_term_dense",
    "expectation_dense_terms",
    "apply_observable_dense",
    "real_if_close",
    "sample_counts_from_probabilities",
    "iter_circuit_gates",
]
