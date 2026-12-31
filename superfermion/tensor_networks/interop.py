"""Interoperability between Superfermion and the native tensor-network ansatze.

This module is strictly additive: it imports existing Superfermion pieces
(``Circuit``, ``RunResult``, the Rust ``State`` binding, ``LazyDict``) but
never changes them.  It provides:

* :class:`PurePythonState` -- a small NumPy state handle mirroring the
  ``sf.State`` surface used by :class:`superfermion.results.RunResult`
  (``numpy``, ``probabilities``, ``expectation``, ``variance``, ``sample``,
  ``purity`` ...).  Used for the pure-Python path.
* :func:`from_rust_mps` -- convert a Rust ``evolve_mps`` handle (physical-site
  ordered tensors + virtual->site permutation) into an :class:`MPS` in qubit
  wire order using verified adjacent-SWAP routing.
* :func:`from_sf_state` -- convert a ``RunResult``, Rust ``State``,
  :class:`PurePythonState`, or raw NumPy data into an MPS / TTN / PEPS /
  PEPS3D / MPO.
* :func:`from_sf_cat` -- convert a ``sf.cat`` handle (any mode) into a TN.
* :func:`to_sf_state` -- convert a TN back into a Rust ``State`` or
  :class:`PurePythonState`.
* :func:`evolve_circuit` -- evolve a circuit into MPS / TTN / PEPS / PEPS3D
  on the pure-Python path or the Rust path.
* :func:`simulate_tn` -- circuit evolution returning a Superfermion-compatible
  :class:`RunResult` with exact probabilities, state, and optional samples.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from ._common import (
    TRUNCATION_WEIGHT_TOL,
    apply_observable_dense,
    apply_pauli_term_dense,
    expectation_dense_terms,
    iter_circuit_gates,
    parse_observable,
    pauli_matrix,
    real_if_close,
    sample_counts_from_probabilities,
    tensor_to_vec,
    vec_to_tensor,
)
from .core import TensorNetwork
from .mera import MERA
from .mps import MPO, MPS, _SWAP_LITTLE, _reorder_two_qubit_gate
from .peps import PEPS
from .peps3d import PEPS3D
from .ttn import TTN

_ANSATZ_ALIASES = {
    "mps": "mps",
    "mpo": "mpo",
    "ttn": "ttn",
    "tree": "ttn",
    "tree_tensor_network": "ttn",
    "peps": "peps",
    "peps3d": "peps3d",
    "peps_3d": "peps3d",
    "3d_peps": "peps3d",
    "mera": "mera",
}

_PAULI_MUL_CACHE: Dict[Tuple[int, int], Tuple[complex, int]] = {}


def _normalize_ansatz(ansatz: str) -> str:
    key = str(ansatz).strip().lower().replace("-", "_")
    if key not in _ANSATZ_ALIASES:
        raise ValueError(
            f"unknown tensor-network ansatz {ansatz!r}; supported: "
            "mps, mpo, ttn, peps, peps3d, mera"
        )
    return _ANSATZ_ALIASES[key]


def _normalize_state_kind(kind: str | None) -> str | None:
    if kind is None:
        return None
    key = str(kind).strip().lower().replace("-", "_")
    if key in ("statevector", "sv", "vector", "pure"):
        return "statevector"
    if key in ("density_matrix", "dm"):
        return "density_matrix"
    raise ValueError(
        f"unknown state kind {kind!r}; expected 'statevector' or 'density_matrix'"
    )


# ---------------------------------------------------------------------------
# Pure-Python state handle
# ---------------------------------------------------------------------------


class PurePythonState:
    """NumPy-backed state vector / density matrix with the ``sf.State`` API.

    Parameters
    ----------
    data:
        State vector of length ``2**n`` or density matrix of shape
        ``(2**n, 2**n)`` (or flat length ``4**n`` when ``kind`` is
        ``"density_matrix"``).
    n_qubits:
        Number of qubits; inferred from the data when omitted.
    kind:
        ``"statevector"`` (default) or ``"density_matrix"``.
    normalize:
        When ``True`` (default), statevectors are divided by their norm and
        density matrices by their trace.  When ``False``, the raw input
        scaling is preserved (useful for internal conversions such as
        :func:`to_sf_state` with ``normalize=False``); zero norms/traces are
        still rejected.
    """

    def __init__(
        self,
        data: Any,
        n_qubits: int | None = None,
        kind: str = "statevector",
        *,
        normalize: bool = True,
    ) -> None:
        kind = str(kind).strip().lower()
        if kind in ("dm", "density_matrix", "density-matrix"):
            kind = "density_matrix"
        elif kind in ("statevector", "sv", "vector", "pure"):
            kind = "statevector"
        else:
            raise ValueError(f"unknown state kind {kind!r}")
        self._normalize = bool(normalize)

        arr = np.asarray(data, dtype=np.complex128)
        if kind == "statevector":
            vec = arr.reshape(-1)
            if vec.size == 0:
                raise ValueError("state vector is empty")
            if n_qubits is None:
                n_qubits = int(round(np.log2(vec.size)))
                if 2 ** n_qubits != vec.size:
                    raise ValueError(
                        f"state vector length {vec.size} is not a power of 2"
                    )
            n = int(n_qubits)
            if vec.size != 2 ** n:
                raise ValueError(f"state vector length {vec.size} != 2**{n}")
            nrm = float(np.linalg.norm(vec))
            if nrm <= 0:
                raise ValueError("state vector has zero norm")
            if normalize:
                vec = vec / nrm
            self._kind = "statevector"
            self._vec: np.ndarray | None = np.ascontiguousarray(vec)
            self._rho: np.ndarray | None = None
            self.n_qubits = n
        else:
            if n_qubits is None:
                if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
                    dim = arr.shape[0]
                    n = int(round(np.log2(dim)))
                    if 2 ** n != dim:
                        raise ValueError(
                            f"density matrix dimension {dim} is not a power of 2"
                        )
                else:
                    flat = arr.reshape(-1)
                    n = int(round(np.log2(flat.size))) // 2
                    if 4 ** n != flat.size:
                        raise ValueError(
                            f"density matrix size {flat.size} is not 4**n"
                        )
            else:
                n = int(n_qubits)
            dim = 2 ** n
            if arr.ndim == 2 and arr.shape == (dim, dim):
                rho = arr
            elif arr.size == dim * dim:
                rho = arr.reshape(dim, dim)
            else:
                raise ValueError(
                    f"density matrix data with shape {arr.shape} does not "
                    f"match {dim}x{dim}"
                )
            tr = complex(np.trace(rho))
            if abs(tr) <= 1e-15:
                raise ValueError("density matrix has zero trace")
            if normalize:
                rho = rho / tr
            self._kind = "density_matrix"
            self._vec = None
            self._rho = np.ascontiguousarray(rho)
            self.n_qubits = n

        self.device = "python"

    # -- basic descriptors -------------------------------------------------
    @property
    def method(self) -> str:
        return self._kind

    @property
    def shape(self) -> Tuple[int, ...]:
        n = self.n_qubits
        if self._kind == "statevector":
            return (2 ** n,)
        return (2 ** n, 2 ** n)

    def numpy(self) -> np.ndarray:
        """Flat state vector (or flat density matrix), mirroring sf.State."""
        if self._kind == "statevector":
            assert self._vec is not None
            return self._vec.reshape(-1).copy()
        assert self._rho is not None
        return self._rho.reshape(-1).copy()

    def to_density_matrix(self) -> np.ndarray:
        """Return the ``(2**n, 2**n)`` density matrix."""
        if self._kind == "density_matrix":
            assert self._rho is not None
            return self._rho.copy()
        assert self._vec is not None
        v = self._vec
        return np.outer(v, v.conj())

    def copy(self) -> "PurePythonState":
        if self._kind == "statevector":
            return PurePythonState(
                self.numpy(),
                self.n_qubits,
                kind="statevector",
                normalize=self._normalize,
            )
        assert self._rho is not None
        return PurePythonState(
            self._rho.copy(),
            self.n_qubits,
            kind="density_matrix",
            normalize=self._normalize,
        )

    # -- probabilities / sampling -----------------------------------------
    def probabilities(self) -> np.ndarray:
        if self._kind == "statevector":
            assert self._vec is not None
            p = np.abs(self._vec) ** 2
            s = p.sum()
            return p / s if s > 0 else p
        rho = self.to_density_matrix()
        p = np.real(np.diag(rho)).astype(np.float64)
        p = np.clip(p, 0.0, None)
        s = p.sum()
        return p / s if s > 0 else p

    def sample(self, shots: int = 1000, seed: int | None = None) -> Dict[str, int]:
        return sample_counts_from_probabilities(
            self.probabilities(), int(shots), self.n_qubits, seed
        )

    # -- expectations ------------------------------------------------------
    def _dm_pauli_expectation(self, codes: Sequence[int]) -> complex:
        assert self._rho is not None
        n = self.n_qubits
        rho = self._rho
        x_mask = 0
        y_mask = 0
        z_mask = 0
        n_y = 0
        for q, code in enumerate(codes):
            c = int(code)
            if c == 1:
                x_mask |= 1 << q
            elif c == 2:
                y_mask |= 1 << q
                n_y += 1
            elif c == 3:
                z_mask |= 1 << q
        flip = x_mask | y_mask
        size = 1 << n
        idx = np.arange(size, dtype=np.int64)
        sign_mask = z_mask | y_mask
        parity = np.zeros(size, dtype=np.int64)
        mm = sign_mask
        while mm:
            lsb = mm & -mm
            q = lsb.bit_length() - 1
            parity ^= (idx >> q) & 1
            mm ^= lsb
        sign = 1.0 - 2.0 * parity
        # Tr(P rho) = sum_b phase(b) rho[b, b ^ flip]
        val = np.sum(sign * rho[idx, idx ^ flip])
        return (1j ** n_y) * complex(val)

    def expectation(self, observable: Any) -> float | complex:
        """Exact expectation of any Superfermion observable spelling."""
        terms = parse_observable(observable, self.n_qubits)
        total = 0.0 + 0.0j
        if self._kind == "statevector":
            assert self._vec is not None
            for codes, coeff in terms:
                pv = apply_pauli_term_dense(self._vec, codes, self.n_qubits)
                total += coeff * np.vdot(self._vec, pv)
        else:
            for codes, coeff in terms:
                total += coeff * self._dm_pauli_expectation(codes)
        return real_if_close(total)

    def _pauli_product_expectation(
        self, codes_a: Sequence[int], codes_b: Sequence[int]
    ) -> complex:
        phase = 1.0 + 0.0j
        out: List[int] = []
        for a, b in zip(codes_a, codes_b):
            key = (int(a), int(b))
            entry = _PAULI_MUL_CACHE.get(key)
            if entry is None:
                prod = pauli_matrix(int(a)) @ pauli_matrix(int(b))
                found = None
                for c in range(4):
                    m = pauli_matrix(c)
                    ph = complex(np.trace(m.conj().T @ prod) / 2.0)
                    if abs(ph) > 1e-10:
                        if np.allclose(prod, ph * m, atol=1e-10):
                            found = (ph, c)
                            break
                assert found is not None, "Pauli multiplication table failure"
                entry = found
                _PAULI_MUL_CACHE[key] = entry
            ph, c = entry
            phase *= ph
            out.append(c)
        return phase * self._dm_pauli_expectation(out)

    def variance(self, observable: Any) -> float | complex:
        terms = parse_observable(observable, self.n_qubits)
        mean = self.expectation(observable)
        if self._kind == "statevector":
            assert self._vec is not None
            psi = self._vec
            opsi = apply_observable_dense(psi, terms, self.n_qubits)
            o2psi = apply_observable_dense(opsi, terms, self.n_qubits)
            second = np.vdot(psi, o2psi)
        else:
            second = 0.0 + 0.0j
            for codes_i, ci in terms:
                for codes_j, cj in terms:
                    second += ci * cj * self._pauli_product_expectation(
                        codes_i, codes_j
                    )
        return real_if_close(second - complex(mean) ** 2)

    # -- misc diagnostics --------------------------------------------------
    def purity(self) -> float:
        if self._kind == "statevector":
            return 1.0
        rho = self.to_density_matrix()
        return float(np.real(np.trace(rho @ rho)))

    def norm_squared(self) -> float:
        if self._kind == "statevector":
            assert self._vec is not None
            return float(np.real(np.vdot(self._vec, self._vec)))
        rho = self.to_density_matrix()
        return float(np.real(np.trace(rho.conj().T @ rho)))

    # -- information / subsystem diagnostics -------------------------------
    def entropy(self) -> float:
        """Von Neumann entropy of the full state in nats."""
        if self._kind == "statevector":
            return 0.0
        rho = self.to_density_matrix()
        evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
        evals = evals[evals > 1e-15]
        return float(-np.sum(evals * np.log(evals)))

    def partial_trace(self, keep_qubits: Sequence[int]) -> "PurePythonState":
        """Trace out all qubits not in ``keep_qubits``.

        The returned density-matrix state has ``len(keep_qubits)`` qubits
        ordered so that ``keep_qubits[j]`` becomes output qubit ``j``
        (little-endian), matching ``sf.State.partial_trace``.
        """
        n = self.n_qubits
        if isinstance(keep_qubits, (int, np.integer)):
            raise TypeError("keep_qubits must be a sequence of qubit indices")
        keep = [int(q) for q in keep_qubits]
        if len(set(keep)) != len(keep):
            raise ValueError("keep_qubits contains duplicate indices")
        for q in keep:
            if q < 0 or q >= n:
                raise ValueError(f"qubit index {q} out of range for {n} qubits")
        traced = [q for q in range(n) if q not in keep]
        k = len(keep)
        t = len(traced)
        if self._kind == "statevector":
            assert self._vec is not None
            T = vec_to_tensor(self._vec, n)
            perm = traced + list(reversed(keep))
            M = np.transpose(T, perm).reshape(1 << t, 1 << k)
            rho = M.T @ M.conj()
        else:
            rho_full = self.to_density_matrix()
            R = rho_full.reshape((2,) * n + (2,) * n)
            row_axes = list(range(n - 1, -1, -1))
            col_axes = [n + (n - 1 - q) for q in range(n)]
            R = np.transpose(R, row_axes + col_axes)
            order = (
                [traced[j] for j in range(t)]
                + [n + traced[j] for j in range(t)]
                + [keep[j] for j in reversed(range(k))]
                + [n + keep[j] for j in reversed(range(k))]
            )
            R = np.transpose(R, order).reshape(
                1 << t, 1 << t, 1 << k, 1 << k
            )
            rho = np.einsum("aajk->jk", R)
        return PurePythonState(
            rho, k, kind="density_matrix", normalize=self._normalize
        )

    def mutual_info(
        self, wires_a: Sequence[int], wires_b: Sequence[int]
    ) -> float:
        """Mutual information I(A:B) = S(A) + S(B) - S(A union B) in nats."""
        for label, wires in (("wires_a", wires_a), ("wires_b", wires_b)):
            if isinstance(wires, (int, np.integer)):
                raise TypeError(f"{label} must be a sequence of qubit indices")
        a = [int(q) for q in wires_a]
        b = [int(q) for q in wires_b]
        s_a = self.partial_trace(a).entropy()
        s_b = self.partial_trace(b).entropy()
        union = sorted(set(a) | set(b))
        s_ab = self.partial_trace(union).entropy()
        return float(s_a + s_b - s_ab)

    def mean_z(self) -> float:
        """Average single-qubit Z expectation over all qubits (statevectors)."""
        if self._kind != "statevector":
            raise NotImplementedError(
                "mean_z() is only defined for statevector states"
            )
        n = self.n_qubits
        if n == 0:
            return 0.0
        probs = self.probabilities()
        idx = np.arange(probs.size, dtype=np.int64)
        total = 0.0
        for q in range(n):
            parity = (idx >> q) & 1
            total += float(np.sum((1.0 - 2.0 * parity) * probs))
        return total / n

    def fidelity(self, other: "PurePythonState") -> float:
        """State fidelity between two states of the same kind.

        ``|<psi|phi>|^2`` for statevectors and ``Tr(rho sigma)`` for density
        matrices, matching ``sf.State.fidelity``.
        """
        if not isinstance(other, PurePythonState):
            raise TypeError("fidelity() requires another PurePythonState")
        if self._kind != other._kind:
            raise ValueError(
                "fidelity() requires both states to have the same kind; "
                f"got {self._kind!r} and {other._kind!r}"
            )
        if self.n_qubits != other.n_qubits:
            raise ValueError(
                "fidelity() requires the same number of qubits"
            )
        if self._kind == "statevector":
            assert self._vec is not None and other._vec is not None
            return float(abs(np.vdot(self._vec, other._vec)) ** 2)
        assert self._rho is not None and other._rho is not None
        return float(np.real(np.trace(self._rho @ other._rho)))

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"PurePythonState(method={self._kind!r}, "
            f"n_qubits={self.n_qubits})"
        )


# ---------------------------------------------------------------------------
# Pure-Python dense circuit evolution (used for stabilizer conversion)
# ---------------------------------------------------------------------------


def _reorder_gate_matrix(U: np.ndarray, qubits: Sequence[int]) -> np.ndarray:
    """Permute a gate matrix to little-endian order over ``sorted(qubits)``."""
    k = len(qubits)
    if k <= 1:
        return np.asarray(U, dtype=np.complex128)
    sorted_qubits = sorted(int(q) for q in qubits)
    new_pos = [sorted_qubits.index(int(q)) for q in qubits]
    if new_pos == list(range(k)):
        return np.asarray(U, dtype=np.complex128)
    dim = 1 << k
    perm = np.zeros(dim, dtype=np.int64)
    for old in range(dim):
        new = 0
        for i in range(k):
            if (old >> i) & 1:
                new |= 1 << new_pos[i]
        perm[old] = new
    out = np.empty_like(U, dtype=np.complex128)
    out[np.ix_(perm, perm)] = U
    return out


def _apply_gate_vector(
    vec: np.ndarray, U: np.ndarray, qubits: Sequence[int], n: int
) -> np.ndarray:
    qs = sorted(int(q) for q in qubits)
    k = len(qs)
    if k == 0:
        return vec
    U_sorted = _reorder_gate_matrix(U, qubits)
    T = vec_to_tensor(vec, n)  # axis q = qubit q
    others = [q for q in range(n) if q not in set(qs)]
    # Reverse sorted qubit axes so the flattened last-k index is little-endian
    # with bit 0 = qs[0].
    axes = others + list(reversed(qs))
    T2 = T.transpose(axes)
    M = T2.reshape(-1, 1 << k)
    M2 = M @ U_sorted.T
    T3 = M2.reshape(T2.shape).transpose(np.argsort(axes))
    return tensor_to_vec(T3, n)


def _circuit_statevector_python(
    circuit: Any,
    params: Mapping[str, Any] | None = None,
    initial_state: Any = None,
    n_qubits: int | None = None,
) -> np.ndarray:
    """Simulate a circuit densely on a state vector with NumPy.

    Works for arbitrary gates supported by :func:`iter_circuit_gates`
    (Clifford or non-Clifford, including parameter binding).  Intended for
    small/medium qubit counts and for stabilizer results that have no dense
    representation in the Rust core.
    """
    n = int(n_qubits if n_qubits is not None else getattr(circuit, "n_qubits", 0))
    if n <= 0:
        raise ValueError("circuit has no qubits")
    bound = _bind_circuit(circuit, params)
    vec = np.zeros(1 << n, dtype=np.complex128)
    vec[0] = 1.0
    if initial_state is not None:
        init = np.asarray(initial_state, dtype=np.complex128).reshape(-1)
        if init.size != 1 << n:
            raise ValueError(
                f"initial_state has length {init.size}, expected {1 << n}"
            )
        nrm = float(np.linalg.norm(init))
        if nrm <= 0:
            raise ValueError("initial_state has zero norm")
        vec = init / nrm
    for _name, qubits, U in iter_circuit_gates(bound, None):
        if any(q < 0 or q >= n for q in qubits):
            raise ValueError(f"gate acts on qubits {qubits} outside [0, {n})")
        vec = _apply_gate_vector(vec, U, qubits, n)
    nrm = float(np.linalg.norm(vec))
    if nrm > 0:
        vec = vec / nrm
    return vec


# ---------------------------------------------------------------------------
# Helpers for binding / parameters
# ---------------------------------------------------------------------------


def _bind_circuit(circuit: Any, params: Mapping[str, Any] | None) -> Any:
    """Bind ``params`` to a circuit, raising on missing/unresolved parameters."""
    if not params:
        remaining = list(getattr(circuit, "parameters", None) or [])
        if remaining:
            raise ValueError(
                "circuit has unbound symbolic parameters "
                f"{sorted(map(str, remaining))}; pass params={{...}}"
            )
        return circuit
    try:
        bound = circuit.bind(dict(params))
    except Exception as exc:  # pragma: no cover - defensive
        raise ValueError(
            f"failed to bind circuit parameters {sorted(map(str, params))}: {exc}"
        ) from exc
    remaining = list(getattr(bound, "parameters", None) or [])
    if remaining:
        missing = sorted(map(str, remaining))
        raise ValueError(
            f"unbound circuit parameters {missing}; include them in params={{...}}"
        )
    return bound


def _infer_n_from_size(size: int, label: str = "data") -> int:
    n = int(round(np.log2(max(int(size), 1))))
    if 2 ** n != int(size):
        raise ValueError(f"{label} size {size} is not a power of 2")
    return n


# ---------------------------------------------------------------------------
# Rust MPS handle -> MPS
# ---------------------------------------------------------------------------


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    if not hasattr(obj, name):
        return default
    val = getattr(obj, name)
    try:
        return val() if callable(val) else val
    except TypeError:
        return val


def from_rust_mps(
    mps_state: Any,
    max_bond: int | None = None,
    cutoff: float = 0.0,
) -> MPS:
    """Convert a Rust ``evolve_mps`` handle into an :class:`MPS`.

    The handle exposes physical-site-ordered tensors of shape
    ``(2 * Dl, Dr)`` and a permutation ``perm[virtual] = site`` when SWAP
    routing was used.  Tensors are reshaped to ``(Dl, 2, Dr)`` and adjacent
    SWAP gates (via exact SVD) reorder sites into wire/qubit order.
    """
    raw_tensors = _get_attr(mps_state, "tensors", None)
    if raw_tensors is None:
        raise TypeError(
            "from_rust_mps expects an object with a .tensors() handle "
            "(e.g. the result of QuantumDAG.evolve_mps)"
        )
    tensors: List[np.ndarray] = []
    for arr in raw_tensors:
        a = np.asarray(arr, dtype=np.complex128)
        if a.ndim != 2:
            raise ValueError(f"Rust MPS tensor must be rank-2, got shape {a.shape}")
        dl = a.shape[0] // 2
        dr = a.shape[1]
        if a.shape[0] % 2 != 0:
            raise ValueError(
                f"Rust MPS tensor first dimension {a.shape[0]} is not even"
            )
        tensors.append(a.reshape(2, dl, dr).transpose(1, 0, 2).copy())
    n = len(tensors)

    mps = MPS(tensors, max_bond=max_bond, cutoff=cutoff)
    discarded = float(_get_attr(mps_state, "discarded_weight", 0.0) or 0.0)
    if discarded <= TRUNCATION_WEIGHT_TOL:
        discarded = 0.0
    events = int(_get_attr(mps_state, "truncation_events", 0) or 0)

    perm = _get_attr(mps_state, "perm", None)
    if perm is not None:
        perm_list = [int(p) for p in list(perm)]
        if len(perm_list) != n:
            raise ValueError(
                f"Rust MPS permutation has length {len(perm_list)}, expected {n}"
            )
        if sorted(perm_list) != list(range(n)):
            raise ValueError(f"invalid Rust MPS permutation {perm_list}")
        # site s holds the virtual/wire qubit v with perm[v] == s
        inv = [0] * n
        for v, s in enumerate(perm_list):
            inv[s] = v
        cur = list(inv)  # cur[site] = logical wire at that site
        for target in range(n):
            j = cur.index(target, target)
            while j > target:
                # adjacent SWAP on sites j-1, j moves wire target left
                mps._apply_two_site_adjacent(_SWAP_LITTLE, j - 1, None, 0.0)
                cur[j - 1], cur[j] = cur[j], cur[j - 1]
                j -= 1

    # Reordering with exact SVDs can introduce structural zero singular values
    # and spurious truncation bookkeeping; restore the handle's own counters.
    mps.discarded_weight = discarded
    mps.truncation_events = events
    if max_bond is not None or cutoff > 0.0:
        mps.compress(max_bond=max_bond, cutoff=cutoff)
    if mps.discarded_weight <= TRUNCATION_WEIGHT_TOL:
        mps.discarded_weight = 0.0
    return mps


# ---------------------------------------------------------------------------
# Builders from dense vector / density matrix
# ---------------------------------------------------------------------------


def _build_from_vector(
    vec: Any,
    ansatz: str,
    bond_dim: int | None,
    cutoff: float,
    grid_shape: Tuple[int, ...] | None,
    n_qubits: int | None = None,
) -> Any:
    ans = _normalize_ansatz(ansatz)
    v = np.asarray(vec, dtype=np.complex128).reshape(-1)
    if n_qubits is None:
        n = _infer_n_from_size(v.size, "state vector")
    else:
        n = int(n_qubits)
        if v.size != 1 << n:
            raise ValueError(f"state vector length {v.size} != 2**{n}")
    nrm = float(np.linalg.norm(v))
    if nrm <= 0:
        raise ValueError("state vector has zero norm")
    v = v / nrm

    if ans == "mps":
        return MPS.from_statevector(
            v, n, max_bond=bond_dim, cutoff=cutoff, prune_tol=1e-12
        )
    if ans == "ttn":
        return TTN.from_statevector(v, n, max_bond=bond_dim, cutoff=cutoff)
    if ans == "peps":
        if grid_shape is None:
            grid = (1, n)
        else:
            if len(grid_shape) != 2:
                raise ValueError("grid_shape must be a pair (Lx, Ly)")
            grid = (int(grid_shape[0]), int(grid_shape[1]))
        if grid[0] * grid[1] != n:
            raise ValueError(
                f"grid_shape {grid} has {grid[0] * grid[1]} sites but state has "
                f"{n} qubits"
            )
        return PEPS.from_statevector(
            v, grid[0], grid[1], n_qubits=n, max_bond=bond_dim, cutoff=cutoff
        )
    if ans == "peps3d":
        if grid_shape is None:
            grid3 = (1, 1, n)
        else:
            if len(grid_shape) != 3:
                raise ValueError(
                    "grid_shape must be a triple (Lx, Ly, Lz) for peps3d"
                )
            grid3 = (
                int(grid_shape[0]),
                int(grid_shape[1]),
                int(grid_shape[2]),
            )
        if grid3[0] * grid3[1] * grid3[2] != n:
            raise ValueError(
                f"grid_shape {grid3} has {grid3[0] * grid3[1] * grid3[2]} "
                f"sites but state has {n} qubits"
            )
        return PEPS3D.from_statevector(
            v,
            grid3[0],
            grid3[1],
            grid3[2],
            n_qubits=n,
            max_bond=bond_dim,
            cutoff=cutoff,
        )
    if ans == "mera":
        raise NotImplementedError(
            "MERA is a variational ansatz; it cannot be obtained from an "
            "arbitrary dense state via a deterministic decomposition. Use "
            "MERA.random(...) / MERA.from_arrays(...) and compare via "
            "to_sf_state or expectation methods."
        )
    if ans == "mpo":
        rho = np.outer(v, v.conj())
        return MPO.from_density_matrix(
            rho, n, max_bond=bond_dim, cutoff=cutoff
        )
    raise AssertionError(ans)  # pragma: no cover


def _build_from_density_matrix(
    rho: Any,
    ansatz: str,
    bond_dim: int | None,
    cutoff: float,
    grid_shape: Tuple[int, ...] | None,
    n_qubits: int | None = None,
) -> Any:
    ans = _normalize_ansatz(ansatz)
    r = np.asarray(rho, dtype=np.complex128)
    if r.ndim == 1:
        n = _infer_n_from_size(int(round(np.sqrt(r.size))))
        if 4 ** n != r.size:
            raise ValueError(f"flat density matrix size {r.size} is not 4**n")
        r = r.reshape(1 << n, 1 << n)
    elif r.ndim != 2 or r.shape[0] != r.shape[1]:
        raise ValueError(f"density matrix must be square, got shape {r.shape}")
    dim = r.shape[0]
    n = _infer_n_from_size(dim, "density matrix dimension")
    if n_qubits is not None and int(n_qubits) != n:
        raise ValueError(
            f"density matrix dimension {dim} does not match n_qubits={n_qubits}"
        )
    tr = complex(np.trace(r))
    if abs(tr) > 1e-15 and abs(tr - 1.0) > 1e-12:
        r = r / tr
    if ans == "mpo":
        return MPO.from_density_matrix(
            r, n, max_bond=bond_dim, cutoff=cutoff
        )
    if ans == "mera":
        raise NotImplementedError(
            "MERA is a variational ansatz and cannot be built directly from a "
            "density matrix."
        )
    purity = float(np.real(np.trace(r @ r)))
    if abs(purity - 1.0) > 1e-6:
        raise ValueError(
            "density matrix is mixed (purity "
            f"{purity:.6g}); only ansatz='mpo' can represent a mixed state "
            "(if this 2D square array is actually a statevector, pass "
            "kind='statevector')"
        )
    herm = 0.5 * (r + r.conj().T)
    evals, evecs = np.linalg.eigh(herm)
    vec = evecs[:, int(np.argmax(evals))]
    # A density matrix fixes the state up to a global phase, which is
    # unobservable.  Choose a canonical representative here (first significant
    # amplitude real positive); phase-invariant fidelity and phase-aligned
    # amplitude comparisons are the physically meaningful accuracy metrics.
    for amp in vec:
        if abs(amp) > 1e-12:
            vec = vec * (np.conj(amp) / abs(amp))
            break
    return _build_from_vector(vec, ans, bond_dim, cutoff, grid_shape, n)


# ---------------------------------------------------------------------------
# SF state / result / cat -> TN
# ---------------------------------------------------------------------------


def _looks_like_run_result(obj: Any) -> bool:
    return (
        hasattr(obj, "state")
        and hasattr(obj, "metadata")
        and hasattr(obj, "shots")
        and (hasattr(obj, "counts") or hasattr(obj, "statevector"))
    )


def _is_evolve_mps_handle(obj: Any) -> bool:
    if isinstance(obj, MPS):
        return False
    has_tensors = hasattr(obj, "tensors")
    has_perm = hasattr(obj, "perm")
    return has_tensors and has_perm


def from_sf_state(
    obj: Any,
    ansatz: str = "mps",
    bond_dim: int | None = None,
    *,
    cutoff: float = 0.0,
    grid_shape: Tuple[int, ...] | None = None,
    circuit: Any = None,
    params: Mapping[str, Any] | None = None,
    kind: str | None = None,
) -> Any:
    """Convert a Superfermion state/result into a tensor-network ansatz.

    Accepts ``RunResult`` (any backend), a Rust ``State`` handle, a Rust
    ``evolve_mps`` handle, :class:`PurePythonState`, a NumPy vector/matrix, or
    an existing TN object (copied/converted).  Stabilizer states require
    ``circuit=`` because the Rust stabilizer handle has no dense amplitudes;
    they are converted by exact pure-Python simulation of the circuit.

    NumPy input:
        A square 2D array is interpreted as a density matrix by default; use
        ``kind="statevector"`` to reinterpret it as a (reshaped) statevector
        or ``kind="density_matrix"`` to force density-matrix handling.  All
        other arrays are treated as statevectors.
    """
    ans = _normalize_ansatz(ansatz)
    state_kind = _normalize_state_kind(kind)

    # Existing tensor-network objects -------------------------------------
    if isinstance(obj, MPO):
        if ans == "mpo":
            return obj.copy()
        rho = obj.to_dense_matrix()
        return _build_from_density_matrix(
            rho, ans, bond_dim, cutoff, grid_shape
        )
    if isinstance(obj, (MPS, TTN, PEPS, PEPS3D, MERA)):
        if ans == "mps" and isinstance(obj, MPS):
            return obj.copy()
        if ans == "ttn" and isinstance(obj, TTN):
            return obj.copy()
        if ans == "peps" and isinstance(obj, PEPS):
            return obj.copy()
        if ans == "peps3d" and isinstance(obj, PEPS3D):
            return obj.copy()
        if ans == "mera" and isinstance(obj, MERA):
            return obj.copy()
        vec = obj.to_statevector()
        return _build_from_vector(
            vec, ans, bond_dim, cutoff, grid_shape, obj.n_qubits
        )

    # Raw NumPy data -------------------------------------------------------
    if isinstance(obj, PurePythonState):
        if obj.method == "density_matrix":
            rho = obj.to_density_matrix()
            return _build_from_density_matrix(
                rho, ans, bond_dim, cutoff, grid_shape, obj.n_qubits
            )
        return _build_from_vector(
            obj.numpy(), ans, bond_dim, cutoff, grid_shape, obj.n_qubits
        )

    if isinstance(obj, np.ndarray):
        arr = np.asarray(obj, dtype=np.complex128)
        if state_kind == "density_matrix":
            return _build_from_density_matrix(
                arr, ans, bond_dim, cutoff, grid_shape
            )
        if state_kind == "statevector":
            return _build_from_vector(arr, ans, bond_dim, cutoff, grid_shape)
        if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
            return _build_from_density_matrix(
                arr, ans, bond_dim, cutoff, grid_shape
            )
        return _build_from_vector(arr, ans, bond_dim, cutoff, grid_shape)

    # RunResult ------------------------------------------------------------
    if _looks_like_run_result(obj):
        meta = getattr(obj, "metadata", None) or {}
        state = getattr(obj, "state", None)
        method = str(
            meta.get("method")
            or getattr(state, "method", "")
            or ""
        ).strip().lower()
        if method in ("dm", "density-matrix"):
            method = "density_matrix"

        if method == "density_matrix":
            n = None
            rho = None
            # Prefer the native state handle: its numpy() buffer is in
            # Superfermion's little-endian basis ordering (verified equal to
            # outer(psi, psi.conj())).  The legacy metadata['density_matrix']
            # payload is stored in reverse-qubit (counts/MSB) order.
            if state is not None and hasattr(state, "numpy"):
                try:
                    raw = np.asarray(state.numpy(), dtype=np.complex128).reshape(-1)
                    n = getattr(state, "n_qubits", None)
                    if n is None:
                        n = _infer_n_from_size(
                            int(round(np.sqrt(raw.size))), "density matrix"
                        )
                        if 4 ** int(n) != raw.size:
                            raise ValueError(
                                "cannot infer n_qubits from flat density matrix"
                            )
                    n = int(n)
                    rho = raw.reshape(1 << n, 1 << n)
                except Exception:
                    rho = None
            if rho is None:
                rho_meta = meta.get("density_matrix")
                if rho_meta is None:
                    raise ValueError(
                        "density-matrix result carries no density matrix"
                    )
                rho_arr = np.asarray(rho_meta, dtype=np.complex128)
                if rho_arr.ndim != 2 or rho_arr.shape[0] != rho_arr.shape[1]:
                    raise ValueError(
                        "metadata['density_matrix'] must be a square matrix"
                    )
                n = _infer_n_from_size(rho_arr.shape[0], "density matrix")
                rev = np.array(
                    [int(format(i, f"0{n}b")[::-1], 2) for i in range(1 << n)],
                    dtype=np.int64,
                )
                rho = rho_arr[np.ix_(rev, rev)]
            return _build_from_density_matrix(
                rho, ans, bond_dim, cutoff, grid_shape, n
            )

        if method == "stabilizer":
            circ = circuit if circuit is not None else getattr(obj, "circuit", None)
            if circ is None:
                raise ValueError(
                    "stabilizer states have no dense amplitudes in the Rust "
                    "core; pass circuit=<the executed Circuit>"
                )
            vec = _circuit_statevector_python(circ, params=params)
            return _build_from_vector(vec, ans, bond_dim, cutoff, grid_shape)

        if method == "mps":
            if state is not None and _is_evolve_mps_handle(state) and ans == "mps":
                m = from_rust_mps(state, max_bond=bond_dim, cutoff=cutoff)
                if bond_dim is not None or cutoff > 0:
                    m.compress(max_bond=bond_dim, cutoff=cutoff)
                return m
            if state is not None and hasattr(state, "numpy"):
                raw = np.asarray(state.numpy(), dtype=np.complex128).reshape(-1)
                return _build_from_vector(
                    raw,
                    ans,
                    bond_dim,
                    cutoff,
                    grid_shape,
                    getattr(state, "n_qubits", None),
                )
            if getattr(obj, "statevector", None) is not None:
                raw = np.asarray(obj.statevector, dtype=np.complex128).reshape(-1)
                return _build_from_vector(raw, ans, bond_dim, cutoff, grid_shape)
            raise ValueError("mps result carries neither a state nor statevector")

        # statevector (or unknown with a state handle)
        if state is not None and hasattr(state, "numpy"):
            try:
                raw = np.asarray(state.numpy(), dtype=np.complex128).reshape(-1)
                return _build_from_vector(
                    raw,
                    ans,
                    bond_dim,
                    cutoff,
                    grid_shape,
                    getattr(state, "n_qubits", None),
                )
            except Exception:
                pass
        if getattr(obj, "statevector", None) is not None:
            raw = np.asarray(obj.statevector, dtype=np.complex128).reshape(-1)
            return _build_from_vector(raw, ans, bond_dim, cutoff, grid_shape)
        raise ValueError(
            "result carries no dense state; for stabilizer results pass circuit="
        )

    # Evolve MPS handle directly -----------------------------------------
    if _is_evolve_mps_handle(obj):
        mps = from_rust_mps(obj, max_bond=bond_dim, cutoff=cutoff)
        if ans == "mps":
            return mps
        return _build_from_vector(
            mps.to_statevector(), ans, bond_dim, cutoff, grid_shape, mps.n_qubits
        )

    # Rust State handle ----------------------------------------------------
    if hasattr(obj, "numpy") and hasattr(obj, "n_qubits"):
        method = str(getattr(obj, "method", "statevector")).strip().lower()
        if method in ("dm", "density-matrix"):
            method = "density_matrix"
        n = int(getattr(obj, "n_qubits"))
        if method == "stabilizer":
            circ = circuit
            if circ is None:
                raise ValueError(
                    "stabilizer State has no dense amplitudes; pass circuit=..."
                )
            vec = _circuit_statevector_python(circ, params=params)
            return _build_from_vector(
                vec, ans, bond_dim, cutoff, grid_shape, n
            )
        if method == "density_matrix":
            raw = np.asarray(obj.numpy(), dtype=np.complex128).reshape(-1)
            rho = raw.reshape(1 << n, 1 << n)
            return _build_from_density_matrix(
                rho, ans, bond_dim, cutoff, grid_shape, n
            )
        raw = np.asarray(obj.numpy(), dtype=np.complex128).reshape(-1)
        if raw.size != 1 << n:
            raise ValueError(
                f"state vector length {raw.size} does not match n_qubits={n}"
            )
        return _build_from_vector(raw, ans, bond_dim, cutoff, grid_shape, n)

    raise TypeError(
        "from_sf_state expects a RunResult, sf.State, evolve_mps handle, "
        f"PurePythonState, numpy array, or tensor network; got {type(obj)!r}"
    )


def from_sf_cat(
    handle: Any,
    ansatz: str = "mps",
    bond_dim: int | None = None,
    *,
    cutoff: float = 0.0,
    params: Mapping[str, Any] | None = None,
    circuit: Any = None,
    grid_shape: Tuple[int, ...] | None = None,
) -> Any:
    """Convert an ``sf.cat`` handle (any mode) into a tensor network.

    ``statevector`` / ``dm`` / ``density_matrix`` / ``mps`` modes are
    simulated via ``handle.simulate(values)`` and converted with
    :func:`from_sf_state`.  ``stabilizer`` / ``clifford`` modes require the
    executed ``circuit=`` and are converted via exact pure-Python simulation.
    """
    ans = _normalize_ansatz(ansatz)
    mode = str(getattr(handle, "mode", "")).strip().lower()
    param_names = list(getattr(handle, "parameter_names", None) or [])
    values = dict(params or {})
    if param_names:
        missing = [p for p in param_names if p not in values]
        if missing:
            raise ValueError(
                f"cat handle requires parameter values for {missing}; pass "
                "params={...}"
            )

    if mode in ("stabilizer", "clifford"):
        circ = circuit
        if circ is None:
            raise ValueError(
                f"cat(mode={mode!r}) has no dense amplitudes; pass circuit=<the "
                "executed Circuit> to convert it to a tensor network"
            )
        bound = _bind_circuit(circ, values if values else None)
        vec = _circuit_statevector_python(bound)
        return _build_from_vector(
            vec, ans, bond_dim, cutoff, grid_shape,
            getattr(handle, "n_qubits", None),
        )

    if not hasattr(handle, "simulate"):
        raise TypeError(
            f"cat handle in mode {mode!r} does not support simulate()"
        )
    try:
        state = handle.simulate(values)
    except Exception as exc:
        raise ValueError(
            f"failed to simulate cat handle (mode={mode!r}): {exc}"
        ) from exc
    return from_sf_state(
        state,
        ansatz=ans,
        bond_dim=bond_dim,
        cutoff=cutoff,
        grid_shape=grid_shape,
        circuit=circuit,
        params=params,
    )


# ---------------------------------------------------------------------------
# TN -> SF state
# ---------------------------------------------------------------------------


def _make_rust_state_vector(vec: np.ndarray, n: int) -> Any:
    from superfermion._sf_core import State as _RustState

    return _RustState.from_numpy(
        np.ascontiguousarray(vec, dtype=np.complex128).reshape(-1), int(n)
    )


def _make_rust_state_dm(rho: np.ndarray, n: int) -> Any:
    from superfermion._sf_core import State as _RustState

    return _RustState.from_dm(
        np.ascontiguousarray(rho, dtype=np.complex128).ravel(), int(n)
    )


def to_sf_state(
    tn: Any,
    *,
    path: str = "auto",
    normalize: bool = True,
) -> Any:
    """Convert an MPS/TTN/PEPS/PEPS3D/MERA/MPO into a state handle.

    ``MPO`` converts via its dense matrix (density matrix representation,
    trace-normalised by default).  Pure TNs convert via their state vector.
    ``path="rust"`` returns the native Rust ``sf.State``; ``path="python"``
    returns :class:`PurePythonState`; ``path="auto"`` prefers Rust.  When
    ``normalize=False`` the raw norm/trace is preserved on the Python path
    (and passed through unchanged on the Rust path).
    """
    path = str(path).strip().lower()
    if path not in ("auto", "rust", "python"):
        raise ValueError(f"unknown path {path!r}; expected 'rust', 'python', 'auto'")

    is_mpo = isinstance(tn, MPO) or hasattr(tn, "to_dense_matrix")
    if is_mpo:
        rho = np.asarray(tn.to_dense_matrix(), dtype=np.complex128)
        if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
            raise ValueError("MPO dense matrix must be square")
        n = _infer_n_from_size(rho.shape[0], "MPO dimension")
        if normalize:
            tr = complex(np.trace(rho))
            if abs(tr) > 1e-12:
                rho = rho / tr
        if path == "python":
            return PurePythonState(
                rho, n, kind="density_matrix", normalize=normalize
            )
        try:
            return _make_rust_state_dm(rho, n)
        except Exception:
            if path == "rust":
                raise
            return PurePythonState(
                rho, n, kind="density_matrix", normalize=normalize
            )

    vec = np.asarray(tn.to_statevector(), dtype=np.complex128).reshape(-1)
    n = int(getattr(tn, "n_qubits", 0)) or _infer_n_from_size(vec.size)
    if vec.size != 1 << n:
        raise ValueError(f"state vector length {vec.size} != 2**{n}")
    if normalize:
        nrm = float(np.linalg.norm(vec))
        if nrm <= 0:
            raise ValueError("tensor network has zero norm")
        vec = vec / nrm
    if path == "python":
        return PurePythonState(vec, n, kind="statevector", normalize=normalize)
    try:
        return _make_rust_state_vector(vec, n)
    except Exception:
        if path == "rust":
            raise
        return PurePythonState(vec, n, kind="statevector", normalize=normalize)


# ---------------------------------------------------------------------------
# Circuit evolution into a TN (python and rust paths)
# ---------------------------------------------------------------------------


def _pure_initial_vector(obj: Any, n: int) -> np.ndarray:
    """Coerce a state handle or tensor-network object into a normalized vector."""
    if hasattr(obj, "to_dense_matrix") and callable(obj.to_dense_matrix):
        raise ValueError(
            "initial_state must be a pure-state tensor network, pure-state "
            "handle, or dense state vector; got an MPO/density-operator object"
        )
    if hasattr(obj, "to_statevector") and callable(obj.to_statevector):
        vec = np.asarray(obj.to_statevector(), dtype=np.complex128).reshape(-1)
    elif hasattr(obj, "numpy") and callable(obj.numpy):
        method = str(getattr(obj, "method", "statevector")).strip().lower()
        if method in ("dm", "density_matrix", "density-matrix"):
            raise ValueError(
                "initial_state must be a pure-state tensor network, pure-state "
                "handle, or dense state vector; got a density matrix"
            )
        vec = np.asarray(obj.numpy(), dtype=np.complex128).reshape(-1)
    else:
        vec = np.asarray(obj, dtype=np.complex128).reshape(-1)
    if vec.size != 1 << n:
        raise ValueError(
            f"initial_state has length {vec.size}, expected 2**{n}={1 << n}"
        )
    nrm = float(np.linalg.norm(vec))
    if nrm <= 0:
        raise ValueError("initial_state has zero norm")
    return vec / nrm


def _initial_tn(
    ansatz: str,
    n: int,
    bond_dim: int | None,
    cutoff: float,
    grid: Tuple[int, ...] | None,
    initial_state: Any,
) -> Any:
    if ansatz == "mps":
        if initial_state is None:
            return MPS.zero_state(n)
        if isinstance(initial_state, MPS):
            return initial_state.copy()
        initial_state = _pure_initial_vector(initial_state, n)
        return MPS.from_statevector(
            initial_state, n, max_bond=bond_dim, cutoff=cutoff
        )
    if ansatz == "ttn":
        if initial_state is None:
            return TTN.zero_state(n)
        if isinstance(initial_state, TTN):
            return initial_state.copy()
        initial_state = _pure_initial_vector(initial_state, n)
        return TTN.from_statevector(
            initial_state, n, max_bond=bond_dim, cutoff=cutoff
        )
    if ansatz == "peps":
        if grid is None:
            grid = (1, n)
        if len(grid) != 2:
            raise ValueError("grid_shape for peps must be a pair (Lx, Ly)")
        Lx, Ly = int(grid[0]), int(grid[1])
        if Lx * Ly != n:
            raise ValueError(f"grid_shape {grid} does not match n_qubits={n}")
        if initial_state is None:
            return PEPS.zero_state(Lx, Ly)
        if isinstance(initial_state, PEPS):
            return initial_state.copy()
        initial_state = _pure_initial_vector(initial_state, n)
        return PEPS.from_statevector(
            initial_state, Lx, Ly, n_qubits=n, max_bond=bond_dim, cutoff=cutoff
        )
    if ansatz == "peps3d":
        if grid is None:
            grid = (1, 1, n)
        if len(grid) != 3:
            raise ValueError(
                "grid_shape for peps3d must be a triple (Lx, Ly, Lz)"
            )
        Lx, Ly, Lz = int(grid[0]), int(grid[1]), int(grid[2])
        if Lx * Ly * Lz != n:
            raise ValueError(f"grid_shape {grid} does not match n_qubits={n}")
        if initial_state is None:
            return PEPS3D.zero_state(Lx, Ly, Lz)
        if isinstance(initial_state, PEPS3D):
            return initial_state.copy()
        initial_state = _pure_initial_vector(initial_state, n)
        return PEPS3D.from_statevector(
            initial_state,
            Lx,
            Ly,
            Lz,
            n_qubits=n,
            max_bond=bond_dim,
            cutoff=cutoff,
        )
    raise AssertionError(ansatz)  # pragma: no cover


def _apply_circuit_peps(
    peps: PEPS,
    bound_circuit: Any,
    bond_dim: int | None,
    cutoff: float,
) -> PEPS:
    """Apply a circuit to a PEPS (non-nearest-neighbour gates are SWAP-routed)."""
    return peps.apply_circuit(bound_circuit, max_bond=bond_dim, cutoff=cutoff)


def evolve_circuit(
    circuit: Any,
    ansatz: str = "mps",
    bond_dim: int | None = 64,
    *,
    path: str = "python",
    params: Mapping[str, Any] | None = None,
    grid_shape: Tuple[int, ...] | None = None,
    cutoff: float = 0.0,
    initial_state: Any = None,
) -> Any:
    """Evolve a circuit into a pure tensor network.

    Parameters
    ----------
    circuit:
        A Superfermion ``Circuit``.
    ansatz:
        ``"mps"``, ``"ttn"``, ``"peps"``, or ``"peps3d"`` (``"mera"`` /
        ``"mpo"`` raise ``NotImplementedError`` for circuit evolution).
    bond_dim:
        Maximum bond dimension (``None`` means untruncated).
    path:
        ``"python"`` (NumPy TN evolution), ``"rust"`` (native Rust MPS via
        ``QuantumDAG.evolve_mps``; TTN/PEPS decompose the Rust statevector),
        or ``"auto"`` (prefer Rust).
    params:
        Optional parameter bindings for symbolic circuits.
    grid_shape:
        PEPS grid ``(Lx, Ly)`` or PEPS3D grid ``(Lx, Ly, Lz)``; defaults to
        ``(1, n_qubits)`` / ``(1, 1, n_qubits)``.
    cutoff:
        Schmidt truncation threshold.
    initial_state:
        Optional initial pure-state tensor network (MPS/TTN/PEPS), state
        handle (Rust ``State`` / :class:`PurePythonState`), or dense state
        vector.  Density-matrix handles are rejected.  On the Rust path the
        circuit's exact dense unitary (``dag.to_unitary()``) is applied to the
        initial vector, capped at ``n_qubits <= 10``; the Python path evolves
        gate-by-gate on the tensor network without that cap.
    """
    ans = _normalize_ansatz(ansatz)
    if ans == "mera":
        raise NotImplementedError(
            "MERA cannot be evolved gate-by-gate; construct a MERA with "
            "MERA.random / MERA.from_arrays."
        )
    if ans == "mpo":
        raise NotImplementedError(
            "evolve_circuit produces pure-state networks; use ansatz in "
            "{'mps', 'ttn', 'peps', 'peps3d'} or build an MPO from a density "
            "matrix."
        )
    path = str(path).strip().lower()
    if path not in ("python", "rust", "auto"):
        raise ValueError(f"unknown path {path!r}; expected 'python', 'rust', 'auto'")
    if path == "auto":
        try:
            import superfermion._sf_core  # noqa: F401

            path = "rust"
        except Exception:
            path = "python"

    n = int(getattr(circuit, "n_qubits", 0))
    if n <= 0:
        raise ValueError("circuit must have at least one qubit")
    bound = _bind_circuit(circuit, params)
    grid = (
        None
        if grid_shape is None
        else tuple(int(v) for v in grid_shape)
    )

    if path == "python":
        tn = _initial_tn(ans, n, bond_dim, cutoff, grid, initial_state)
        if ans == "peps":
            assert isinstance(tn, PEPS)
            return _apply_circuit_peps(tn, bound, bond_dim, cutoff)
        if ans == "peps3d":
            assert isinstance(tn, PEPS3D)
            return tn.apply_circuit(bound, max_bond=bond_dim, cutoff=cutoff)
        if ans == "mps":
            assert isinstance(tn, MPS)
            tn.apply_circuit(bound, max_bond=bond_dim, cutoff=cutoff)
            return tn
        assert isinstance(tn, TTN)
        tn.apply_circuit(bound, max_bond=bond_dim, cutoff=cutoff)
        return tn

    # ---- Rust path -------------------------------------------------------
    try:
        dag = bound.to_ir()
    except Exception as exc:  # pragma: no cover - defensive
        raise ValueError(f"could not convert circuit to Rust IR: {exc}") from exc

    if initial_state is not None:
        # The Rust IR has no API to evolve an arbitrary initial vector, so build
        # the exact circuit unitary and apply it to the supplied initial state.
        if n > 10:
            raise ValueError(
                "path='rust' initial_state applies an exact dense unitary "
                f"(2**n x 2**n) and is capped at n_qubits <= 10; got n={n}. "
                "Use path='python' for larger circuits."
            )
        vec0 = _pure_initial_vector(initial_state, n)
        try:
            U = np.asarray(dag.to_unitary(), dtype=np.complex128)
        except Exception as exc:
            raise ValueError(
                f"could not build circuit unitary on Rust path: {exc}"
            ) from exc
        if U.shape != (1 << n, 1 << n):
            raise ValueError(
                f"Rust to_unitary returned shape {U.shape}, expected {(1 << n, 1 << n)}"
            )
        vec = U @ vec0
        return _build_from_vector(vec, ans, bond_dim, cutoff, grid, n)

    if ans == "mps":
        bd = (1 << (n // 2)) if bond_dim is None else int(bond_dim)
        handle = dag.evolve_mps(bd)
        return from_rust_mps(handle, max_bond=bond_dim, cutoff=cutoff)

    # TTN / PEPS / PEPS3D: obtain the exact Rust state vector, then perform
    # the deterministic tensor decomposition in Python.
    if n > 20:
        raise ValueError(
            f"n_qubits={n} is too large to densify for Rust->{ans} conversion; "
            "use ansatz='mps' with path='rust' for large circuits"
        )
    rust_state = dag.simulate_to_state("statevector", "cpu")
    vec = np.asarray(rust_state.numpy(), dtype=np.complex128).reshape(-1)
    return _build_from_vector(vec, ans, bond_dim, cutoff, grid, n)


# ---------------------------------------------------------------------------
# RunResult-producing entry point
# ---------------------------------------------------------------------------


def _probability_dict(probs: np.ndarray, n: int) -> Dict[str, float]:
    from superfermion.results import LazyDict

    if n <= 12:
        return {
            format(i, f"0{n}b"): float(p)
            for i, p in enumerate(probs)
            if p > 1e-15
        }

    def _build() -> Dict[str, float]:
        return {
            format(i, f"0{n}b"): float(p)
            for i, p in enumerate(probs)
            if p > 1e-15
        }

    return LazyDict(_build)


def _metadata_param_values(params: Mapping[str, Any] | None) -> Dict[str, Any]:
    """Serialise parameter bindings, preserving significant complex values."""
    out: Dict[str, Any] = {}
    for k, v in dict(params or {}).items():
        try:
            c = complex(v)
        except (TypeError, ValueError):
            out[str(k)] = v
            continue
        if abs(c.imag) <= 1e-12 * max(1.0, abs(c.real)):
            out[str(k)] = float(c.real)
        else:
            out[str(k)] = c
    return out


def simulate_tn(
    circuit: Any,
    ansatz: str = "mps",
    bond_dim: int | None = 64,
    *,
    path: str = "python",
    params: Mapping[str, Any] | None = None,
    shots: int = 0,
    seed: int | None = None,
    cutoff: float = 0.0,
    grid_shape: Tuple[int, ...] | None = None,
    initial_state: Any = None,
    return_tn: bool = False,
) -> Any:
    """Simulate a circuit with a tensor-network ansatz into a ``RunResult``.

    The returned :class:`superfermion.results.RunResult` is fully compatible
    with Superfermion consumers: ``counts`` use the standard bitstring-key
    convention, ``probabilities`` carry exact values, ``state`` supports
    ``numpy()`` / ``probabilities()`` / ``expectation()`` / ``variance()`` /
    ``sample()``, and ``metadata`` records the TN resource footprint.
    """
    ans = _normalize_ansatz(ansatz)
    path = str(path).strip().lower()
    if path not in ("python", "rust", "auto"):
        raise ValueError(f"unknown path {path!r}; expected 'python', 'rust', 'auto'")
    if path == "auto":
        try:
            import superfermion._sf_core  # noqa: F401

            path = "rust"
        except Exception:
            path = "python"

    n = int(getattr(circuit, "n_qubits", 0))
    if n <= 0:
        raise ValueError("circuit must have at least one qubit")
    bound = _bind_circuit(circuit, params)

    tn = evolve_circuit(
        bound,
        ansatz=ans,
        bond_dim=bond_dim,
        path=path,
        params=None,
        grid_shape=grid_shape,
        cutoff=cutoff,
        initial_state=initial_state,
    )
    if isinstance(tn, MPO):
        raise NotImplementedError("simulate_tn expects a pure-state ansatz")
    vec = np.asarray(tn.to_statevector(), dtype=np.complex128).reshape(-1)
    if vec.size != 1 << n:
        raise ValueError(f"tensor-network state has length {vec.size}, expected {1<<n}")
    nrm = float(np.linalg.norm(vec))
    if nrm <= 0:
        raise ValueError("tensor network produced the zero state")
    vec = vec / nrm

    if path == "python":
        state: Any = PurePythonState(vec, n, kind="statevector")
    else:
        if ans == "mps" and cutoff == 0.0 and initial_state is None:
            bd = (1 << (n // 2)) if bond_dim is None else int(bond_dim)
            try:
                state = bound.to_ir().simulate_to_state("mps", "cpu", bd)
            except Exception:
                state = to_sf_state(tn, path="rust")
        else:
            state = to_sf_state(tn, path="rust")

    probs = np.abs(vec) ** 2
    probs = probs / probs.sum()
    probabilities = _probability_dict(probs, n)

    counts: Dict[str, int] = {}
    n_shots = int(shots)
    if n_shots > 0:
        if path == "python":
            counts = state.sample(n_shots, seed)
        else:
            rust_seed = (
                int(np.random.default_rng().integers(0, 2**31 - 1))
                if seed is None
                else int(seed)
            )
            counts = state.sample(n_shots, rust_seed)

    grid: Tuple[int, ...] | None = None
    if ans == "peps":
        grid = (
            (1, n)
            if grid_shape is None
            else tuple(int(v) for v in grid_shape)
        )
    elif ans == "peps3d":
        grid = (
            (1, 1, n)
            if grid_shape is None
            else tuple(int(v) for v in grid_shape)
        )

    meta: Dict[str, Any] = {
        "backend": f"sf-tn-{path}",
        "method": f"tn-{ans}",
        "ansatz": ans,
        "path": path,
        "bond_dim": None if bond_dim is None else int(bond_dim),
        "num_parameters": int(getattr(tn, "num_parameters", 0)),
        "bond_dimensions": list(getattr(tn, "bond_dimensions", [])),
        "max_bond_dimension": int(getattr(tn, "max_bond_dimension", 0) or 0),
        "discarded_weight": float(getattr(tn, "discarded_weight", 0.0) or 0.0),
        "truncation_events": int(getattr(tn, "truncation_events", 0) or 0),
        "n_qubits": n,
        "grid_shape": grid,
        "parameter_values": _metadata_param_values(params),
        "state_method": getattr(state, "method", None),
    }

    from superfermion.results import RunResult

    result = RunResult(
        counts=counts,
        probabilities=probabilities,
        state=state,
        statevector=vec.copy(),
        shots=n_shots,
        circuit=circuit,
        metadata=meta,
    )
    if return_tn:
        return result, tn
    return result


__all__ = [
    "PurePythonState",
    "from_rust_mps",
    "from_sf_state",
    "from_sf_cat",
    "to_sf_state",
    "evolve_circuit",
    "simulate_tn",
]
