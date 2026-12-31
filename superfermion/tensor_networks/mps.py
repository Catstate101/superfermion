"""Matrix Product State (MPS) and Matrix Product Operator (MPO) ansatze.

Conventions
-----------
* ``MPS`` tensors have shape ``(D_left, 2, D_right)`` in site order
  ``q = 0, 1, ..., n-1`` (qubit ``q`` is the q-th tensor).  ``to_statevector``
  returns a little-endian vector (qubit 0 = least significant bit), matching
  ``superfermion.State.numpy()``.
* ``MPO`` tensors have shape ``(D_left, d_in, d_out, D_right)`` and represent
  matrix elements ``A[out, in]`` on the computational basis, with
  ``to_dense_matrix`` returning a ``(2**n, 2**n)`` array whose row index is
  the little-endian output bit string and column index the input bit string.
* Gates passed to ``apply_gate`` are indexed little-endian over the given
  ``qubits`` sequence (bit ``i`` of the matrix index belongs to ``qubits[i]``),
  matching ``superfermion.Circuit.to_unitary``.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from ._common import (
    TRUNCATION_WEIGHT_TOL,
    choose_schmidt_keep,
    counts_key_from_bits,
    expectation_dense_terms,
    iter_circuit_gates,
    parse_observable,
    pauli_matrix,
    real_if_close,
    sample_counts_from_probabilities,
    svd_truncate,
    tensor_to_vec,
    validate_bond_cutoff,
    validate_prune_tol,
    validate_qubit_indices,
    vec_to_tensor,
)

_SWAP_LITTLE = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
    dtype=np.complex128,
)
_PRUNE_TOL = 1e-12
# Cached transposed Pauli basis flattened over (in, out), row = Pauli code.
_PAULI_BASIS_MAT = np.stack(
    [pauli_matrix(code).T.reshape(4) for code in range(4)], axis=0
)


def _reorder_two_qubit_gate(U: np.ndarray, qubits: Sequence[int], target: Sequence[int]) -> np.ndarray:
    """Re-express a 2-qubit little-endian gate on a different qubit ordering."""
    qubits = list(qubits)
    target = list(target)
    if qubits == target:
        return np.asarray(U, dtype=np.complex128)
    if qubits == target[::-1]:
        perm = np.array([0, 2, 1, 3], dtype=np.int64)
        return np.asarray(U, dtype=np.complex128)[np.ix_(perm, perm)]
    raise ValueError(f"cannot reorder gate from qubits {qubits} to {target}")


class MPS:
    """Finite Matrix Product State with exact/approximate gate application."""

    def __init__(
        self,
        tensors: Sequence[Any],
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
        discarded_weight: float = 0.0,
        truncation_events: int = 0,
    ) -> None:
        cap, cut = validate_bond_cutoff(max_bond, cutoff)
        ts = [np.asarray(t, dtype=np.complex128) for t in tensors]
        if not ts:
            raise ValueError("MPS needs at least one tensor")
        n = len(ts)
        for q, t in enumerate(ts):
            if t.ndim != 3:
                raise ValueError(
                    f"MPS tensor {q} must have shape (D_left, 2, D_right), got {t.shape}"
                )
            if t.shape[1] != 2:
                raise ValueError(f"MPS tensor {q} physical dimension must be 2")
            if q > 0 and t.shape[0] != ts[q - 1].shape[2]:
                raise ValueError(
                    f"bond mismatch between tensor {q-1} (right {ts[q-1].shape[2]}) "
                    f"and tensor {q} (left {t.shape[0]})"
                )
        if ts[0].shape[0] != 1 or ts[-1].shape[2] != 1:
            raise ValueError("open-boundary MPS must have leftmost/rightmost bond dimension 1")
        self.tensors: List[np.ndarray] = ts
        self.max_bond = cap
        self.cutoff = cut
        self.discarded_weight = float(discarded_weight)
        self.truncation_events = int(truncation_events)
        # Mixed-canonical gauge tracker: sites [0, _lc_prefix) are left-canonical
        # and sites [_rc_start, n) are right-canonical.  The defaults are the
        # conservative (no guaranteed canonical sites) values.
        self._lc_prefix = 0
        self._rc_start = n

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @classmethod
    def product_state(cls, states: Sequence[Any]) -> "MPS":
        """Product state from per-qubit states.

        Each element may be a length-2 amplitude array or a bit ``0``/``1``
        (also accepted as characters ``'0'``/``'1'``).
        """
        tensors = []
        for q, item in enumerate(states):
            if isinstance(item, str) and len(item) == 1:
                if item not in ("0", "1"):
                    raise ValueError(f"invalid product-state bit {item!r}")
                v = np.array([1.0, 0.0]) if item == "0" else np.array([0.0, 1.0])
            elif isinstance(item, (int, np.integer)) and int(item) in (0, 1):
                v = np.array([1.0, 0.0]) if int(item) == 0 else np.array([0.0, 1.0])
            else:
                v = np.asarray(item, dtype=np.complex128).reshape(-1)
                if v.size != 2:
                    raise ValueError(f"qubit {q} product state must have length 2")
            tensors.append(v.reshape(1, 2, 1))
        return cls(tensors)

    @classmethod
    def zero_state(cls, n_qubits: int) -> "MPS":
        return cls.product_state(["0"] * int(n_qubits))

    @classmethod
    def ghz_state(cls, n_qubits: int) -> "MPS":
        n = int(n_qubits)
        if n < 1:
            raise ValueError("n_qubits must be >= 1")
        if n == 1:
            t = np.zeros((1, 2, 1), dtype=np.complex128)
            t[0, 0, 0] = 1.0 / np.sqrt(2)
            t[0, 1, 0] = 1.0 / np.sqrt(2)
            return cls([t])
        tensors: List[np.ndarray] = []
        for q in range(n):
            if q == 0:
                t = np.zeros((1, 2, 2), dtype=np.complex128)
                t[0, 0, 0] = 1.0 / np.sqrt(2)
                t[0, 1, 1] = 1.0 / np.sqrt(2)
            elif q == n - 1:
                t = np.zeros((2, 2, 1), dtype=np.complex128)
                t[0, 0, 0] = 1.0
                t[1, 1, 0] = 1.0
            else:
                t = np.zeros((2, 2, 2), dtype=np.complex128)
                t[0, 0, 0] = 1.0
                t[1, 1, 1] = 1.0
            tensors.append(t)
        return cls(tensors)

    @classmethod
    def _from_validated(
        cls,
        tensors: List[np.ndarray],
        max_bond: int | None,
        cutoff: float,
        discarded_weight: float,
        truncation_events: int,
    ) -> "MPS":
        """Build an MPS from already-validated complex128 tensors."""
        mps = cls.__new__(cls)
        mps.tensors = tensors
        mps.max_bond = max_bond
        mps.cutoff = float(cutoff)
        mps.discarded_weight = float(discarded_weight)
        mps.truncation_events = int(truncation_events)
        # Sequential Schmidt decompositions leave sites 0..n-2 left-canonical.
        mps._lc_prefix = len(tensors) - 1
        mps._rc_start = len(tensors)
        return mps

    @classmethod
    def from_statevector(
        cls,
        psi: Any,
        n_qubits: int | None = None,
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
        prune_tol: float = _PRUNE_TOL,
    ) -> "MPS":
        """Exact (or Schmidt-truncated) MPS decomposition of a dense vector.

        Numerical-zero Schmidt slots are pruned by default (``prune_tol``
        relative to the leading singular value), yielding minimal bond
        dimensions; pass ``prune_tol=0.0`` to preserve raw cap-sized slots.
        Zero-weight pruning is exact and does not count as a truncation event.

        The sequential SVD loop is inlined (single pass, no per-cut helper,
        sharing the exact ``choose_schmidt_keep`` truncation rule with
        :func:`svd_truncate`) to keep dense-to-MPS construction fast.
        ``cutoff`` is a cumulative discarded-weight budget and ``max_bond``
        must be ``>= 1`` (or ``None``).
        """
        cap, cut = validate_bond_cutoff(max_bond, cutoff)
        p_tol = validate_prune_tol(prune_tol)
        vec = np.asarray(psi, dtype=np.complex128).reshape(-1)
        if n_qubits is None:
            if vec.size < 1:
                raise ValueError("statevector must be non-empty")
            n_qubits = int(round(np.log2(vec.size)))
            if 2 ** n_qubits != vec.size:
                raise ValueError(f"vector length {vec.size} is not a power of 2")
        n = int(n_qubits)
        if n < 1:
            raise ValueError("n_qubits must be >= 1")
        if vec.size != 2 ** n:
            raise ValueError(f"vector length {vec.size} != 2**{n}")
        if n == 1:
            return cls._from_validated(
                [vec.reshape(1, 2, 1)], cap, cut, 0.0, 0
            )

        # Little-endian vector -> rank-n tensor with axis q = qubit q, then
        # left-to-right sequential Schmidt decomposition (TT-SVD).
        rev = tuple(range(n - 1, -1, -1))
        C = np.transpose(vec.reshape((2,) * n), rev).reshape((1,) + (2,) * n)
        tensors: List[np.ndarray] = []
        discarded = 0.0
        events = 0
        svd = np.linalg.svd
        rest = 1 << (n - 1)
        for k in range(n - 1):
            Dl = C.shape[0]
            U, S, Vh = svd(C.reshape(Dl * 2, rest), full_matrices=False)
            keep = choose_schmidt_keep(S, cap, cut, prune_tol=p_tol)
            if keep < int(S.size):
                removed = S[keep:]
                dropped = float(np.dot(removed, removed))
                if dropped > TRUNCATION_WEIGHT_TOL:
                    events += 1
                    discarded += dropped
                U = U[:, :keep]
                S = S[:keep]
                Vh = Vh[:keep, :]
            Dr = int(S.size)
            tensors.append(U.reshape(Dl, 2, Dr))
            C = (S[:, None] * Vh).reshape((Dr,) + (2,) * (n - k - 1))
            rest >>= 1
        tensors.append(C.reshape(C.shape[0], 2, 1))
        return cls._from_validated(tensors, cap, cut, discarded, events)

    # ------------------------------------------------------------------
    # Basic properties
    # ------------------------------------------------------------------
    @property
    def n_qubits(self) -> int:
        return len(self.tensors)

    @property
    def num_sites(self) -> int:
        return len(self.tensors)

    @property
    def bond_dimensions(self) -> List[int]:
        return [int(t.shape[2]) for t in self.tensors[:-1]]

    @property
    def max_bond_dimension(self) -> int:
        dims = self.bond_dimensions
        return max(dims) if dims else 1

    @property
    def num_parameters(self) -> int:
        return int(sum(int(t.size) for t in self.tensors))

    def num_parameters_of(self) -> int:
        return self.num_parameters

    @property
    def nbytes(self) -> int:
        return int(sum(int(t.nbytes) for t in self.tensors))

    def copy(self) -> "MPS":
        clone = MPS(
            [t.copy() for t in self.tensors],
            max_bond=self.max_bond,
            cutoff=self.cutoff,
            discarded_weight=self.discarded_weight,
            truncation_events=self.truncation_events,
        )
        clone._lc_prefix = self._lc_prefix
        clone._rc_start = self._rc_start
        return clone

    # ------------------------------------------------------------------
    # Conversion and contraction
    # ------------------------------------------------------------------
    def to_statevector(self) -> np.ndarray:
        env = np.ones(1, dtype=np.complex128)
        for t in self.tensors:
            env = np.tensordot(env, t, axes=([-1], [0]))
        n = self.n_qubits
        env = env[..., 0].reshape((2,) * n)
        return tensor_to_vec(env, n)

    def to_dense(self) -> np.ndarray:
        return vec_to_tensor(self.to_statevector(), self.n_qubits)

    def norm_squared(self) -> float:
        E = np.ones((1, 1), dtype=np.complex128)
        for A in self.tensors:
            tmp = np.tensordot(E, A, axes=([0], [0]))  # (l_bra, s, r)
            E = np.einsum("bsr,bsv->rv", tmp, A.conj())
        val = float(np.real(E[0, 0]))
        return max(val, 0.0)

    def norm(self) -> float:
        return float(np.sqrt(self.norm_squared()))

    def overlap(self, other: "MPS") -> complex:
        """Return ``<self|other>``."""
        if not isinstance(other, MPS):
            other = MPS.from_statevector(other, self.n_qubits)
        if other.n_qubits != self.n_qubits:
            raise ValueError("MPS overlap requires equal qubit counts")
        E = np.ones((1, 1), dtype=np.complex128)
        for A, B in zip(self.tensors, other.tensors):
            tmp = np.tensordot(E, A.conj(), axes=([0], [0]))  # (l_B, s, r_A)
            E = np.einsum("bsr,bst->rt", tmp, B)
        return complex(E[0, 0])

    def fidelity(self, other: Any) -> float:
        """Pure-state fidelity ``|<self|other>|^2 / (||self||^2 ||other||^2)``."""
        if not isinstance(other, MPS):
            other_vec = np.asarray(other, dtype=np.complex128).reshape(-1)
            ov = np.vdot(other_vec, self.to_statevector())
            denom = self.norm_squared() * float(np.vdot(other_vec, other_vec).real)
            return float(abs(ov) ** 2 / denom) if denom > 0 else 0.0
        ov = abs(self.overlap(other)) ** 2
        denom = self.norm_squared() * other.norm_squared()
        return float(ov / denom) if denom > 0 else 0.0

    def to_density_matrix(self) -> np.ndarray:
        v = self.to_statevector()
        return np.outer(v, v.conj())

    # ------------------------------------------------------------------
    # Operator expectations
    # ------------------------------------------------------------------
    def _term_expectation_transfer(
        self, codes: Sequence[int]
    ) -> complex:
        E = np.ones((1, 1), dtype=np.complex128)
        for q, A in enumerate(self.tensors):
            O = pauli_matrix(int(codes[q]))
            if int(codes[q]) == 0:
                E = np.einsum("ab,asr,bsv->rv", E, A, A.conj())
            else:
                E = np.einsum("ab,asr,ts,btv->rv", E, A, O, A.conj())
        return complex(E[0, 0])

    def expectation(self, observable: Any, *, normalize: bool = True) -> float | complex:
        """Expectation value via exact MPS transfer-matrix contraction."""
        terms = parse_observable(observable, self.n_qubits)
        total = 0.0 + 0.0j
        for codes, coeff in terms:
            total += coeff * self._term_expectation_transfer(codes)
        if normalize:
            ns = self.norm_squared()
            if ns > 0:
                total = total / ns
        return real_if_close(total)

    def expectation_mpo(self, mpo: "MPO", *, normalize: bool = True) -> float | complex:
        """Return ``<psi|MPO|psi>`` via a three-layer transfer contraction."""
        if mpo.n_qubits != self.n_qubits:
            raise ValueError("MPS and MPO qubit counts differ")
        E = np.ones((1, 1, 1), dtype=np.complex128)  # (ket_bond, bra_bond, mpo_bond)
        for A, W in zip(self.tensors, mpo.tensors):
            E = np.einsum(
                "abc,aip,bjq,cijd->pqd",
                E,
                A,
                A.conj(),
                W,
            )
        val = complex(E[0, 0, 0])
        if normalize:
            ns = self.norm_squared()
            if ns > 0:
                val = val / ns
        return real_if_close(val)

    # ------------------------------------------------------------------
    # Gate application
    # ------------------------------------------------------------------
    def apply_one_site_gate(self, U: np.ndarray, q: int) -> "MPS":
        U = np.asarray(U, dtype=np.complex128)
        if U.shape != (2, 2):
            raise ValueError("one-site gate must be a 2x2 matrix")
        q = validate_qubit_indices([q], self.n_qubits)[0]
        A = self.tensors[q]
        # new[l, o, r] = sum_s U[o, s] A[l, s, r]
        self.tensors[q] = np.einsum("os,lsr->lor", U, A)
        return self

    def _right_qr_site(self, q: int) -> None:
        """Make site ``q`` right-canonical and push the factor into ``q-1``."""
        A = self.tensors[q]
        Dl, d, Dr = A.shape
        M = A.reshape(Dl, d * Dr)
        Q, R = np.linalg.qr(M.T)
        r = Q.shape[1]
        self.tensors[q] = Q.T.reshape(r, d, Dr)
        prev = self.tensors[q - 1]
        self.tensors[q - 1] = np.einsum("lsa,ar->lsr", prev, R.T)

    def _left_qr_site(self, q: int) -> None:
        """Make site ``q`` left-canonical and push the factor into ``q+1``."""
        A = self.tensors[q]
        Dl, d, Dr = A.shape
        M = A.reshape(Dl * d, Dr)
        Q, R = np.linalg.qr(M)
        r = Q.shape[1]
        self.tensors[q] = Q.reshape(Dl, d, r)
        nxt = self.tensors[q + 1]
        self.tensors[q + 1] = np.einsum("lr,rsw->lsw", R, nxt)

    def _ensure_gauge_for(self, lo: int) -> None:
        """Bring the orthogonal centre onto sites ``lo, lo+1`` incrementally."""
        target_rc = lo + 2
        if self._rc_start > target_rc:
            for q in range(self._rc_start - 1, target_rc - 1, -1):
                self._right_qr_site(q)
            self._rc_start = target_rc
            self._lc_prefix = min(self._lc_prefix, lo + 1)
        if self._lc_prefix < lo:
            for q in range(self._lc_prefix, lo):
                self._left_qr_site(q)
            self._lc_prefix = lo
        self._rc_start = max(self._rc_start, lo + 1)

    def apply_two_site_gate(
        self,
        U: np.ndarray,
        qubits: Sequence[int],
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
    ) -> "MPS":
        if len(qubits) != 2:
            raise ValueError("two-site gate requires exactly 2 qubits")
        U = np.asarray(U, dtype=np.complex128)
        if U.shape != (4, 4):
            raise ValueError("two-site gate must be a 4x4 matrix")
        q0, q1 = validate_qubit_indices(qubits, self.n_qubits)
        if q0 == q1:
            raise ValueError("two-site gate requires distinct qubits")
        a, b = (q0, q1) if q0 < q1 else (q1, q0)
        U = _reorder_two_qubit_gate(U, [q0, q1], [a, b])
        eff_max = self.max_bond if max_bond is None else max_bond
        cap, cut = validate_bond_cutoff(eff_max, cutoff)
        if b == a + 1:
            self._apply_two_site_adjacent(U, a, cap, cut)
            return self
        # route qubit a next to b with exact nearest-neighbour SWAPs (no
        # truncation or counter updates), apply the gate, then undo routing.
        for i in range(a, b - 1):
            self._apply_two_site_adjacent(_SWAP_LITTLE, i, None, 0.0)
        self._apply_two_site_adjacent(U, b - 1, cap, cut)
        for i in range(b - 2, a - 1, -1):
            self._apply_two_site_adjacent(_SWAP_LITTLE, i, None, 0.0)
        return self

    def _apply_two_site_adjacent(
        self,
        U: np.ndarray,
        a: int,
        max_bond: int | None,
        cutoff: float,
        *,
        prune_tol: float | None = None,
    ) -> None:
        if prune_tol is None:
            prune_tol = _PRUNE_TOL
        A = self.tensors[a]  # (Dl, 2, Da)
        B = self.tensors[a + 1]  # (Da, 2, Dr)
        Dl, _, Da = A.shape
        Dr = B.shape[2]
        rank_bound = min(Dl * 2, 2 * Dr)
        if (max_bond is not None and rank_bound > int(max_bond)) or cutoff > 0.0:
            self._ensure_gauge_for(a)
            A = self.tensors[a]
            B = self.tensors[a + 1]
        theta = np.tensordot(A, B, axes=([2], [0]))  # (Dl, s_a, s_b, Dr)
        th = theta.transpose(0, 2, 1, 3).reshape(Dl, 4, Dr)  # little-endian middle
        new = np.einsum("oi,lir->lor", U, th)  # (Dl, 4, Dr)
        theta_new = new.reshape(Dl, 2, 2, Dr).transpose(0, 2, 1, 3)  # (l, sa', sb', r)
        M = theta_new.reshape(Dl * 2, 2 * Dr)
        Us, S, Vh, dropped = svd_truncate(
            M, max_bond=max_bond, cutoff=cutoff, prune_tol=prune_tol
        )
        Dr_new = Us.shape[1]
        dropped_val = float(dropped)
        if dropped_val > TRUNCATION_WEIGHT_TOL:
            self.discarded_weight += dropped_val
            self.truncation_events += 1
        self.tensors[a] = Us.reshape(Dl, 2, Dr_new)
        self.tensors[a + 1] = (S[:, None] * Vh).reshape(Dr_new, 2, Dr)
        if self._lc_prefix >= a:
            self._lc_prefix = a + 1
        self._rc_start = max(self._rc_start, a + 2)

    def apply_gate(
        self,
        U: np.ndarray,
        qubits: int | Sequence[int],
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
    ) -> "MPS":
        """Apply a 1- or 2-qubit gate (little-endian over ``qubits``)."""
        validate_bond_cutoff(max_bond, cutoff)
        if isinstance(qubits, (int, np.integer, bool, np.bool_)):
            qlist = [qubits]
        else:
            try:
                qlist = list(qubits)
            except TypeError as exc:
                raise ValueError(
                    f"qubits must be an int or a sequence of ints, got {qubits!r}"
                ) from exc
        if len(qlist) == 1:
            return self.apply_one_site_gate(U, qlist[0])
        if len(qlist) == 2:
            return self.apply_two_site_gate(
                U, qlist, max_bond=max_bond, cutoff=cutoff
            )
        raise NotImplementedError("MPS.apply_gate supports 1- and 2-qubit gates")

    def apply_circuit(
        self,
        circuit: Any,
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
        params: Mapping[str, Any] | None = None,
    ) -> "MPS":
        n = self.n_qubits
        eff_max = self.max_bond if max_bond is None else max_bond
        cap, cut = validate_bond_cutoff(eff_max, cutoff)
        wire_at_site = list(range(n))
        site_of_wire = list(range(n))
        routed = False

        def swap_adjacent(s: int) -> None:
            # Routing SWAPs are exact: never truncate or touch counters.
            self._apply_two_site_adjacent(_SWAP_LITTLE, s, None, 0.0)
            w0, w1 = wire_at_site[s], wire_at_site[s + 1]
            wire_at_site[s], wire_at_site[s + 1] = w1, w0
            site_of_wire[w0] = s + 1
            site_of_wire[w1] = s

        for name, qubits, U in iter_circuit_gates(circuit, params):
            if len(qubits) not in (1, 2):
                raise NotImplementedError(
                    f"MPS gate application does not support {len(qubits)}-qubit gate {name!r}"
                )
            if len(qubits) == 1:
                q = validate_qubit_indices([qubits[0]], n)[0]
                self.apply_one_site_gate(U, site_of_wire[q])
                continue
            q0, q1 = validate_qubit_indices(qubits, n)
            if q0 == q1:
                raise ValueError("two-site gate requires distinct qubits")
            p0 = site_of_wire[q0]
            p1 = site_of_wire[q1]
            if abs(p0 - p1) > 1:
                routed = True
                if p0 < p1:
                    for s in range(p0, p1 - 1):
                        swap_adjacent(s)
                    p0 = p1 - 1
                else:
                    for s in range(p0, p1 + 1, -1):
                        swap_adjacent(s - 1)
                    p0 = p1 + 1
            a, b = (p0, p1) if p0 < p1 else (p1, p0)
            order = [wire_at_site[a], wire_at_site[b]]
            U_ab = _reorder_two_qubit_gate(U, [q0, q1], order)
            self._apply_two_site_adjacent(U_ab, a, cap, cut)
        if routed:
            # Restore logical wire order once at the end of the circuit.
            for target in range(n):
                pos = wire_at_site.index(target)
                while pos > target:
                    s = pos - 1
                    self._apply_two_site_adjacent(_SWAP_LITTLE, s, None, 0.0)
                    w0, w1 = wire_at_site[s], wire_at_site[s + 1]
                    wire_at_site[s], wire_at_site[s + 1] = w1, w0
                    site_of_wire[w0] = s + 1
                    site_of_wire[w1] = s
                    pos -= 1
            if (cap is not None and self.max_bond_dimension > cap) or cut > 0.0:
                self.compress(max_bond=cap, cutoff=cut)
        return self

    # ------------------------------------------------------------------
    # Canonicalisation / compression / sampling / entanglement
    # ------------------------------------------------------------------
    def _right_canonicalize_from(self, stop: int) -> None:
        """Sweep from right to ``stop`` (inclusive) making sites > stop right-canonical."""
        n = self.n_qubits
        if stop >= n - 1:
            return
        for q in range(n - 1, stop, -1):
            self._right_qr_site(q)
        self._rc_start = stop + 1
        self._lc_prefix = min(self._lc_prefix, stop)

    def _left_canonicalize_until(self, stop: int) -> None:
        """Sweep from left to ``stop`` (inclusive) making sites < stop left-canonical."""
        n = self.n_qubits
        limit = n - 1 if stop >= n - 1 else stop
        if limit <= 0:
            return
        for q in range(0, limit):
            self._left_qr_site(q)
        self._lc_prefix = limit
        self._rc_start = max(self._rc_start, limit + 1)

    def canonicalize(self, center: int = 0) -> "MPS":
        """Bring the MPS to mixed-canonical form with orthogonality centre ``center``."""
        n = self.n_qubits
        center = int(center)
        if not 0 <= center < n:
            raise ValueError(f"center must be in [0, {n})")
        # right sweep to center: sites center+1..n-1 right-canonical
        for q in range(n - 1, center, -1):
            self._right_qr_site(q)
        # left sweep to center: sites 0..center-1 left-canonical
        for q in range(0, center):
            self._left_qr_site(q)
        self._lc_prefix = center
        self._rc_start = center + 1
        return self

    def compress(
        self,
        max_bond: int | None = None,
        cutoff: float = 0.0,
        *,
        prune_tol: float = _PRUNE_TOL,
    ) -> "MPS":
        """Variational-free SVD compression sweep (right-canonical, then truncate left->right)."""
        cap, cut = validate_bond_cutoff(max_bond, cutoff)
        validate_prune_tol(prune_tol)
        n = self.n_qubits
        if n > 1:
            self._right_canonicalize_from(0)
        for q in range(0, n - 1):
            A = self.tensors[q]
            Dl, d, Dr = A.shape
            M = A.reshape(Dl * d, Dr)
            U, S, Vh, dropped = svd_truncate(
                M, max_bond=cap, cutoff=cut, prune_tol=prune_tol
            )
            r = U.shape[1]
            dropped_val = float(dropped)
            if dropped_val > TRUNCATION_WEIGHT_TOL:
                self.discarded_weight += dropped_val
                self.truncation_events += 1
            self.tensors[q] = U.reshape(Dl, d, r)
            carry = S[:, None] * Vh
            nxt = self.tensors[q + 1]
            self.tensors[q + 1] = np.einsum("lr,rsw->lsw", carry, nxt)
        self._lc_prefix = max(0, n - 1)
        self._rc_start = n
        self.max_bond = cap if cap is not None else self.max_bond
        return self

    def right_environments(self) -> List[np.ndarray]:
        n = self.n_qubits
        R: List[np.ndarray] = [None] * (n + 1)  # type: ignore[list-item]
        R[n] = np.ones((1, 1), dtype=np.complex128)
        for q in range(n - 1, -1, -1):
            A = self.tensors[q]
            R[q] = np.einsum("lsr,msv,rv->lm", A, A.conj(), R[q + 1])
        return R

    def probabilities(self) -> np.ndarray:
        """Full measurement probability vector (little-endian index); dense."""
        v = self.to_statevector()
        p = np.abs(v) ** 2
        s = p.sum()
        return p / s if s > 0 else p

    def sample(self, shots: int = 1000, seed: int | None = None) -> Dict[str, int]:
        """Sequential MPS sampling without densifying (vectorized over shots)."""
        n = self.n_qubits
        n_shots = int(shots)
        if n_shots <= 0:
            return {}
        R = self.right_environments()
        rng = np.random.default_rng(seed)
        V = np.ones((n_shots, 1), dtype=np.complex128)
        idx = np.zeros(n_shots, dtype=np.int64)
        for q in range(n):
            A = self.tensors[q]
            nv0 = V @ A[:, 0, :]  # (shots, Dr)
            nv1 = V @ A[:, 1, :]
            Rq = R[q + 1]
            w0 = np.maximum(
                np.real(np.sum((nv0 @ Rq) * nv0.conj(), axis=1)), 0.0
            )
            w1 = np.maximum(
                np.real(np.sum((nv1 @ Rq) * nv1.conj(), axis=1)), 0.0
            )
            total = w0 + w1
            safe = np.where(total > 0, total, 1.0)
            p0 = np.where(total > 0, w0 / safe, 1.0)
            pick1 = rng.random(n_shots) >= p0
            idx |= pick1.astype(np.int64) << q
            V = np.where(pick1[:, None], nv1, nv0)
            norms = np.linalg.norm(V, axis=1)
            nz = norms > 0
            if np.any(nz):
                V[nz] = V[nz] / norms[nz, None]
        counts: Dict[str, int] = {}
        uniq, freq = np.unique(idx, return_counts=True)
        for value, count in zip(uniq, freq):
            counts[format(int(value), f"0{n}b")] = int(count)
        return counts

    def schmidt_values(self, bond: int) -> np.ndarray:
        """Schmidt coefficients across the bond between qubits ``bond-1`` and ``bond``.

        Returns the singular values of the bipartition, normalised so that
        ``sum(s**2) == 1``.  Their squares are the Schmidt probabilities used
        by :meth:`entanglement_entropy`.
        """
        n = self.n_qubits
        bond = int(bond)
        if not 1 <= bond < n:
            raise ValueError(f"bond must be in [1, {n - 1}]")
        # left part: (2**bond, Dl)
        L = self.tensors[0].reshape(2, -1)
        for q in range(1, bond):
            A = self.tensors[q]
            L = np.einsum("pd,dsr->psr", L, A).reshape(L.shape[0] * 2, -1)
        # right part: (Dr, 2**(n-bond))
        R = self.tensors[-1][:, :, 0].reshape(-1, 2)
        for q in range(n - 2, bond - 1, -1):
            A = self.tensors[q]
            R = np.einsum("lsr,rt->lst", A, R).reshape(A.shape[0], -1)
        M = L @ R
        s = np.linalg.svd(M, compute_uv=False)
        norm = float(np.linalg.norm(s))
        return s / norm if norm > 0 else s

    def entanglement_entropy(self, bond: int) -> float:
        """Von Neumann entropy (natural log) across ``bond``."""
        sv = self.schmidt_values(bond)
        p = sv ** 2
        p = p[p > 1e-15]
        return float(-np.sum(p * np.log(p)))

    # ------------------------------------------------------------------
    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"MPS(n_qubits={self.n_qubits}, bonds={self.bond_dimensions}, "
            f"num_parameters={self.num_parameters})"
        )


class MPO:
    """Finite Matrix Product Operator with shape ``(D_l, in, out, D_r)`` tensors."""

    def __init__(
        self,
        tensors: Sequence[Any],
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
        discarded_weight: float = 0.0,
        truncation_events: int = 0,
    ) -> None:
        cap, cut = validate_bond_cutoff(max_bond, cutoff)
        raw = [np.asarray(t) for t in tensors]
        if not raw:
            raise ValueError("MPO needs at least one tensor")
        # Preserve purely real float64 tensors (real MPOs then use half the
        # memory of complex128); any other dtype is promoted to complex128.
        if all(t.dtype == np.float64 for t in raw):
            ts = raw
        else:
            ts = [t.astype(np.complex128, copy=False) for t in raw]
        for q, t in enumerate(ts):
            if t.ndim != 4:
                raise ValueError(
                    f"MPO tensor {q} must have shape (D_l, in, out, D_r), got {t.shape}"
                )
            if t.shape[1] != 2 or t.shape[2] != 2:
                raise ValueError(f"MPO tensor {q} physical dims must be 2x2")
            if q > 0 and t.shape[0] != ts[q - 1].shape[3]:
                raise ValueError(f"MPO bond mismatch at tensor {q}")
        if ts[0].shape[0] != 1 or ts[-1].shape[3] != 1:
            raise ValueError("open-boundary MPO must have boundary bond dim 1")
        self.tensors: List[np.ndarray] = ts
        self.max_bond = cap
        self.cutoff = cut
        self.discarded_weight = float(discarded_weight)
        self.truncation_events = int(truncation_events)

    # ------------------------------------------------------------------
    @property
    def n_qubits(self) -> int:
        return len(self.tensors)

    @property
    def bond_dimensions(self) -> List[int]:
        return [int(t.shape[3]) for t in self.tensors[:-1]]

    @property
    def max_bond_dimension(self) -> int:
        dims = self.bond_dimensions
        return max(dims) if dims else 1

    @property
    def num_parameters(self) -> int:
        return int(sum(int(t.size) for t in self.tensors))

    def num_parameters_of(self) -> int:
        return self.num_parameters

    @property
    def nbytes(self) -> int:
        return int(sum(int(t.nbytes) for t in self.tensors))

    def copy(self) -> "MPO":
        return MPO(
            [t.copy() for t in self.tensors],
            max_bond=self.max_bond,
            cutoff=self.cutoff,
            discarded_weight=self.discarded_weight,
            truncation_events=self.truncation_events,
        )

    # ------------------------------------------------------------------
    @classmethod
    def identity(cls, n_qubits: int) -> "MPO":
        if isinstance(n_qubits, (bool, np.bool_)) or not isinstance(
            n_qubits, (int, np.integer)
        ):
            raise ValueError(
                f"MPO.identity requires an integer n_qubits >= 1, got {n_qubits!r}"
            )
        n = int(n_qubits)
        if n < 1:
            raise ValueError(
                f"MPO.identity requires n_qubits >= 1, got {n_qubits!r}"
            )
        tensors = []
        for q in range(n):
            t = np.zeros((1, 2, 2, 1), dtype=np.complex128)
            t[0, 0, 0, 0] = 1.0
            t[0, 1, 1, 0] = 1.0
            tensors.append(t)
        return cls(tensors)

    @classmethod
    def product_operators(cls, ops: Sequence[np.ndarray]) -> "MPO":
        """Product MPO from single-qubit 2x2 matrices."""
        tensors = []
        for q, op in enumerate(ops):
            op = np.asarray(op, dtype=np.complex128)
            if op.shape != (2, 2):
                raise ValueError(f"operator {q} must be 2x2")
            t = np.zeros((1, 2, 2, 1), dtype=np.complex128)
            t[0, :, :, 0] = op.T  # tensor index (in, out) corresponds to matrix [out, in]
            tensors.append(t)
        return cls(tensors)

    @classmethod
    def from_dense_matrix(
        cls,
        matrix: Any,
        n_qubits: int | None = None,
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
    ) -> "MPO":
        """Exact / truncated MPO decomposition of a ``(2**n, 2**n)`` matrix."""
        cap, cut = validate_bond_cutoff(max_bond, cutoff)
        A = np.asarray(matrix, dtype=np.complex128)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("matrix must be square (2**n, 2**n)")
        dim = A.shape[0]
        if dim < 2:
            raise ValueError(
                f"matrix dimension {dim} is too small; MPO.from_dense_matrix "
                "requires n_qubits >= 1 (matrix dimension >= 2)"
            )
        if n_qubits is None:
            n_qubits = int(round(np.log2(dim)))
            if 2 ** n_qubits != dim:
                raise ValueError(f"matrix dimension {dim} is not a power of 2")
        n = int(n_qubits)
        if n < 1:
            raise ValueError(
                f"MPO.from_dense_matrix requires n_qubits >= 1, got {n_qubits!r}"
            )
        if dim != 2 ** n:
            raise ValueError(f"matrix dimension {dim} != 2**{n}")
        T = A.reshape((2,) * n + (2,) * n)
        # original axes: out_{n-1}..out_0, in_{n-1}..in_0
        perm: List[int] = []
        for q in range(n):
            perm.append(n + (n - 1 - q))  # in_q
            perm.append(n - 1 - q)  # out_q
        Tp = T.transpose(perm).reshape((4,) * n)
        if n == 1:
            t = np.zeros((1, 2, 2, 1), dtype=np.complex128)
            t[0, :, :, 0] = A.T
            return cls([t], max_bond=cap, cutoff=cut)
        tensors: List[np.ndarray] = []
        discarded = 0.0
        events = 0
        C = Tp.reshape((1,) + (4,) * n)
        for k in range(n - 1):
            Dl = C.shape[0]
            rest = int(np.prod(C.shape[2:])) if C.ndim > 2 else 1
            M = C.reshape(Dl * 4, rest)
            U, S, Vh, dropped = svd_truncate(
                M, max_bond=cap, cutoff=cut
            )
            Dr = U.shape[1]
            if dropped > TRUNCATION_WEIGHT_TOL:
                events += 1
                discarded += dropped
            tensors.append(U.reshape(Dl, 2, 2, Dr))
            C = (S[:, None] * Vh).reshape((Dr,) + (4,) * (n - k - 1))
        tensors.append(C.reshape(C.shape[0], 2, 2, 1))
        return cls(
            tensors,
            max_bond=cap,
            cutoff=cut,
            discarded_weight=discarded,
            truncation_events=events,
        )

    @classmethod
    def from_density_matrix(
        cls,
        rho: Any,
        n_qubits: int | None = None,
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
    ) -> "MPO":
        return cls.from_dense_matrix(rho, n_qubits, max_bond=max_bond, cutoff=cutoff)

    @classmethod
    def heisenberg(cls, n_qubits: int, coupling: float = 0.25) -> "MPO":
        """Specialized open-boundary isotropic Heisenberg MPO.

        Builds ``coupling * sum_{i=0}^{n-2} (X_i X_{i+1} + Y_i Y_{i+1} + Z_i Z_{i+1})``
        directly from a five-state finite-state automaton (ready, pending
        X/Y/Z, done), yielding minimal bond dimensions ``[4, 5, ..., 5, 4]``
        for n>=4 (``[4, 4]`` for n=3, ``[3]`` for n=2).  Using
        ``XX + YY = 2 (Sp (x) Sm + Sm (x) Sp)`` with ``Sp = |0><1|`` and
        ``Sm = |1><0|`` keeps every tensor real ``float64`` (8 bytes per
        parameter instead of 16 for ``complex128``).

        Parameters
        ----------
        n_qubits : int
            Number of qubits; must be >= 2.
        coupling : float, default 0.25
            Real coupling multiplying each bond term.
        """
        n = int(n_qubits)
        if n < 2:
            raise ValueError("MPO.heisenberg requires n_qubits >= 2")
        try:
            c = float(coupling)
        except (TypeError, ValueError):
            raise ValueError("coupling must be a real number") from None
        if not np.isfinite(c):
            raise ValueError("coupling must be finite")
        I2 = np.eye(2, dtype=np.float64)
        # Sp = |0><1|, Sm = |1><0|; tensor axes store operator^T as (in, out).
        Sp = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
        Sm = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
        T_bulk = np.zeros((5, 2, 2, 5), dtype=np.float64)
        T_bulk[0, :, :, 0] = I2.T
        T_bulk[0, :, :, 1] = Sp.T
        T_bulk[0, :, :, 2] = Sm.T
        T_bulk[0, :, :, 3] = Z.T
        T_bulk[1, :, :, 4] = (2.0 * c * Sm).T
        T_bulk[2, :, :, 4] = (2.0 * c * Sp).T
        T_bulk[3, :, :, 4] = (c * Z).T
        T_bulk[4, :, :, 4] = I2.T
        if n == 2:
            cuts = [[0], [1, 2, 3], [4]]
        elif n == 3:
            cuts = [[0], [0, 1, 2, 3], [1, 2, 3, 4], [4]]
        else:
            cuts = (
                [[0], [0, 1, 2, 3]]
                + [[0, 1, 2, 3, 4]] * (n - 3)
                + [[1, 2, 3, 4], [4]]
            )
        tensors = [
            T_bulk[cuts[q]][:, :, :, cuts[q + 1]].copy() for q in range(n)
        ]
        return cls(tensors)

    @classmethod
    def from_pauli_terms(
        cls,
        observable: Any,
        n_qubits: int,
        *,
        return_terms: bool = False,
        max_bond: int | None = None,
        cutoff: float = 0.0,
        prune_tol: float = _PRUNE_TOL,
    ) -> "MPO | Tuple[MPO, List[Tuple[Tuple[int, ...], complex]]]":
        """Minimal-bond MPO built directly from Pauli terms (no densification).

        The coefficient tensor over Pauli strings is decomposed sequentially
        (TT-SVD) with per-step SVDs of size ``(4 r) x (#distinct suffixes)``.
        This is exact for arbitrary ``n_qubits`` and produces minimal ranks
        instead of the non-minimal direct-sum construction of repeated ``add``.

        When ``return_terms=True`` the method returns ``(mpo, terms)`` where
        ``terms`` is the normalised parsed term list
        ``[(codes_tuple, complex_coeff), ...]`` from :func:`parse_observable`
        (before duplicate merging).  ``max_bond`` must be ``>= 1`` or ``None``
        and ``cutoff`` must be finite and ``>= 0``.
        """
        n = int(n_qubits)
        if n < 1:
            raise ValueError("n_qubits must be >= 1")
        cap, cut = validate_bond_cutoff(max_bond, cutoff)
        tol = validate_prune_tol(prune_tol)
        terms = parse_observable(observable, n)
        if not terms:
            raise ValueError("observable has no terms")

        def _pack(result: "MPO") -> Any:
            return (result, terms) if return_terms else result

        if n > 1 and cap is None and cut == 0.0:
            # Additive fast path for the untruncated case: dict suffix ids,
            # real float64 SVD when coefficients are real, inline singular-
            # value pruning and cached basis contraction.  Truncating or
            # degenerate cases keep using the reference TT-SVD code below.
            mpo = cls._from_pauli_terms_ttsvd_fast(terms, n, tol)
            mpo.max_bond = cap
            mpo.cutoff = cut
            return _pack(mpo)
        merged: Dict[Tuple[int, ...], complex] = {}
        for codes, coeff in terms:
            key = tuple(int(c) for c in codes)
            merged[key] = merged.get(key, 0.0j) + complex(coeff)
        items = [(codes, c) for codes, c in merged.items() if abs(c) > 0.0]

        basis = np.stack(
            [pauli_matrix(code).T.reshape(2, 2) for code in range(4)], axis=0
        )
        if not items:
            # Zero operator: bond-dimension-1 MPO with a zero first tensor.
            tensors = [
                np.zeros((1, 2, 2, 1), dtype=np.complex128) for _ in range(n)
            ]
            return _pack(cls(tensors, max_bond=cap, cutoff=cut))
        if n == 1:
            local = np.zeros((2, 2), dtype=np.complex128)
            for codes, coeff in items:
                local += coeff * basis[int(codes[0])]
            t = np.zeros((1, 2, 2, 1), dtype=np.complex128)
            t[0, :, :, 0] = local
            return _pack(cls([t], max_bond=cap, cutoff=cut))

        # Represent the term list as a dense integer Pauli-code array.  Suffix
        # states at each cut are indexed with compact integer ids (computed
        # right-to-left) instead of repeatedly slicing/hashing long tuples.
        codes_mat = np.array([list(codes) for codes, _ in items], dtype=np.int64)
        coeffs = np.array([coeff for _, coeff in items], dtype=np.complex128)
        sid: Dict[int, np.ndarray] = {}
        n_sid: Dict[int, int] = {}
        suf_code: Dict[int, np.ndarray] = {}
        suf_next: Dict[int, np.ndarray] = {}
        last_codes, sid_last = np.unique(codes_mat[:, n - 1], return_inverse=True)
        sid[n - 1] = sid_last.astype(np.int64)
        n_sid[n - 1] = int(last_codes.size)
        suf_code[n - 1] = last_codes.astype(np.int64)
        for q in range(n - 2, 0, -1):
            nxt_n = n_sid[q + 1]
            keys = codes_mat[:, q] * nxt_n + sid[q + 1]
            uniq, inv = np.unique(keys, return_inverse=True)
            sid[q] = inv.astype(np.int64)
            n_sid[q] = int(uniq.size)
            suf_code[q] = (uniq // nxt_n).astype(np.int64)
            suf_next[q] = (uniq % nxt_n).astype(np.int64)

        n_cols = n_sid[1]
        M = np.zeros((4, n_cols), dtype=np.complex128)
        np.add.at(M, (codes_mat[:, 0], sid[1]), coeffs)
        r_cur = 1
        tensors: List[np.ndarray] = []
        discarded = 0.0
        events = 0
        for q in range(n - 1):
            U, S, Vh, dropped = svd_truncate(
                M, max_bond=cap, cutoff=cut, prune_tol=tol
            )
            r_next = U.shape[1]
            dropped_val = float(dropped)
            if dropped_val > TRUNCATION_WEIGHT_TOL:
                discarded += dropped_val
                events += 1
            core = U.reshape(r_cur, 4, r_next)
            tensors.append(np.einsum("lsr,sio->lior", core, basis))
            entries = (S[:, None] * Vh).T  # rows indexed by suffix id at q+1
            if q == n - 2:
                final_core = np.zeros((r_next, 4, 1), dtype=np.complex128)
                final_core[:, suf_code[n - 1], 0] = entries.T
                tensors.append(np.einsum("lsr,sio->lior", final_core, basis))
                break
            nxt_cols = n_sid[q + 2]
            M3 = np.zeros((r_next, 4, nxt_cols), dtype=np.complex128)
            M3[:, suf_code[q + 1], suf_next[q + 1]] = entries.T
            M = M3.reshape(r_next * 4, nxt_cols)
            r_cur = r_next
        return _pack(
            cls(
                tensors,
                max_bond=cap,
                cutoff=cut,
                discarded_weight=discarded,
                truncation_events=events,
            )
        )

    @classmethod
    def _from_pauli_terms_ttsvd_fast(
        cls,
        terms: Sequence[Tuple[Tuple[int, ...], complex]],
        n: int,
        prune_tol: float,
    ) -> "MPO":
        """Fast path for ``from_pauli_terms`` without rank cap or cutoff.

        Produces the same minimal-bond MPO as the reference TT-SVD code via
        Python-dict suffix-state ids (right to left), a real ``float64`` SVD
        when all merged coefficients are real, inline ``prune_tol`` rank
        pruning (with the same discarded-weight accounting) and a cached
        Pauli basis contraction.
        """
        merged: Dict[Tuple[int, ...], complex] = {}
        for codes, coeff in terms:
            key = codes if isinstance(codes, tuple) else tuple(codes)
            merged[key] = merged.get(key, 0.0j) + complex(coeff)
        items = [(codes, c) for codes, c in merged.items() if abs(c) > 0.0]
        if not items:
            tensors = [
                np.zeros((1, 2, 2, 1), dtype=np.complex128) for _ in range(n)
            ]
            return cls(tensors)

        nt = len(items)
        cols = list(zip(*[codes for codes, _ in items]))
        cl = np.array([coeff for _, coeff in items], dtype=np.complex128)
        is_real = not bool(cl.imag.any())
        coeffs = cl.real.copy() if is_real else cl

        # Suffix-state ids at each cut q (covering qubits q..n-1), assigned
        # right-to-left with plain dict lookups.
        sid: Dict[int, List[int]] = {}
        n_sid: Dict[int, int] = {}
        suf_code: Dict[int, List[int]] = {}
        suf_next: Dict[int, List[int]] = {}
        last_col = cols[n - 1]
        mp: Dict[int, int] = {}
        ids = [0] * nt
        ucode: List[int] = []
        ucode_append = ucode.append
        get = mp.get
        for i in range(nt):
            c = last_col[i]
            j = get(c)
            if j is None:
                j = len(mp)
                mp[c] = j
                ucode_append(c)
            ids[i] = j
        sid[n - 1] = ids
        n_sid[n - 1] = len(mp)
        suf_code[n - 1] = ucode
        for q in range(n - 2, 0, -1):
            nxt_n = n_sid[q + 1]
            nxt_ids = sid[q + 1]
            colq = cols[q]
            mp = {}
            get = mp.get
            ids = [0] * nt
            ucode = []
            unext: List[int] = []
            ucode_append = ucode.append
            unext_append = unext.append
            for i in range(nt):
                c = colq[i]
                nxt = nxt_ids[i]
                key = c * nxt_n + nxt
                j = get(key)
                if j is None:
                    j = len(mp)
                    mp[key] = j
                    ucode_append(c)
                    unext_append(nxt)
                ids[i] = j
            sid[q] = ids
            n_sid[q] = len(mp)
            suf_code[q] = ucode
            suf_next[q] = unext
        sc_np = {q: np.asarray(v, dtype=np.int64) for q, v in suf_code.items()}
        sn_np = {q: np.asarray(v, dtype=np.int64) for q, v in suf_next.items()}

        n_cols = n_sid[1]
        M = np.zeros((4, n_cols), dtype=coeffs.dtype)
        col0 = cols[0]
        col1 = sid[1]
        for i in range(nt):
            ci = col0[i]
            cj = col1[i]
            M[ci, cj] += coeffs[i]

        basis_mat = _PAULI_BASIS_MAT
        r_cur = 1
        tensors: List[np.ndarray] = []
        discarded = 0.0
        events = 0
        for q in range(n - 1):
            u, s, vh = np.linalg.svd(M, full_matrices=False)
            keep = int(s.size)
            if prune_tol and prune_tol > 0.0 and keep and s[0] > 0.0:
                threshold = float(prune_tol) * s[0]
                if not (s[-1] > threshold):
                    k = keep
                    while k > 1 and s[k - 1] <= threshold:
                        k -= 1
                    keep = k
                    if keep < int(s.size):
                        dropped_val = float(np.sum(s[keep:] ** 2))
                        if dropped_val > TRUNCATION_WEIGHT_TOL:
                            discarded += dropped_val
                            events += 1
            if keep < int(s.size):
                u = u[:, :keep]
                s = s[:keep]
                vh = vh[:keep, :]
            r_next = keep
            core = u.reshape(r_cur, 4, r_next)
            t = core.transpose(0, 2, 1).reshape(-1, 4) @ basis_mat
            tensors.append(
                t.reshape(r_cur, r_next, 2, 2).transpose(0, 2, 3, 1)
            )
            entries = (s[:, None] * vh).T  # rows indexed by suffix id at q+1
            if q == n - 2:
                final_core = np.zeros((r_next, 4, 1), dtype=np.complex128)
                sc = sc_np[n - 1]
                final_core[:, sc, 0] = entries.T
                t = final_core.transpose(0, 2, 1).reshape(-1, 4) @ basis_mat
                tensors.append(
                    t.reshape(r_next, 1, 2, 2).transpose(0, 2, 3, 1)
                )
                break
            nxt_cols = n_sid[q + 2]
            sc = sc_np[q + 1]
            sn = sn_np[q + 1]
            M3 = np.zeros((r_next, 4, nxt_cols), dtype=coeffs.dtype)
            M3[:, sc, sn] = entries.T
            M = M3.reshape(r_next * 4, nxt_cols)
            r_cur = r_next
        return cls(
            tensors, discarded_weight=discarded, truncation_events=events
        )

    # ------------------------------------------------------------------
    def to_dense_matrix(self) -> np.ndarray:
        n = self.n_qubits
        cur = self.tensors[0][0]  # (in0, out0, Dr)
        for q in range(1, n):
            cur = np.tensordot(cur, self.tensors[q], axes=([-1], [0]))
        cur = cur[..., 0]  # axes in0,out0,in1,out1,...
        # permute to out_{n-1}..out_0, in_{n-1}..in_0
        perm = [2 * q + 1 for q in reversed(range(n))] + [
            2 * q for q in reversed(range(n))
        ]
        return cur.transpose(perm).reshape(2 ** n, 2 ** n)

    def trace(self) -> complex:
        vec = np.ones(1, dtype=np.complex128)
        for t in self.tensors:
            M = np.einsum("liir->lr", t)  # trace over physical in=out
            vec = vec @ M
        return complex(vec[0])

    def add(self, other: "MPO") -> "MPO":
        """Direct-sum MPO addition (bond dims add)."""
        if not isinstance(other, MPO):
            raise TypeError("MPO.add expects another MPO")
        if other.n_qubits != self.n_qubits:
            raise ValueError("MPO addition requires equal qubit counts")
        n = self.n_qubits
        dw = self.discarded_weight + other.discarded_weight
        te = self.truncation_events + other.truncation_events
        if n == 1:
            t = self.tensors[0] + other.tensors[0]
            return MPO([t], discarded_weight=dw, truncation_events=te)
        out: List[np.ndarray] = []
        A0, B0 = self.tensors[0], other.tensors[0]
        out.append(np.concatenate([A0, B0], axis=3))
        for q in range(1, n - 1):
            Aq, Bq = self.tensors[q], other.tensors[q]
            dlA, dlB = Aq.shape[0], Bq.shape[0]
            drA, drB = Aq.shape[3], Bq.shape[3]
            C = np.zeros((dlA + dlB, 2, 2, drA + drB), dtype=np.complex128)
            C[:dlA, :, :, :drA] = Aq
            C[dlA:, :, :, drA:] = Bq
            out.append(C)
        out.append(np.concatenate([self.tensors[-1], other.tensors[-1]], axis=0))
        return MPO(out, discarded_weight=dw, truncation_events=te)

    def scale(self, factor: complex) -> "MPO":
        out = [t.copy() for t in self.tensors]
        out[0] = out[0] * factor
        return MPO(
            out,
            max_bond=self.max_bond,
            cutoff=self.cutoff,
            discarded_weight=self.discarded_weight,
            truncation_events=self.truncation_events,
        )

    def multiply(self, other: "MPO") -> "MPO":
        """Composition of two MPOs (operator product ``self @ other``)."""
        if not isinstance(other, MPO):
            raise TypeError("MPO.multiply expects another MPO")
        if other.n_qubits != self.n_qubits:
            raise ValueError("MPO composition requires equal qubit counts")
        out = []
        for A, B in zip(self.tensors, other.tensors):
            # Stored axes are (left, in, out, right).  For self @ other we
            # contract A's input index (axis 1) with B's output index (axis 2):
            # C[out, in] = sum_mid A[out, mid] B[mid, in].
            tmp = np.einsum("amox,bjmy->abjoxy", A, B)
            out.append(
                tmp.reshape(
                    A.shape[0] * B.shape[0], 2, 2, A.shape[3] * B.shape[3]
                )
            )
        return MPO(
            out,
            discarded_weight=self.discarded_weight + other.discarded_weight,
            truncation_events=self.truncation_events + other.truncation_events,
        )

    def __matmul__(self, other: Any) -> "MPO":
        if isinstance(other, MPO):
            return self.multiply(other)
        return NotImplemented

    def apply(
        self,
        mps: MPS,
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
    ) -> MPS:
        """Apply this MPO to an MPS, returning a new (optionally compressed) MPS."""
        if not isinstance(mps, MPS):
            raise TypeError("MPO.apply expects an MPS")
        if mps.n_qubits != self.n_qubits:
            raise ValueError("MPO and MPS qubit counts differ")
        eff_max = mps.max_bond if max_bond is None else max_bond
        cap, cut = validate_bond_cutoff(eff_max, cutoff)
        out = []
        for A, W in zip(mps.tensors, self.tensors):
            # A: (dm_l, in, dm_r); W: (w_l, in, out, w_r)
            t = np.einsum("aib,liow->alobw", A, W)
            # axes (a, l, o, b, w) -> combine left (a,l) and right (b,w)
            t = t.reshape(A.shape[0] * W.shape[0], 2, A.shape[2] * W.shape[3])
            out.append(t)
        res = MPS(out).compress(max_bond=cap, cutoff=cut)
        res.discarded_weight = mps.discarded_weight + res.discarded_weight
        res.truncation_events = mps.truncation_events + res.truncation_events
        res.max_bond = cap
        res.cutoff = cut
        return res

    def expectation(self, mps: MPS) -> float | complex:
        return mps.expectation_mpo(self)

    def compress(
        self,
        max_bond: int | None = None,
        cutoff: float = 0.0,
        *,
        prune_tol: float = _PRUNE_TOL,
    ) -> "MPO":
        """Two-sweep MPO compression: right QR canonicalisation, then left SVD.

        The right-to-left QR sweep makes sites ``1..n-1`` right-canonical
        (optimally minimising exact ranks); the left-to-right SVD sweep then
        truncates with ``max_bond`` / ``cutoff`` while ``prune_tol`` removes
        numerical-zero singular values that would otherwise inflate bonds.
        """
        cap, cut = validate_bond_cutoff(max_bond, cutoff)
        validate_prune_tol(prune_tol)
        n = self.n_qubits
        if n == 1:
            self.max_bond = cap if cap is not None else self.max_bond
            return self
        # Right-to-left QR: sites 1..n-1 become right-canonical.
        for q in range(n - 1, 0, -1):
            A = self.tensors[q]
            Dl = A.shape[0]
            Dr = A.shape[3]
            M = A.reshape(Dl, 4 * Dr)
            Q, R = np.linalg.qr(M.T)
            r = Q.shape[1]
            self.tensors[q] = Q.T.reshape(r, 2, 2, Dr)
            prev = self.tensors[q - 1]
            self.tensors[q - 1] = np.einsum("liow,wx->liox", prev, R.T)
        # Left-to-right SVD sweep with truncation.
        for q in range(0, n - 1):
            A = self.tensors[q]
            Dl = A.shape[0]
            Dr = A.shape[3]
            M = A.reshape(Dl * 4, Dr)
            U, S, Vh, dropped = svd_truncate(
                M, max_bond=cap, cutoff=cut, prune_tol=prune_tol
            )
            r = U.shape[1]
            dropped_val = float(dropped)
            if dropped_val > TRUNCATION_WEIGHT_TOL:
                self.discarded_weight += dropped_val
                self.truncation_events += 1
            self.tensors[q] = U.reshape(Dl, 2, 2, r)
            carry = S[:, None] * Vh
            nxt = self.tensors[q + 1]
            self.tensors[q + 1] = np.einsum("rx,xiow->riow", carry, nxt)
        self.max_bond = cap if cap is not None else self.max_bond
        return self

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"MPO(n_qubits={self.n_qubits}, bonds={self.bond_dimensions}, "
            f"num_parameters={self.num_parameters})"
        )


__all__ = ["MPS", "MPO"]
