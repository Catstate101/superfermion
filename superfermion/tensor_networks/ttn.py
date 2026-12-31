"""Tree Tensor Network (TTN) with a balanced binary tree topology.

Conventions
-----------
* Leaves hold single-site tensors of shape ``(D_parent, 2)``.
* Internal nodes hold rank-3 tensors ``(D_parent, D_left, D_right)``.
* The root has parent bond dimension 1.
* Leaves are contiguous site ranges, so contracting the tree with the
  physical axes ordered by site produces a rank-n tensor whose axis ``q`` is
  qubit ``q``; :meth:`to_statevector` converts that to Superfermion's
  little-endian flat vector.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from ._common import (
    TRUNCATION_WEIGHT_TOL,
    apply_two_qubit_axes,
    counts_key_from_bits,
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
from .mps import _reorder_two_qubit_gate

_PRUNE_TOL = 1e-12


class TTN:
    """Balanced binary Tree Tensor Network over ``n_qubits`` sites."""

    def __init__(
        self,
        tensors: Sequence[np.ndarray],
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
        discarded_weight: float = 0.0,
        truncation_events: int = 0,
    ) -> None:
        # ``tensors`` is expected in the layout produced by ``_init_topology``:
        # pre-order node ids from a fresh topology builder.  Prefer the
        # ``from_statevector`` / ``random_tree`` / ``product_state`` constructors.
        cap, cut = validate_bond_cutoff(max_bond, cutoff)
        if not tensors:
            raise ValueError("TTN needs at least one tensor")
        # Infer a complete balanced tree topology from the supplied tensors if
        # they were built externally: use a single site per leaf and match the
        # number of tensors to a balanced tree with n leaves.
        n_leaves = (len(tensors) + 1) // 2
        self._init_topology(int(n_leaves))
        if len(tensors) != len(self.tensors):
            raise ValueError(
                f"a balanced binary TTN with {n_leaves} leaves needs "
                f"{2 * n_leaves - 1} tensors, got {len(tensors)}"
            )
        for idx, t in enumerate(tensors):
            t = np.asarray(t, dtype=np.complex128)
            expected_ndim = 2 if self.is_leaf[idx] else 3
            if t.ndim != expected_ndim:
                raise ValueError(
                    f"node {idx} expects {expected_ndim} axes, got shape {t.shape}"
                )
            self.tensors[idx] = t
        self.max_bond = cap
        self.cutoff = cut
        self.discarded_weight = float(discarded_weight)
        self.truncation_events = int(truncation_events)
        self._validate_edges()

    # ------------------------------------------------------------------
    def _init_topology(self, n_qubits: int) -> None:
        n = int(n_qubits)
        if n < 1:
            raise ValueError("n_qubits must be >= 1")
        self.n_qubits = n
        self.tensors: List[np.ndarray | None] = []
        self.parent: List[int] = []
        self.left: List[int] = []
        self.right: List[int] = []
        self.ranges: List[Tuple[int, int]] = []
        self.leaf_site: List[int] = []
        self.site_to_node: Dict[int, int] = {}
        self.is_leaf: List[bool] = []

        def build(start: int, end: int, parent_id: int) -> int:
            node_id = len(self.tensors)
            self.tensors.append(None)
            self.parent.append(parent_id)
            self.left.append(-1)
            self.right.append(-1)
            self.ranges.append((start, end))
            if end - start == 1:
                self.leaf_site.append(start)
                self.is_leaf.append(True)
                self.site_to_node[start] = node_id
                return node_id
            self.leaf_site.append(-1)
            self.is_leaf.append(False)
            mid = (start + end) // 2
            # reserve node_id first, then recursively append children
            l_id = build(start, mid, node_id)
            r_id = build(mid, end, node_id)
            self.left[node_id] = l_id
            self.right[node_id] = r_id
            return node_id

        self.root = build(0, n, -1)

    def _validate_edges(self) -> None:
        for idx, t in enumerate(self.tensors):
            assert t is not None
            if self.is_leaf[idx]:
                if t.shape[1] != 2:
                    raise ValueError(f"leaf {idx} physical dimension must be 2")
            # check child bond compatibility
            if not self.is_leaf[idx]:
                l_id, r_id = self.left[idx], self.right[idx]
                if t.shape[1] != self.tensors[l_id].shape[0]:
                    raise ValueError(f"left bond mismatch at node {idx}")
                if t.shape[2] != self.tensors[r_id].shape[0]:
                    raise ValueError(f"right bond mismatch at node {idx}")
        if self.tensors[self.root].shape[0] != 1:
            raise ValueError("root parent bond dimension must be 1")

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @classmethod
    def _empty(cls, n_qubits: int, max_bond: int | None, cutoff: float) -> "TTN":
        cap, cut = validate_bond_cutoff(max_bond, cutoff)
        obj = cls.__new__(cls)
        obj._init_topology(n_qubits)
        obj.max_bond = cap
        obj.cutoff = cut
        obj.discarded_weight = 0.0
        obj.truncation_events = 0
        return obj

    @classmethod
    def _product_state_via_dense(cls, vecs: Sequence[np.ndarray], n: int) -> "TTN":
        """Retained dense-Kronecker + SVD decomposition (reference path)."""
        psi = np.array([1.0 + 0.0j])
        # little-endian Kronecker product: qubit 0 is least significant
        for q, v in enumerate(vecs):
            # new amplitude index = old + s_q * 2**q
            psi = np.concatenate([psi * v[0], psi * v[1]])
        return cls.from_statevector(psi, n)

    @classmethod
    def product_state(cls, states: Sequence[Any]) -> "TTN":
        """Product state on a balanced tree."""
        n = len(states)
        vecs = []
        for item in states:
            if isinstance(item, str) and item in ("0", "1"):
                v = np.array([1.0, 0.0]) if item == "0" else np.array([0.0, 1.0])
            elif isinstance(item, (int, np.integer)) and int(item) in (0, 1):
                v = np.array([1.0, 0.0]) if int(item) == 0 else np.array([0.0, 1.0])
            else:
                v = np.asarray(item, dtype=np.complex128).reshape(-1)
                if v.size != 2:
                    raise ValueError("product states must be length-2 vectors or bits")
            vecs.append(v)
        # Direct tree assembly: a product state has unit Schmidt rank across
        # every tree cut, so no dense statevector or SVD is needed.
        obj = cls._empty(n, None, 0.0)
        for q, v in enumerate(vecs):
            leaf = obj.site_to_node[q]
            obj.tensors[leaf] = np.asarray(v, dtype=np.complex128).reshape(1, 2).copy()
        for idx in range(len(obj.tensors)):
            if not obj.is_leaf[idx]:
                obj.tensors[idx] = np.ones((1, 1, 1), dtype=np.complex128)
        return obj

    @classmethod
    def zero_state(cls, n_qubits: int) -> "TTN":
        return cls.product_state(["0"] * int(n_qubits))

    @classmethod
    def from_statevector(
        cls,
        psi: Any,
        n_qubits: int | None = None,
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
        prune_tol: float = _PRUNE_TOL,
    ) -> "TTN":
        """Exact (or truncation-capped) balanced-tree decomposition via SVDs.

        Numerical-zero Schmidt slots are pruned by default (``prune_tol``
        relative to the leading singular value); pass ``prune_tol=0.0`` to keep
        raw cap-sized bonds. Zero-weight pruning is exact and does not count as
        a truncation event.
        """
        cap, cut = validate_bond_cutoff(max_bond, cutoff)
        tol = validate_prune_tol(prune_tol)
        vec = np.asarray(psi, dtype=np.complex128).reshape(-1)
        if vec.size < 1:
            raise ValueError("statevector must be non-empty")
        if n_qubits is None:
            n_qubits = int(round(np.log2(vec.size)))
            if 2 ** n_qubits != vec.size:
                raise ValueError(f"vector length {vec.size} is not a power of 2")
        n = int(n_qubits)
        if n < 1:
            raise ValueError("n_qubits must be >= 1")
        if vec.size != 2 ** n:
            raise ValueError(f"vector length {vec.size} != 2**{n}")
        obj = cls._empty(n, cap, cut)
        T = vec_to_tensor(vec, n).reshape((1,) + (2,) * n)
        obj._decompose_into(T, obj.root, cap, cut, tol)
        return obj

    @classmethod
    def random_tree(
        cls, n_qubits: int, bond_dim: int = 2, seed: int | None = None
    ) -> "TTN":
        """Random (isometry-canonical, normalised) TTN for tests/benchmarks."""
        n = int(n_qubits)
        if n < 1:
            raise ValueError("n_qubits must be >= 1")
        D = int(bond_dim)
        if D < 1:
            raise ValueError("bond_dim must be >= 1")
        obj = cls._empty(n, D, 0.0)
        rng = np.random.default_rng(seed)
        # Build bottom-up.  Each non-root node is a random isometry from its
        # (l, r) child bonds to its parent bond; leaves map their parent bond
        # to the 2-dimensional physical space.  The root is a normalised
        # rank-3 tensor with parent bond dimension 1 (or a normalised shape
        # (1, 2) leaf when n == 1).
        for idx in range(len(obj.tensors) - 1, -1, -1):
            if idx == obj.root and obj.is_leaf[idx]:
                vec = rng.normal(size=2) + 1j * rng.normal(size=2)
                nrm = float(np.linalg.norm(vec))
                if nrm > 0.0:
                    vec = vec / nrm
                else:
                    vec = np.array([1.0, 0.0], dtype=np.complex128)
                obj.tensors[idx] = vec.reshape(1, 2).astype(np.complex128)
            elif obj.is_leaf[idx]:
                dp = min(D, 2)
                z = rng.normal(size=(2, dp)) + 1j * rng.normal(size=(2, dp))
                q, _ = np.linalg.qr(z)  # columns orthonormal
                obj.tensors[idx] = q.T.astype(np.complex128)  # (dp, 2)
            else:
                l_id, r_id = obj.left[idx], obj.right[idx]
                Dl = obj.tensors[l_id].shape[0]
                Dr = obj.tensors[r_id].shape[0]
                if idx == obj.root:
                    N = rng.normal(size=(1, Dl, Dr)) + 1j * rng.normal(
                        size=(1, Dl, Dr)
                    )
                    N = N / np.linalg.norm(N)
                    obj.tensors[idx] = N.astype(np.complex128)
                else:
                    dp = min(D, Dl * Dr)
                    z = rng.normal(size=(Dl * Dr, dp)) + 1j * rng.normal(
                        size=(Dl * Dr, dp)
                    )
                    q, _ = np.linalg.qr(z)
                    # N[p, l, r] = Q[l*Dr + r, p] is an isometry parent -> (l,r)
                    N = q.T.reshape(dp, Dl, Dr)
                    obj.tensors[idx] = N.astype(np.complex128)
        obj._validate_edges()
        return obj

    # ------------------------------------------------------------------
    def _decompose_into(
        self,
        T: np.ndarray,
        node_id: int,
        max_bond: int | None,
        cutoff: float,
        prune_tol: float = _PRUNE_TOL,
    ) -> None:
        start, end = self.ranges[node_id]
        m = end - start
        T = np.asarray(T, dtype=np.complex128)
        D_in = T.shape[0]
        if m == 1:
            self.tensors[node_id] = T.reshape(D_in, 2).copy()
            return
        mid = (start + end) // 2
        m_left = mid - start
        m_right = end - mid
        T3 = T.reshape(D_in, 2 ** m_left, 2 ** m_right)
        rows = D_in * (2 ** m_left)
        cols = 2 ** m_right
        U, S, Vh, dropped1 = svd_truncate(
            T3.reshape(rows, cols),
            max_bond=max_bond,
            cutoff=cutoff,
            prune_tol=prune_tol,
        )
        r = U.shape[1]
        if dropped1 > TRUNCATION_WEIGHT_TOL:
            self.discarded_weight += float(dropped1)
            self.truncation_events += 1
        R_tensor = Vh.reshape((r,) + (2,) * m_right)
        A = (U * S[None, :]).reshape(D_in, 2 ** m_left, r)
        M2 = A.transpose(0, 2, 1).reshape(D_in * r, 2 ** m_left)
        U2, S2, Vh2, dropped2 = svd_truncate(
            M2, max_bond=max_bond, cutoff=cutoff, prune_tol=prune_tol
        )
        l = U2.shape[1]
        if dropped2 > TRUNCATION_WEIGHT_TOL:
            self.discarded_weight += float(dropped2)
            self.truncation_events += 1
        L_tensor = Vh2.reshape((l,) + (2,) * m_left)
        N = (U2 * S2[None, :]).reshape(D_in, r, l).transpose(0, 2, 1)
        self.tensors[node_id] = N.copy()
        self._decompose_into(
            L_tensor, self.left[node_id], max_bond, cutoff, prune_tol
        )
        self._decompose_into(
            R_tensor, self.right[node_id], max_bond, cutoff, prune_tol
        )

    # ------------------------------------------------------------------
    # Structure properties
    # ------------------------------------------------------------------
    @property
    def num_nodes(self) -> int:
        return len(self.tensors)

    @property
    def bond_dimensions(self) -> List[int]:
        dims = []
        for idx, t in enumerate(self.tensors):
            if idx == self.root:
                continue
            dims.append(int(t.shape[0]))
        return dims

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

    def copy(self) -> "TTN":
        obj = TTN.__new__(TTN)
        obj._init_topology(self.n_qubits)
        obj.tensors = [t.copy() for t in self.tensors]
        obj.max_bond = self.max_bond
        obj.cutoff = self.cutoff
        obj.discarded_weight = self.discarded_weight
        obj.truncation_events = self.truncation_events
        return obj

    # ------------------------------------------------------------------
    # Contraction
    # ------------------------------------------------------------------
    def _contract_node(self, node_id: int) -> np.ndarray:
        t = self.tensors[node_id]
        assert t is not None
        if self.is_leaf[node_id]:
            return t  # (Dp, 2)
        left = self._contract_node(self.left[node_id])
        right = self._contract_node(self.right[node_id])
        tmp = np.tensordot(t, left, axes=([1], [0]))  # (Dp, Dr, left_sites...)
        return np.tensordot(tmp, right, axes=([1], [0]))  # (Dp, left..., right...)

    def to_dense(self) -> np.ndarray:
        res = self._contract_node(self.root)
        return res[0]

    def to_statevector(self) -> np.ndarray:
        T = self.to_dense()
        return tensor_to_vec(T, self.n_qubits)

    # ------------------------------------------------------------------
    # Environments / expectations
    # ------------------------------------------------------------------
    def _environment(
        self,
        node_id: int,
        local_ops: Mapping[int, np.ndarray] | None = None,
    ) -> np.ndarray:
        t = self.tensors[node_id]
        assert t is not None
        if self.is_leaf[node_id]:
            q = self.leaf_site[node_id]
            O = None if local_ops is None else local_ops.get(q)
            if O is None:
                return np.einsum("ps,qs->pq", t.conj(), t)
            return np.einsum("ps,st,qt->pq", t.conj(), O, t)
        ML = self._environment(self.left[node_id], local_ops)
        MR = self._environment(self.right[node_id], local_ops)
        return np.einsum("pij,qab,ia,jb->pq", t.conj(), t, ML, MR)

    def norm_squared(self) -> float:
        val = self._environment(self.root)
        return max(float(np.real(val[0, 0])), 0.0)

    def norm(self) -> float:
        return float(np.sqrt(self.norm_squared()))

    def expectation(self, observable: Any, *, normalize: bool = True) -> float | complex:
        terms = parse_observable(observable, self.n_qubits)
        total = 0.0 + 0.0j
        for codes, coeff in terms:
            ops: Dict[int, np.ndarray] = {}
            for q, code in enumerate(codes):
                if int(code) != 0:
                    ops[q] = pauli_matrix(int(code))
            env = self._environment(self.root, ops)
            total += coeff * env[0, 0]
        if normalize:
            ns = self.norm_squared()
            if ns > 0:
                total = total / ns
        return real_if_close(total)

    # ------------------------------------------------------------------
    # Gates
    # ------------------------------------------------------------------
    def apply_one_site_gate(self, U: np.ndarray, q: int) -> "TTN":
        U = np.asarray(U, dtype=np.complex128)
        if U.shape != (2, 2):
            raise ValueError("one-site gate must be a 2x2 matrix")
        q = validate_qubit_indices([q], self.n_qubits)[0]
        node = self.site_to_node[q]
        t = self.tensors[node]
        assert t is not None
        # new[p, o] = sum_s t[p, s] U[o, s] = (t @ U.T)[p, o]
        self.tensors[node] = t @ U.T
        return self

    def _lca(self, a: int, b: int) -> int:
        node = self.root
        while not self.is_leaf[node]:
            start, end = self.ranges[node]
            mid = (start + end) // 2
            if b < mid:
                node = self.left[node]
            elif a >= mid:
                node = self.right[node]
            else:
                return node
        return node

    def _apply_two_site_gate_subtree(
        self,
        U: np.ndarray,
        a: int,
        b: int,
        lca: int,
        cap: int | None,
        cutoff: float,
    ) -> "TTN":
        """Retained whole-subtree contraction + re-decomposition (reference path)."""
        start, end = self.ranges[lca]
        T = self._contract_node(lca)  # (D_parent, s_start, ..., s_end-1)
        off_a = 1 + (a - start)
        off_b = 1 + (b - start)
        T_new = apply_two_qubit_axes(T, U, off_a, off_b)
        self._decompose_into(T_new, lca, cap, cutoff)
        return self

    def _upward_branch(
        self, q: int, lca: int
    ) -> Tuple[np.ndarray, List[Tuple[str, int]], int]:
        """Contract the path from leaf ``q`` up to the child of ``lca``.

        Returns ``(tensor, legs, child)`` where ``legs`` starts with
        ``('bond', child)``, then ``('phys', q)``, then the sibling bonds
        hanging off the path.
        """
        node = self.site_to_node[int(q)]
        S = self.tensors[node]
        assert S is not None
        legs: List[Tuple[str, int]] = [("bond", node), ("phys", int(q))]
        cur = node
        while self.parent[cur] != lca:
            p = self.parent[cur]
            t_p = self.tensors[p]
            assert t_p is not None
            p_legs = [("bond", p), ("bond", self.left[p]), ("bond", self.right[p])]
            shared = ("bond", cur)
            ax_s = legs.index(shared)
            ax_p = p_legs.index(shared)
            raw = np.tensordot(S, t_p, axes=([ax_s], [ax_p]))
            raw_legs = [l for i, l in enumerate(legs) if i != ax_s] + [
                l for i, l in enumerate(p_legs) if i != ax_p
            ]
            # raw order: [phys, sibs..., bond(p), bond(sibling)]
            n_sib = len(legs) - 2
            perm = (n_sib + 1, 0) + tuple(range(1, n_sib + 1)) + (n_sib + 2,)
            S = np.transpose(raw, perm)
            legs = (
                [raw_legs[n_sib + 1], raw_legs[0]]
                + raw_legs[1 : n_sib + 1]
                + [raw_legs[n_sib + 2]]
            )
            cur = p
        return S, legs, cur

    def _split_path_branch(
        self,
        rem: np.ndarray,
        legs_rem: List[Tuple[str, int]],
        q: int,
        cap: int | None,
        cutoff: float,
    ) -> None:
        """Re-decompose a gate-updated branch tensor down to its leaf."""
        u = legs_rem[0][1]
        rem = np.asarray(rem, dtype=np.complex128)
        while True:
            if self.is_leaf[u]:
                self.tensors[u] = rem.reshape(rem.shape[0], 2).copy()
                return
            l_id, r_id = self.left[u], self.right[u]
            if self.ranges[l_id][0] <= q < self.ranges[l_id][1]:
                pc, e = l_id, r_id
            else:
                pc, e = r_id, l_id
            bond_u = ("bond", u)
            bond_e = ("bond", e)
            ax_e = legs_rem.index(bond_e)
            rest_legs = [l for l in legs_rem if l != bond_u and l != bond_e]
            rest_axes = [
                i for i, l in enumerate(legs_rem) if i > 0 and i != ax_e
            ]
            P = rem.shape[0]
            de = rem.shape[ax_e]
            rest_shape = tuple(rem.shape[i] for i in rest_axes)
            D_rest = int(np.prod(rest_shape)) if rest_shape else 1
            M = np.transpose(rem, (0, ax_e) + tuple(rest_axes)).reshape(
                P * de, D_rest
            )
            U, S, Vh, dropped = svd_truncate(
                M, max_bond=cap, cutoff=cutoff, prune_tol=_PRUNE_TOL
            )
            if dropped > TRUNCATION_WEIGHT_TOL:
                self.discarded_weight += float(dropped)
                self.truncation_events += 1
            r_pc = U.shape[1]
            R_pc = Vh.reshape((r_pc,) + rest_shape)
            N = (U * S[None, :]).reshape(P, de, r_pc)
            if pc == l_id:
                N = N.transpose(0, 2, 1)
            self.tensors[u] = np.asarray(N, dtype=np.complex128).copy()
            rem = np.asarray(R_pc, dtype=np.complex128)
            legs_rem = [("bond", pc)] + rest_legs
            u = pc

    def _apply_two_site_gate_path(
        self,
        U: np.ndarray,
        a: int,
        b: int,
        lca: int,
        cap: int | None,
        cutoff: float,
    ) -> "TTN":
        """Apply a two-site gate by contracting only the path through ``lca``."""
        left_child = self.left[lca]
        right_child = self.right[lca]
        S_a, legs_a, child_a = self._upward_branch(a, lca)
        S_b, legs_b, child_b = self._upward_branch(b, lca)
        if child_a != left_child or child_b != right_child:
            raise ValueError("two-site gate path did not align with the tree branches")
        t_lca = self.tensors[lca]
        assert t_lca is not None
        lca_legs = [("bond", lca), ("bond", left_child), ("bond", right_child)]
        ax1 = lca_legs.index(("bond", child_a))
        ax2 = legs_a.index(("bond", child_a))
        raw = np.tensordot(t_lca, S_a, axes=([ax1], [ax2]))
        raw_legs = [l for i, l in enumerate(lca_legs) if i != ax1] + [
            l for i, l in enumerate(legs_a) if i != ax2
        ]
        ax3 = raw_legs.index(("bond", child_b))
        ax4 = legs_b.index(("bond", child_b))
        T = np.tensordot(raw, S_b, axes=([ax3], [ax4]))
        legs = [l for i, l in enumerate(raw_legs) if i != ax3] + [
            l for i, l in enumerate(legs_b) if i != ax4
        ]
        n_a = len(legs_a) - 1
        branch_a_legs = legs[1 : 1 + n_a]
        branch_b_legs = legs[1 + n_a :]
        ax_a = 1
        ax_b = 1 + n_a
        # Apply the gate on the two physical axes (move to the tail, matmul, move back)
        T = np.asarray(T, dtype=np.complex128)
        T_moved = np.moveaxis(T, [ax_a, ax_b], [-2, -1])
        U_c = (
            np.asarray(U, dtype=np.complex128)
            .reshape(2, 2, 2, 2)
            .transpose(1, 0, 3, 2)
            .reshape(4, 4)
        )
        kept_shape = T_moved.shape[:-2]
        flat = T_moved.reshape(-1, 4) @ U_c.T
        T = np.moveaxis(flat.reshape(kept_shape + (2, 2)), [-2, -1], [ax_a, ax_b])
        dims = T.shape
        D_top = dims[0]
        dims_a = dims[1 : 1 + n_a]
        dims_b = dims[1 + n_a :]
        D_A = int(np.prod(dims_a)) if dims_a else 1
        D_B = int(np.prod(dims_b)) if dims_b else 1
        T3 = T.reshape(D_top, D_A, D_B)
        U1, S1, Vh1, dropped1 = svd_truncate(
            T3.reshape(D_top * D_A, D_B),
            max_bond=cap,
            cutoff=cutoff,
            prune_tol=_PRUNE_TOL,
        )
        if dropped1 > TRUNCATION_WEIGHT_TOL:
            self.discarded_weight += float(dropped1)
            self.truncation_events += 1
        r_b = U1.shape[1]
        R_rem = Vh1.reshape((r_b,) + tuple(dims_b))
        A_mat = (U1 * S1[None, :]).reshape(D_top, D_A, r_b)
        M2 = A_mat.transpose(0, 2, 1).reshape(D_top * r_b, D_A)
        U2, S2, Vh2, dropped2 = svd_truncate(
            M2, max_bond=cap, cutoff=cutoff, prune_tol=_PRUNE_TOL
        )
        if dropped2 > TRUNCATION_WEIGHT_TOL:
            self.discarded_weight += float(dropped2)
            self.truncation_events += 1
        r_a = U2.shape[1]
        L_rem = Vh2.reshape((r_a,) + tuple(dims_a))
        N_lca = (U2 * S2[None, :]).reshape(D_top, r_b, r_a).transpose(0, 2, 1)
        self.tensors[lca] = N_lca.copy()
        self._split_path_branch(
            L_rem, [("bond", child_a)] + branch_a_legs, a, cap, cutoff
        )
        self._split_path_branch(
            R_rem, [("bond", child_b)] + branch_b_legs, b, cap, cutoff
        )
        return self

    def apply_two_site_gate(
        self,
        U: np.ndarray,
        qubits: Sequence[int],
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
    ) -> "TTN":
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
        lca = self._lca(a, b)
        eff_max = self.max_bond if max_bond is None else max_bond
        cap, cut = validate_bond_cutoff(eff_max, cutoff)
        return self._apply_two_site_gate_path(U, a, b, lca, cap, cut)

    def apply_gate(
        self,
        U: np.ndarray,
        qubits: int | Sequence[int],
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
    ) -> "TTN":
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
        raise NotImplementedError("TTN.apply_gate supports 1- and 2-qubit gates")

    def apply_circuit(
        self,
        circuit: Any,
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
        params: Mapping[str, Any] | None = None,
    ) -> "TTN":
        eff_max = self.max_bond if max_bond is None else max_bond
        cap, cut = validate_bond_cutoff(eff_max, cutoff)
        for name, qubits, U in iter_circuit_gates(circuit, params):
            if len(qubits) not in (1, 2):
                raise NotImplementedError(
                    f"TTN gate application does not support {len(qubits)}-qubit gate {name!r}"
                )
            self.apply_gate(U, qubits, max_bond=cap, cutoff=cut)
        return self

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------
    def compress(
        self,
        max_bond: int | None = None,
        cutoff: float = 0.0,
        *,
        prune_tol: float = _PRUNE_TOL,
    ) -> "TTN":
        """Compress by re-decomposing the dense state (small/medium n)."""
        cap, cut = validate_bond_cutoff(max_bond, cutoff)
        tol = validate_prune_tol(prune_tol)
        if self.n_qubits > 20:
            raise ValueError(
                "TTN.compress uses a dense re-decomposition and is limited to "
                "n_qubits <= 20; use gate application with max_bond for larger trees"
            )
        old_discarded = self.discarded_weight
        old_events = self.truncation_events
        psi = self.to_statevector()
        new = TTN.from_statevector(
            psi,
            self.n_qubits,
            max_bond=cap,
            cutoff=cut,
            prune_tol=tol,
        )
        self.tensors = new.tensors
        self.discarded_weight = old_discarded + new.discarded_weight
        self.truncation_events = old_events + new.truncation_events
        self.max_bond = cap if cap is not None else self.max_bond
        if cut > 0.0:
            self.cutoff = cut
        return self

    def probabilities(self) -> np.ndarray:
        v = self.to_statevector()
        p = np.abs(v) ** 2
        s = p.sum()
        return p / s if s > 0 else p

    def sample(self, shots: int = 1000, seed: int | None = None) -> Dict[str, int]:
        if self.n_qubits > 22:
            raise ValueError(
                "TTN.sample currently samples the dense distribution and is "
                "limited to n_qubits <= 22"
            )
        return sample_counts_from_probabilities(
            self.probabilities(), shots, self.n_qubits, seed=seed
        )

    def fidelity(self, other: Any) -> float:
        """Pure-state fidelity against a dense vector or another TTN."""
        if isinstance(other, TTN):
            other_vec = other.to_statevector()
            denom2 = other.norm_squared()
        else:
            other_vec = np.asarray(other, dtype=np.complex128).reshape(-1)
            denom2 = float(np.vdot(other_vec, other_vec).real)
        v = self.to_statevector()
        ov = abs(np.vdot(other_vec, v)) ** 2
        denom = self.norm_squared() * denom2
        return float(ov / denom) if denom > 0 else 0.0

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"TTN(n_qubits={self.n_qubits}, max_bond={self.max_bond_dimension}, "
            f"num_parameters={self.num_parameters})"
        )


def _subtree_side_dim(start: int, end: int) -> int:
    return int(2 ** max(1, (end - start)))


__all__ = ["TTN"]
