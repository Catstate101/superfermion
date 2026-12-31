"""Binary Multi-scale Entanglement Renormalization Ansatz (MERA).

Topology
--------
Matches the standard binary MERA layout used by ``quimb.MERA`` for powers of
two ``n = 2**L``:

* At each level ``l`` there are ``m = n >> l`` wires (physical dim 2 on level
  0, bond dimension ``D`` on higher levels).
* Two-site unitaries act on pairs ``(2k, 2k+1)`` of wires (rank-4 tensors).
* For every non-final level, isometries combine the second output leg of
  unitary ``k`` with the first output leg of unitary ``(k+1) mod (m/2)`` into
  a coarse wire of dimension ``D`` (rank-3 tensors, isometric columns).
* The final level has one unitary and a rank-2 top tensor (a normalised
  ``D x D`` coefficient matrix, i.e. a vector in the pair basis).

The physical open indices are ``('phys', q)`` for ``q = 0..n-1``; contracting
the network yields a rank-n tensor with axis ``q`` = qubit ``q``, and
``to_statevector`` flattens it little-endian.
"""

from __future__ import annotations

import functools
import itertools
import threading
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from ._common import (
    _opt_einsum as _opt_einsum_mod,
    expectation_dense_terms,
    isometry_residual,
    parse_observable,
    pauli_matrix,
    real_if_close,
    sample_counts_from_probabilities,
    tensor_to_vec,
    vec_to_tensor,
)
from .core import TensorNetwork, _ShapeProxy


def _random_unitary(d: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    # fix phases so q is Haar-ish (deterministic phase of diag(R))
    diag = np.diagonal(r)
    ph = np.where(np.abs(diag) > 0, diag / np.abs(diag), 1.0)
    return (q * ph[None, :]).astype(np.complex128)


def _random_isometry(d_in: int, d_out: int, rng: np.random.Generator) -> np.ndarray:
    if d_out > d_in:
        raise ValueError(f"isometry requires output dim {d_out} <= input dim {d_in}")
    z = rng.normal(size=(d_in, d_out)) + 1j * rng.normal(size=(d_in, d_out))
    q, _ = np.linalg.qr(z)
    return q[:, :d_out].astype(np.complex128)


# ---------------------------------------------------------------------------
# Dense-contraction planner / executor (cached per (n_qubits, bond_dim))
# ---------------------------------------------------------------------------

def _prod_dims(order: Sequence[int], dims: Sequence[int]) -> int:
    out = 1
    for ix in order:
        out *= int(dims[ix])
    return out


def _order_cost(src: Sequence[int], dst: Sequence[int], dims: Sequence[int]) -> float:
    """Proxy cost of transposing an operand from ``src`` to ``dst`` axis order.

    Zero for an identity layout; otherwise proportional to the elements that
    cannot be reused as a contiguous innermost block.
    """
    n = len(src)
    k = 0
    while k < n and src[n - 1 - k] == dst[n - 1 - k]:
        k += 1
    total = _prod_dims(src, dims)
    if k == 0:
        return float(total - 1)
    matched = _prod_dims(src[n - k:], dims)
    return float(total - matched)


def _transpose_perm(
    src: Sequence[int], dst: Sequence[int]
) -> Tuple[int, ...] | None:
    if tuple(src) == tuple(dst):
        return None
    return tuple(src.index(ix) for ix in dst)


def _index_perms(
    rm: Sequence[int], dims: Sequence[int]
) -> List[Tuple[int, ...]]:
    rm = tuple(rm)
    if len(rm) <= 4:
        return list(itertools.permutations(rm))
    cands = [
        rm,
        tuple(reversed(rm)),
        tuple(sorted(rm, key=lambda ix: dims[ix])),
        tuple(sorted(rm, key=lambda ix: -dims[ix])),
    ]
    out: List[Tuple[int, ...]] = []
    for cand in cands:
        if cand not in out:
            out.append(cand)
    return out


def _block_bounds(
    target: Sequence[int], keep_ids: Sequence[int]
) -> Tuple[int, int] | None:
    if not keep_ids:
        return (0, 0)
    keep_set = set(keep_ids)
    positions = [k for k, ix in enumerate(target) if ix in keep_set]
    if len(positions) != len(keep_ids):
        return None
    start = positions[0]
    if positions != list(range(start, start + len(positions))):
        return None
    return (start, start + len(positions))


@functools.lru_cache(maxsize=32)
def _mera_dense_topology(n_qubits: int, bond_dim: int):
    """Integer-labeled topology matching ``_build_network`` leaf order."""
    n = int(n_qubits)
    D = int(bond_dim)
    L = n.bit_length() - 1
    next_id = [n]
    dims_list = [2] * n

    def new_id(dim: int) -> int:
        k = next_id[0]
        next_id[0] = k + 1
        dims_list.append(int(dim))
        return k

    wires = list(range(n))
    subscripts: List[Tuple[int, ...]] = []
    shapes: List[Tuple[int, ...]] = []
    for l in range(L):
        m = n >> l
        d_l = 2 if l == 0 else D
        a = [new_id(d_l) for _ in range(m)]
        for k in range(m // 2):
            subscripts.append(
                (wires[2 * k], wires[2 * k + 1], a[2 * k], a[2 * k + 1])
            )
            shapes.append((d_l, d_l, d_l, d_l))
        if l < L - 1:
            w = [new_id(D) for _ in range(m // 2)]
            for k in range(m // 2):
                subscripts.append(
                    (a[(2 * k + 1) % m], a[(2 * k + 2) % m], w[k])
                )
                shapes.append((d_l, d_l, D))
            wires = w
        else:
            subscripts.append((a[1], a[0]))
            shapes.append((d_l, d_l))
    return tuple(subscripts), tuple(shapes), tuple(dims_list)


def _mera_dense_raw_steps(
    subscripts: Tuple[Tuple[int, ...], ...],
    out_sub: Tuple[int, ...],
    path: Sequence[Sequence[int]],
):
    """Decode an opt_einsum path into pairwise contraction steps."""
    pool_inds = [tuple(s) for s in subscripts]
    pool_nodes = list(range(len(subscripts)))
    out_set = set(out_sub)
    raw_steps = []
    for step in path:
        if len(step) != 2:
            return None
        i, j = int(step[0]), int(step[1])
        if i == j or not (0 <= i < len(pool_inds)) or not (0 <= j < len(pool_inds)):
            return None
        a_inds = pool_inds[i]
        b_inds = pool_inds[j]
        if len(set(a_inds)) != len(a_inds) or len(set(b_inds)) != len(b_inds):
            return None
        set_b = set(b_inds)
        shared = [ix for ix in a_inds if ix in set_b]
        shared_set = set(shared)
        remaining = set(out_set)
        for k, inds in enumerate(pool_inds):
            if k != i and k != j:
                remaining.update(inds)
        if any(ix in remaining for ix in shared):
            return None  # batched shared index: not supported by this planner
        rm = tuple(ix for ix in shared if ix not in remaining)
        keep_a = tuple(ix for ix in a_inds if ix not in shared_set)
        keep_b = tuple(ix for ix in b_inds if ix not in shared_set)
        raw_steps.append((i, j, pool_nodes[i], pool_nodes[j], rm, keep_a, keep_b))
        for idx in sorted((i, j), reverse=True):
            del pool_inds[idx]
            del pool_nodes[idx]
        pool_inds.append(keep_a + keep_b)
        pool_nodes.append(len(subscripts) + len(raw_steps) - 1)
    if len(pool_inds) != 1 or set(pool_inds[0]) != out_set:
        return None
    return raw_steps


class _MeraDensePlan:
    """Compiled MERA dense contraction plan with persistent scratch buffers."""

    __slots__ = ("n_qubits", "steps_spec", "final_spec", "_local")

    def __init__(self, n_qubits: int, steps_spec, final_spec) -> None:
        self.n_qubits = int(n_qubits)
        self.steps_spec = steps_spec
        self.final_spec = final_spec
        self._local = threading.local()

    def _build_state(self):
        c128 = np.complex128
        steps = []
        for (
            pool_i,
            pool_j,
            a_idx,
            b_idx,
            dimsA,
            permA,
            shapeA,
            dimsB,
            permB,
            shapeB,
            shapeO,
            out_dims,
        ) in self.steps_spec:
            matA = np.empty(shapeA, dtype=c128)
            needA = matA.reshape(dimsA)
            matB = np.empty(shapeB, dtype=c128)
            needB = matB.reshape(dimsB)
            matO = np.empty(shapeO, dtype=c128)
            out_view = matO.reshape(out_dims)
            steps.append(
                (
                    pool_i,
                    pool_j,
                    a_idx,
                    b_idx,
                    needA,
                    matA,
                    permA,
                    needB,
                    matB,
                    permB,
                    matO,
                    out_view,
                )
            )
        final = self.final_spec
        if final[0] == 0:
            (
                _,
                idxA,
                idxB,
                dimsWA,
                permA,
                shapeA,
                dimsWB,
                permB,
                shapeB,
            ) = final
            matA = np.empty(dimsWA, dtype=c128)
            viewA = matA.reshape(shapeA)
            matB = np.empty(dimsWB, dtype=c128)
            viewB = matB.reshape(shapeB)
            final_state = (0, idxA, idxB, matA, viewA, permA, matB, viewB, permB)
        else:
            (_, dims_target, perm_out) = final
            final_state = (1, dims_target, perm_out)
        return tuple(steps), final_state

    def run(self, leaves: Sequence[np.ndarray]) -> np.ndarray:
        """Contract ``leaves`` and return the flat array in the target order."""
        state = getattr(self._local, "state", None)
        if state is None:
            state = self._build_state()
            self._local.state = state
        steps, final = state
        pool = list(leaves)
        for (
            pool_i,
            pool_j,
            a_idx,
            b_idx,
            needA,
            matA,
            permA,
            needB,
            matB,
            permB,
            matO,
            out_view,
        ) in steps:
            arrA = pool[a_idx]
            arrB = pool[b_idx]
            if permA is None and arrA.flags.c_contiguous:
                a2 = arrA.reshape(matA.shape)
            else:
                np.copyto(
                    needA, arrA if permA is None else arrA.transpose(permA)
                )
                a2 = matA
            if permB is None and arrB.flags.c_contiguous:
                b2 = arrB.reshape(matB.shape)
            else:
                np.copyto(
                    needB, arrB if permB is None else arrB.transpose(permB)
                )
                b2 = matB
            np.matmul(a2, b2, out=matO)
            if pool_i > pool_j:
                del pool[pool_i]
                del pool[pool_j]
            else:
                del pool[pool_j]
                del pool[pool_i]
            pool.append(out_view)
        if final[0] == 0:
            (
                _,
                idxA,
                idxB,
                needA,
                viewA,
                permA,
                needB,
                viewB,
                permB,
            ) = final
            arrA = pool[idxA]
            arrB = pool[idxB]
            if permA is None and arrA.flags.c_contiguous:
                a3 = arrA.reshape(viewA.shape)
            else:
                np.copyto(
                    needA, arrA if permA is None else arrA.transpose(permA)
                )
                a3 = viewA
            if permB is None and arrB.flags.c_contiguous:
                b2 = arrB.reshape(viewB.shape)
            else:
                np.copyto(
                    needB, arrB if permB is None else arrB.transpose(permB)
                )
                b2 = viewB
            res = np.matmul(b2, a3)
            return res.reshape(-1)
        (_, dims_target, perm_out) = final
        fresh = np.empty(int(np.prod(dims_target)), dtype=np.complex128)
        src = pool[0]
        np.copyto(
            fresh.reshape(dims_target),
            src if perm_out is None else src.transpose(perm_out),
        )
        return fresh


def _compile_mera_dense_plan(
    raw_steps,
    leaf_count: int,
    subs,
    dims,
    target_q: Tuple[int, ...],
    n_qubits: int,
):
    """Backward-greedy axis-order assignment for one target memory order."""
    n_steps = len(raw_steps)
    if n_steps == 0:
        return None
    node_groups = {}
    for s, raw in enumerate(raw_steps):
        node_groups[leaf_count + s] = (raw[5], raw[6])

    def node_cost(node: int, W: Tuple[int, ...]) -> float:
        if node < leaf_count:
            return _order_cost(subs[node], W, dims)
        g1, g2 = node_groups[node]
        pos = {ix: k for k, ix in enumerate(W)}
        best = None
        for first, second in ((g1, g2), (g2, g1)):
            O = tuple(sorted(first, key=pos.__getitem__)) + tuple(
                sorted(second, key=pos.__getitem__)
            )
            c = _order_cost(O, W, dims)
            if best is None or c < best:
                best = c
        return best if best is not None else 0.0

    desired: Dict[int, Tuple[int, ...]] = {}
    out_order: Dict[int, Tuple[int, ...]] = {}
    step_records: List[Any] = [None] * n_steps
    final_meta: Tuple[Any, ...]

    # -- choose the final layout (batched GEMM if B's physical legs form a
    #    contiguous block of the target memory order; generic copy otherwise)
    pool_i, pool_j, node_a, node_b, rm, keep_a, keep_b = raw_steps[-1]
    best_final = None
    for role in (0, 1):
        if role == 0:
            candA, candB, keepB_ids, idxA, idxB = node_a, node_b, keep_b, pool_i, pool_j
        else:
            candA, candB, keepB_ids, idxA, idxB = node_b, node_a, keep_a, pool_j, pool_i
        bounds = _block_bounds(target_q, keepB_ids)
        if bounds is None:
            continue
        b0, b1 = bounds
        prefix = tuple(target_q[:b0])
        block = tuple(target_q[b0:b1])
        suffix = tuple(target_q[b1:])
        for rmp in _index_perms(rm, dims):
            W_A = prefix + rmp + suffix
            W_B = block + rmp
            cost = node_cost(candA, W_A) + node_cost(candB, W_B)
            if best_final is None or cost < best_final[0]:
                best_final = (
                    cost,
                    idxA,
                    idxB,
                    candA,
                    candB,
                    rmp,
                    prefix,
                    block,
                    suffix,
                    W_A,
                    W_B,
                )
    if best_final is None:
        standard_count = n_steps
        desired[leaf_count + n_steps - 1] = tuple(target_q)
        final_meta = ("generic",)
    else:
        standard_count = n_steps - 1
        (
            _,
            idxA,
            idxB,
            candA,
            candB,
            rmp,
            prefix,
            block,
            suffix,
            W_A,
            W_B,
        ) = best_final
        desired[candA] = W_A
        desired[candB] = W_B
        final_meta = (
            "batched",
            idxA,
            idxB,
            candA,
            candB,
            rmp,
            prefix,
            block,
            suffix,
            W_A,
            W_B,
        )

    # -- compile standard steps in reverse so each consumer's need is known
    for s in range(standard_count - 1, -1, -1):
        raw = raw_steps[s]
        node = leaf_count + s
        D = desired.get(node)
        if D is None:
            return None
        pool_i, pool_j, node_a, node_b, rm, keep_a, keep_b = raw
        d_pos = {ix: k for k, ix in enumerate(D)}
        best = None
        for role in (0, 1):
            if role == 0:
                candA, keepA_ids, idxA = node_a, keep_a, pool_i
                candB, keepB_ids, idxB = node_b, keep_b, pool_j
            else:
                candA, keepA_ids, idxA = node_b, keep_b, pool_j
                candB, keepB_ids, idxB = node_a, keep_a, pool_i
            keepA_order = tuple(sorted(keepA_ids, key=d_pos.__getitem__))
            keepB_order = tuple(sorted(keepB_ids, key=d_pos.__getitem__))
            O = keepA_order + keepB_order
            out_cost = _order_cost(O, D, dims)
            for rmp in _index_perms(rm, dims):
                needA = keepA_order + rmp
                needB = rmp + keepB_order
                cost = out_cost + 0.5 * (
                    node_cost(candA, needA) + node_cost(candB, needB)
                )
                if best is None or cost < best[0]:
                    best = (
                        cost,
                        pool_i,
                        pool_j,
                        idxA,
                        idxB,
                        candA,
                        candB,
                        needA,
                        needB,
                        keepA_order,
                        keepB_order,
                        rmp,
                        O,
                    )
        if best is None:
            return None
        (
            _,
            pool_i,
            pool_j,
            idxA,
            idxB,
            candA,
            candB,
            needA,
            needB,
            keepA_order,
            keepB_order,
            rmp,
            O,
        ) = best
        desired[candA] = needA
        desired[candB] = needB
        out_order[s] = O
        step_records[s] = (
            pool_i,
            pool_j,
            idxA,
            idxB,
            candA,
            candB,
            needA,
            needB,
            keepA_order,
            keepB_order,
            rmp,
            O,
        )

    def src_order(node: int) -> Tuple[int, ...]:
        if node < leaf_count:
            return subs[node]
        return out_order[node - leaf_count]

    steps_spec = []
    for s in range(standard_count):
        (
            pool_i,
            pool_j,
            idxA,
            idxB,
            candA,
            candB,
            needA,
            needB,
            keepA_order,
            keepB_order,
            rmp,
            O,
        ) = step_records[s]
        permA = _transpose_perm(src_order(candA), needA)
        permB = _transpose_perm(src_order(candB), needB)
        dimsA = tuple(int(dims[ix]) for ix in needA)
        dimsB = tuple(int(dims[ix]) for ix in needB)
        pA = _prod_dims(keepA_order, dims)
        K = _prod_dims(rmp, dims)
        pB = _prod_dims(keepB_order, dims)
        out_dims = tuple(int(dims[ix]) for ix in O)
        steps_spec.append(
            (
                pool_i,
                pool_j,
                idxA,
                idxB,
                dimsA,
                permA,
                (pA, K),
                dimsB,
                permB,
                (K, pB),
                (pA, pB),
                out_dims,
            )
        )

    if final_meta[0] == "batched":
        (
            _,
            idxA,
            idxB,
            candA,
            candB,
            rmp,
            prefix,
            block,
            suffix,
            W_A,
            W_B,
        ) = final_meta
        permA = _transpose_perm(src_order(candA), W_A)
        permB = _transpose_perm(src_order(candB), W_B)
        dimsWA = tuple(int(dims[ix]) for ix in W_A)
        dimsWB = tuple(int(dims[ix]) for ix in W_B)
        P = _prod_dims(prefix, dims)
        M = _prod_dims(block, dims)
        S_ = _prod_dims(suffix, dims)
        K = _prod_dims(rmp, dims)
        if P * K * S_ != _prod_dims(W_A, dims) or M * K != _prod_dims(W_B, dims):
            return None
        final_spec: Tuple[Any, ...] = (
            0,
            idxA,
            idxB,
            dimsWA,
            permA,
            (P, K, S_),
            dimsWB,
            permB,
            (M, K),
        )
    else:
        O = out_order[standard_count - 1]
        perm_out = _transpose_perm(O, tuple(target_q))
        dims_target = tuple(int(dims[ix]) for ix in target_q)
        final_spec = (1, dims_target, perm_out)
    return _MeraDensePlan(n_qubits, tuple(steps_spec), final_spec)


@functools.lru_cache(maxsize=32)
def _mera_dense_plans(n_qubits: int, bond_dim: int):
    """Cached ``(dense_plan, statevector_plan)`` pair for a MERA topology."""
    if _opt_einsum_mod is None:
        return None
    try:
        subs, shapes, dims = _mera_dense_topology(n_qubits, bond_dim)
        out_sub = tuple(range(n_qubits))
        args: List[Any] = []
        for s, sh in zip(subs, shapes):
            args.append(_ShapeProxy(sh))
            args.append(s)
        args.append(out_sub)
        path = list(_opt_einsum_mod.contract_path(*args, optimize="auto-hq")[0])
        raw_steps = _mera_dense_raw_steps(subs, out_sub, path)
        if raw_steps is None:
            return None
        leaf_count = len(subs)
        fwd = _compile_mera_dense_plan(
            raw_steps, leaf_count, subs, dims, out_sub, n_qubits
        )
        rev = _compile_mera_dense_plan(
            raw_steps,
            leaf_count,
            subs,
            dims,
            tuple(range(n_qubits - 1, -1, -1)),
            n_qubits,
        )
        if fwd is None or rev is None:
            return None
        return fwd, rev
    except Exception:
        return None


class MERA:
    """Binary MERA with unitaries, isometries and a top tensor."""

    def __init__(
        self,
        n_qubits: int,
        unitaries: Sequence[Sequence[np.ndarray]],
        isometries: Sequence[Sequence[np.ndarray]],
        top: np.ndarray,
        *,
        bond_dim: int | None = None,
    ) -> None:
        n = int(n_qubits)
        if n < 2 or (n & (n - 1)) != 0:
            raise ValueError(f"MERA requires n_qubits to be a power of two >= 2, got {n}")
        self.n_qubits = n
        self.L = int(round(np.log2(n)))
        # infer bond dim from top/isometries if not explicit
        top = np.asarray(top, dtype=np.complex128)
        if top.ndim < 2:
            raise ValueError(
                f"top tensor must have shape (d, d), got {top.shape}"
            )
        inferred = int(top.shape[0])
        if bond_dim is not None and (
            isinstance(bond_dim, bool)
            or not isinstance(bond_dim, (int, np.integer))
        ):
            raise ValueError(
                f"bond_dim must be an integer or None, got {bond_dim!r}"
            )
        if n == 2:
            # A two-qubit MERA has a single level and no virtual bonds; the
            # only valid bond_dim is therefore 2 (matching the top shape).
            if bond_dim is not None and int(bond_dim) != 2:
                raise ValueError(
                    "MERA with n_qubits=2 has no virtual bonds; bond_dim "
                    f"must be 2, got {int(bond_dim)}"
                )
            self.bond_dim = 2
        else:
            D = int(bond_dim) if bond_dim is not None else inferred
            if not 1 <= D <= 4:
                raise ValueError(
                    "MERA binary topology requires 1 <= bond_dim <= "
                    f"phys_dim**2 = 4, got {D}"
                )
            self.bond_dim = D
        self.unitaries: List[List[np.ndarray]] = [
            [np.asarray(u, dtype=np.complex128) for u in level] for level in unitaries
        ]
        self.isometries: List[List[np.ndarray]] = [
            [np.asarray(w, dtype=np.complex128) for w in level] for level in isometries
        ]
        self.top = top
        self._validate_shapes()

    # ------------------------------------------------------------------
    @classmethod
    def random(
        cls, n_qubits: int, bond_dim: int = 2, seed: int | None = None
    ) -> "MERA":
        n = int(n_qubits)
        if n < 2 or (n & (n - 1)) != 0:
            raise ValueError("MERA.random requires n_qubits to be a power of two >= 2")
        if isinstance(bond_dim, bool):
            raise ValueError("bond_dim must be a positive integer")
        D = int(bond_dim)
        if n == 2 and D != 2:
            raise ValueError(
                "MERA with n_qubits=2 has no virtual bonds; bond_dim "
                f"must be 2, got {D}"
            )
        if not 1 <= D <= 4:
            raise ValueError(
                "MERA binary topology requires 1 <= bond_dim <= phys_dim**2 = 4"
            )
        L = int(round(np.log2(n)))
        rng = np.random.default_rng(seed)
        unitaries: List[List[np.ndarray]] = []
        isometries: List[List[np.ndarray]] = []
        for l in range(L):
            m = n >> l
            d_l = 2 if l == 0 else D
            level_u = []
            for _ in range(m // 2):
                M = _random_unitary(d_l * d_l, rng)
                level_u.append(M.reshape(d_l, d_l, d_l, d_l))
            unitaries.append(level_u)
            if l < L - 1:
                level_w = []
                for _ in range(m // 2):
                    W = _random_isometry(d_l * d_l, D, rng)
                    level_w.append(W.reshape(d_l, d_l, D))
                isometries.append(level_w)
            else:
                isometries.append([])
        # top tensor: final level has one unitary producing two legs of dim d_l
        d_last = 2 if L == 1 else D
        tv = rng.normal(size=(d_last, d_last)) + 1j * rng.normal(
            size=(d_last, d_last)
        )
        tv = tv / np.linalg.norm(tv)
        return cls(n, unitaries, isometries, tv, bond_dim=D)

    @classmethod
    def from_arrays(
        cls,
        n_qubits: int,
        unitaries: Sequence[Sequence[Any]],
        isometries: Sequence[Sequence[Any]],
        top: Any,
        bond_dim: int | None = None,
    ) -> "MERA":
        return cls(n_qubits, unitaries, isometries, top, bond_dim=bond_dim)

    # ------------------------------------------------------------------
    def _validate_shapes(self) -> None:
        n, L, D = self.n_qubits, self.L, self.bond_dim
        if len(self.unitaries) != L or len(self.isometries) != L:
            raise ValueError(f"MERA expects {L} levels of unitaries and isometries")
        for l in range(L):
            m = n >> l
            d_l = 2 if l == 0 else D
            if len(self.unitaries[l]) != m // 2:
                raise ValueError(
                    f"level {l}: expected {m // 2} unitaries, got {len(self.unitaries[l])}"
                )
            for u in self.unitaries[l]:
                if u.shape != (d_l, d_l, d_l, d_l):
                    raise ValueError(
                        f"level {l}: unitary shape {u.shape} != {(d_l, d_l, d_l, d_l)}"
                    )
            if l < L - 1:
                if len(self.isometries[l]) != m // 2:
                    raise ValueError(
                        f"level {l}: expected {m // 2} isometries, got {len(self.isometries[l])}"
                    )
                for w in self.isometries[l]:
                    if w.shape != (d_l, d_l, D):
                        raise ValueError(
                            f"level {l}: isometry shape {w.shape} != {(d_l, d_l, D)}"
                        )
            else:
                if self.isometries[l]:
                    raise ValueError("final level must not contain isometries")
        d_last = 2 if L == 1 else D
        if self.top.shape != (d_last, d_last):
            raise ValueError(
                f"top tensor shape {self.top.shape} != {(d_last, d_last)}"
            )

    # ------------------------------------------------------------------
    def _layout(self):
        """Deterministic index labels for all tensors, level by level."""
        key = (self.n_qubits, self.L, self.bond_dim)
        cached = getattr(self, "_layout_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        n, L, D = key
        phys = [("phys", q) for q in range(n)]
        wires = list(phys)
        unis_meta: List[List[Tuple[Any, Any, Any, Any]]] = []
        isos_meta: List[List[Tuple[Any, Any, Any]]] = []
        top_meta: Tuple[Any, Any] | None = None
        for l in range(L):
            m = n >> l
            a_labels = [("a", l, j) for j in range(m)]
            um = [
                (wires[2 * k], wires[2 * k + 1], a_labels[2 * k], a_labels[2 * k + 1])
                for k in range(m // 2)
            ]
            unis_meta.append(um)
            if l < L - 1:
                im = [
                    (
                        a_labels[(2 * k + 1) % m],
                        a_labels[(2 * k + 2) % m],
                        ("w", l, k),
                    )
                    for k in range(m // 2)
                ]
                isos_meta.append(im)
                wires = [("w", l, k) for k in range(m // 2)]
            else:
                isos_meta.append([])
                top_meta = (a_labels[1], a_labels[0])
        result = (phys, unis_meta, isos_meta, top_meta)
        self._layout_cache = (key, result)
        return result

    def _build_network(self) -> TensorNetwork:
        phys, unis_meta, isos_meta, top_meta = self._layout()
        net = TensorNetwork()
        for l in range(self.L):
            for k, (u, meta) in enumerate(zip(self.unitaries[l], unis_meta[l])):
                net.add_tensor(("U", l, k), u, meta)
            for k, (w, meta) in enumerate(zip(self.isometries[l], isos_meta[l])):
                net.add_tensor(("ISO", l, k), w, meta)
        assert top_meta is not None
        net.add_tensor("top", self.top, top_meta)
        return net

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def num_parameters(self) -> int:
        total = int(self.top.size)
        for lvl in self.unitaries:
            total += sum(int(u.size) for u in lvl)
        for lvl in self.isometries:
            total += sum(int(w.size) for w in lvl)
        return total

    def num_parameters_of(self) -> int:
        return self.num_parameters

    @property
    def nbytes(self) -> int:
        total = int(self.top.nbytes)
        for lvl in self.unitaries:
            total += sum(int(u.nbytes) for u in lvl)
        for lvl in self.isometries:
            total += sum(int(w.nbytes) for w in lvl)
        return total

    @property
    def bond_dimensions(self) -> List[int]:
        dims: List[int] = []
        n = self.n_qubits
        for l in range(self.L - 1):
            m_out = n >> (l + 1)
            dims.extend([self.bond_dim] * m_out)
        return dims

    @property
    def max_bond_dimension(self) -> int:
        return int(self.bond_dim)

    def parameter_arrays(self) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        for lvl in self.unitaries:
            out.extend(lvl)
        for lvl in self.isometries:
            out.extend(lvl)
        out.append(self.top)
        return out

    def check_isometries(self) -> Dict[str, float]:
        """Max unitarity / isometry / top-norm residuals."""
        max_u = 0.0
        max_w = 0.0
        for l, lvl in enumerate(self.unitaries):
            d = self.unitaries[l][0].shape[0] if lvl else 1
            for u in lvl:
                # unitary matrix mapping (in1,in2) -> (out1,out2)
                M = u.reshape(d * d, d * d)
                err = np.linalg.norm(M.conj().T @ M - np.eye(d * d))
                max_u = max(max_u, float(err))
        for lvl in self.isometries:
            for w in lvl:
                max_w = max(max_w, isometry_residual(w, (0, 1), (2,)))
        top_err = abs(float(np.linalg.norm(self.top)) - 1.0)
        return {
            "unitarity_error": max_u,
            "isometry_error": max_w,
            "top_norm_error": top_err,
        }

    # ------------------------------------------------------------------
    # Contraction
    # ------------------------------------------------------------------
    def _to_dense_generic(self, optimize: str = "auto") -> np.ndarray:
        """Retained labeled-network contraction (reference path)."""
        net = self._build_network()
        phys, _, _, _ = self._layout()
        res = net.contract(output_inds=phys, optimize=optimize)
        return np.asarray(res, dtype=np.complex128).reshape((2,) * self.n_qubits)

    def _to_dense_structured(self) -> np.ndarray:
        """Contract the layered MERA top-down with batched matrix products.

        Equivalent to contracting :meth:`_build_network`, but exploits the
        hierarchical layout: unitaries become batched matrix products on
        adjacent axes and isometries peel off one wire at a time, avoiding the
        generic pairwise ``opt_einsum``/``tensordot`` path.
        """
        n = self.n_qubits
        T = np.asarray(self.top, dtype=np.complex128).T.copy()
        for l in range(self.L - 1, -1, -1):
            m = n >> l
            d = 2 if l == 0 else self.bond_dim
            d2 = d * d
            T = T.reshape((d,) * m)
            for k in range(m // 2):
                M = self.unitaries[l][k].reshape(d2, d2)
                before = d ** (2 * k)
                after = d ** (m - 2 * k - 2)
                # contract the a_l pair (2k, 2k+1) with unitary k
                T = np.matmul(M, T.reshape(before, d2, after)).reshape((d,) * m)
            if l == 0:
                return np.asarray(T, dtype=np.complex128).reshape((2,) * n)
            # attach level-(l-1) isometries: wire w_{l-1}[k] -> a_{l-1} pair
            for k in range(m):
                W = self.isometries[l - 1][k]
                T = np.tensordot(T, W, axes=([0], [2]))
            # axes are now [a[1], ..., a[m_prev-1], a[0]]; rotate a[0] to front
            m_prev = n >> (l - 1)
            perm = (m_prev - 1,) + tuple(range(m_prev - 1))
            T = np.transpose(T, perm)
        raise RuntimeError("unreachable MERA contraction state")

    def to_dense(self, optimize: str = "auto") -> np.ndarray:
        if optimize == "auto":
            plans = _mera_dense_plans(self.n_qubits, self.bond_dim)
            if plans is not None:
                plan = plans[0]
                if plan is not None:
                    flat = plan.run(self._dense_leaves())
                    return flat.reshape((2,) * self.n_qubits)
            return self._to_dense_structured()
        return self._to_dense_generic(optimize)

    def to_statevector(self, optimize: str = "auto") -> np.ndarray:
        if optimize == "auto":
            plans = _mera_dense_plans(self.n_qubits, self.bond_dim)
            if plans is not None:
                plan = plans[1]
                if plan is not None:
                    flat = plan.run(self._dense_leaves())
                    return flat.reshape(-1)
            return tensor_to_vec(self._to_dense_structured(), self.n_qubits)
        return tensor_to_vec(self._to_dense_generic(optimize), self.n_qubits)

    def _dense_leaves(self) -> List[np.ndarray]:
        """Tensor list in the leaf order used by ``_build_network``."""
        leaves: List[np.ndarray] = []
        for l in range(self.L):
            leaves.extend(self.unitaries[l])
            leaves.extend(self.isometries[l])
        leaves.append(self.top)
        return leaves

    def _double_layer_contract(
        self,
        local_ops: Mapping[int, np.ndarray] | None = None,
        optimize: str = "auto",
    ) -> complex:
        """Contract <psi| O |psi> by building ket/bra double-layer network."""
        phys, unis_meta, isos_meta, top_meta = self._layout()
        phys_set = set(phys)
        net = TensorNetwork()
        # ket tensors
        for l in range(self.L):
            for k, (u, meta) in enumerate(zip(self.unitaries[l], unis_meta[l])):
                net.add_tensor(("ket", "U", l, k), u, meta)
            for k, (w, meta) in enumerate(zip(self.isometries[l], isos_meta[l])):
                net.add_tensor(("ket", "ISO", l, k), w, meta)
        net.add_tensor(("ket", "top"), self.top, top_meta)

        def bra_label(label):
            if label in phys_set:
                return ("physB", label[1])
            return ("bra", label)

        for l in range(self.L):
            for k, (u, meta) in enumerate(zip(self.unitaries[l], unis_meta[l])):
                net.add_tensor(
                    ("bra", "U", l, k),
                    u.conj(),
                    tuple(bra_label(x) for x in meta),
                )
            for k, (w, meta) in enumerate(zip(self.isometries[l], isos_meta[l])):
                net.add_tensor(
                    ("bra", "ISO", l, k),
                    w.conj(),
                    tuple(bra_label(x) for x in meta),
                )
        net.add_tensor(
            ("bra", "top"),
            self.top.conj(),
            tuple(bra_label(x) for x in top_meta),
        )
        # local operators coupling ket and bra physical indices
        for q in range(self.n_qubits):
            O = np.eye(2, dtype=np.complex128)
            if local_ops is not None and q in local_ops:
                O = np.asarray(local_ops[q], dtype=np.complex128)
            net.add_tensor(
                ("op", q),
                O,
                (("physB", q), ("phys", q)),
            )
        return complex(net.contract(output_inds=[], optimize=optimize))

    def norm_squared(self, optimize: str = "auto") -> float:
        if self.n_qubits <= 12:
            v = self.to_statevector()
            return float(np.vdot(v, v).real)
        return max(float(np.real(self._double_layer_contract(None, optimize))), 0.0)

    def norm(self, optimize: str = "auto") -> float:
        return float(np.sqrt(self.norm_squared(optimize=optimize)))

    def expectation(
        self,
        observable: Any,
        *,
        normalize: bool = True,
        optimize: str = "auto",
    ) -> float | complex:
        terms = parse_observable(observable, self.n_qubits)
        if self.n_qubits <= 12:
            v = self.to_statevector()
            total = expectation_dense_terms(v, terms, self.n_qubits)
            if normalize:
                ns = float(np.vdot(v, v).real)
                if ns > 0:
                    total = total / ns
            return real_if_close(total)
        total = 0.0 + 0.0j
        for codes, coeff in terms:
            ops = {
                q: pauli_matrix(int(code))
                for q, code in enumerate(codes)
                if int(code) != 0
            }
            total += coeff * self._double_layer_contract(ops, optimize)
        if normalize:
            ns = self.norm_squared(optimize)
            if ns > 0:
                total /= ns
        return real_if_close(total)

    # ------------------------------------------------------------------
    def probabilities(self, optimize: str = "auto") -> np.ndarray:
        v = self.to_statevector(optimize=optimize)
        p = np.abs(v) ** 2
        s = p.sum()
        return p / s if s > 0 else p

    def sample(
        self, shots: int = 1000, seed: int | None = None, optimize: str = "auto"
    ) -> Dict[str, int]:
        if self.n_qubits > 20:
            raise ValueError("MERA.sample is limited to n_qubits <= 20 (dense sampling)")
        return sample_counts_from_probabilities(
            self.probabilities(optimize=optimize), shots, self.n_qubits, seed=seed
        )

    def fidelity(self, other: Any, optimize: str = "auto") -> float:
        v = self.to_statevector(optimize=optimize)
        ns = float(np.vdot(v, v).real)
        if isinstance(other, MERA):
            w = other.to_statevector(optimize=optimize)
            nw = float(np.vdot(w, w).real)
        else:
            w = np.asarray(other, dtype=np.complex128).reshape(-1)
            nw = float(np.vdot(w, w).real)
        ov = abs(np.vdot(w, v)) ** 2
        denom = ns * nw
        return float(ov / denom) if denom > 0 else 0.0

    def copy(self) -> "MERA":
        return MERA(
            self.n_qubits,
            [[u.copy() for u in lvl] for lvl in self.unitaries],
            [[w.copy() for w in lvl] for lvl in self.isometries],
            self.top.copy(),
            bond_dim=self.bond_dim,
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"MERA(n_qubits={self.n_qubits}, levels={self.L}, "
            f"bond_dim={self.bond_dim}, num_parameters={self.num_parameters})"
        )


__all__ = ["MERA"]
