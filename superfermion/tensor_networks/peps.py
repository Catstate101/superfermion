"""Projected Entangled Pair States (PEPS) on an ``Lx x Ly`` square grid.

Conventions
-----------
* Site ordering: ``q = x * Ly + y`` (row-major, little-endian qubit index).
* Each site tensor has five axes ``(u, r, d, l, p)``: up, right, down, left
  virtual bonds and the physical axis of dimension 2.  Boundary virtual bonds
  have dimension 1.
* Neighbouring virtual bonds are contracted: right of ``(x, y)`` with left of
  ``(x, y+1)``; down of ``(x, y)`` with up of ``(x+1, y)``.
* ``to_dense`` returns a rank-n tensor whose axis ``q`` is qubit ``q``;
  ``to_statevector`` flattens it to Superfermion's little-endian order.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from ._common import (
    TRUNCATION_WEIGHT_TOL,
    apply_two_qubit_axes,
    iter_circuit_gates,
    pauli_matrix,
    real_if_close,
    sample_counts_from_probabilities,
    svd_truncate,
    tensor_to_vec,
    validate_bond_cutoff,
    validate_qubit_indices,
    vec_to_tensor,
)
from .core import TensorNetwork
from .mps import MPS, _SWAP_LITTLE, _reorder_two_qubit_gate

_AXIS_NAMES = ("u", "r", "d", "l", "p")
_PRUNE_TOL = 1e-12


class PEPS:
    """Square-grid PEPS with exact double-layer contractions via opt_einsum."""

    def __init__(
        self,
        tensors: Sequence[np.ndarray],
        Lx: int,
        Ly: int,
        *,
        discarded_weight: float = 0.0,
        truncation_events: int = 0,
    ) -> None:
        self.Lx = int(Lx)
        self.Ly = int(Ly)
        if self.Lx < 1 or self.Ly < 1:
            raise ValueError("Lx and Ly must be >= 1")
        n = self.Lx * self.Ly
        if len(tensors) != n:
            raise ValueError(f"expected {n} site tensors, got {len(tensors)}")
        ts = []
        for q, t in enumerate(tensors):
            t = np.asarray(t, dtype=np.complex128)
            if t.ndim != 5:
                raise ValueError(f"site {q} tensor must have 5 axes (u,r,d,l,p)")
            if t.shape[4] != 2:
                raise ValueError(f"site {q} physical dimension must be 2")
            ts.append(t.copy())
        self.tensors: List[np.ndarray] = ts
        self.n_qubits = n
        self.discarded_weight = float(discarded_weight)
        self.truncation_events = int(truncation_events)
        self._validate()

    # ------------------------------------------------------------------
    def _site(self, x: int, y: int) -> int:
        return x * self.Ly + y

    def _coords(self, q: int) -> Tuple[int, int]:
        return int(q) // self.Ly, int(q) % self.Ly

    def _validate(self) -> None:
        for x in range(self.Lx):
            for y in range(self.Ly):
                t = self.tensors[self._site(x, y)]
                if y == 0 and t.shape[3] != 1:
                    raise ValueError(f"left boundary bond at ({x},{y}) must be 1")
                if y == self.Ly - 1 and t.shape[1] != 1:
                    raise ValueError(f"right boundary bond at ({x},{y}) must be 1")
                if x == 0 and t.shape[0] != 1:
                    raise ValueError(f"up boundary bond at ({x},{y}) must be 1")
                if x == self.Lx - 1 and t.shape[2] != 1:
                    raise ValueError(f"down boundary bond at ({x},{y}) must be 1")
                if y < self.Ly - 1:
                    right = t.shape[1]
                    nbr_left = self.tensors[self._site(x, y + 1)].shape[3]
                    if right != nbr_left:
                        raise ValueError(
                            f"horizontal bond mismatch between ({x},{y}) and "
                            f"({x},{y+1}): {right} != {nbr_left}"
                        )
                if x < self.Lx - 1:
                    down = t.shape[2]
                    nbr_up = self.tensors[self._site(x + 1, y)].shape[0]
                    if down != nbr_up:
                        raise ValueError(
                            f"vertical bond mismatch between ({x},{y}) and "
                            f"({x+1},{y}): {down} != {nbr_up}"
                        )

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @classmethod
    def product_state(cls, grid: Sequence[Sequence[Any]]) -> "PEPS":
        """Product PEPS from an ``Lx x Ly`` grid of bits or 2-vectors."""
        Lx = len(grid)
        Ly = len(grid[0]) if Lx else 0
        if Lx < 1 or Ly < 1:
            raise ValueError("state grid must be non-empty")
        for row in grid:
            if len(row) != Ly:
                raise ValueError("state grid must be rectangular")
        tensors = []
        for x in range(Lx):
            for y in range(Ly):
                item = grid[x][y]
                if isinstance(item, str) and item in ("0", "1"):
                    v = np.array([1.0, 0.0]) if item == "0" else np.array([0.0, 1.0])
                elif isinstance(item, (int, np.integer)) and int(item) in (0, 1):
                    v = np.array([1.0, 0.0]) if int(item) == 0 else np.array([0.0, 1.0])
                else:
                    v = np.asarray(item, dtype=np.complex128).reshape(-1)
                    if v.size != 2:
                        raise ValueError("product state entries must be bits or length-2 vectors")
                t = np.zeros((1, 1, 1, 1, 2), dtype=np.complex128)
                t[0, 0, 0, 0, :] = v
                tensors.append(t)
        return cls(tensors, Lx, Ly)

    @classmethod
    def zero_state(cls, Lx: int, Ly: int) -> "PEPS":
        return cls.product_state([["0"] * int(Ly) for _ in range(int(Lx))])

    @classmethod
    def random_peps(
        cls,
        Lx: int,
        Ly: int,
        bond_dim: int = 2,
        seed: int | None = None,
    ) -> "PEPS":
        Lx, Ly = int(Lx), int(Ly)
        if Lx < 1 or Ly < 1:
            raise ValueError("Lx and Ly must be >= 1")
        D = int(bond_dim)
        if D < 1:
            raise ValueError("bond_dim must be >= 1")
        rng = np.random.default_rng(seed)
        # assign internal bond dimensions
        hdim: Dict[Tuple[int, int], int] = {}
        vdim: Dict[Tuple[int, int], int] = {}
        for x in range(Lx):
            for y in range(Ly):
                if y < Ly - 1:
                    hdim[(x, y)] = D
                if x < Lx - 1:
                    vdim[(x, y)] = D
        tensors = []
        for x in range(Lx):
            for y in range(Ly):
                du = 1 if x == 0 else vdim[(x - 1, y)]
                dr = 1 if y == Ly - 1 else hdim[(x, y)]
                dd = 1 if x == Lx - 1 else vdim[(x, y)]
                dl = 1 if y == 0 else hdim[(x, y - 1)]
                shape = (du, dr, dd, dl, 2)
                z = rng.normal(size=shape) + 1j * rng.normal(size=shape)
                z /= np.sqrt(np.prod(shape[:-1]))
                tensors.append(z.astype(np.complex128))
        obj = cls(tensors, Lx, Ly)
        # Normalise the random state so norm_squared() == 1 (consistent with
        # TTN/MERA random states and PEPS.from_statevector normalisation).
        vec = obj.to_statevector()
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            obj.tensors[0] = obj.tensors[0] / norm
        return obj

    @classmethod
    def from_grid(cls, grid: Sequence[Sequence[np.ndarray]]) -> "PEPS":
        Lx = len(grid)
        Ly = len(grid[0]) if Lx else 0
        flat = []
        for x in range(Lx):
            if len(grid[x]) != Ly:
                raise ValueError("tensor grid must be rectangular")
            for y in range(Ly):
                flat.append(np.asarray(grid[x][y], dtype=np.complex128))
        return cls(flat, Lx, Ly)

    @classmethod
    def from_mps(cls, mps: MPS) -> "PEPS":
        """Embed a 1D MPS as a ``1 x n`` PEPS (exact, same tensors)."""
        n = mps.n_qubits
        tensors = []
        for q, A in enumerate(mps.tensors):
            Dl, d, Dr = A.shape
            T = np.zeros((1, Dr, 1, Dl, 2), dtype=np.complex128)
            T[0, :, 0, :, :] = A.transpose(2, 0, 1)  # (r, l, p) = A[l, p, r]
            tensors.append(T)
        peps = cls(tensors, 1, n)
        peps.discarded_weight = mps.discarded_weight
        peps.truncation_events = mps.truncation_events
        return peps

    @classmethod
    def from_statevector(
        cls,
        psi: Any,
        Lx: int,
        Ly: int,
        n_qubits: int | None = None,
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
    ) -> "PEPS":
        """Decompose a dense state vector into a PEPS on an ``Lx x Ly`` grid.

        The vector is decomposed into an MPS along a snake path that visits
        every grid site once (rows alternate left-to-right / right-to-left),
        then each MPS tensor is mapped onto the grid virtual bonds.  The result
        is exact (up to optional ``max_bond`` / ``cutoff`` truncation) for any
        grid shape; off-path grid bonds simply carry dimension 1.  For 1D grids
        this coincides with the MPS embedding.
        """
        Lx, Ly = int(Lx), int(Ly)
        if Lx < 1 or Ly < 1:
            raise ValueError("Lx and Ly must be >= 1")
        n = Lx * Ly
        if n_qubits is not None and int(n_qubits) != n:
            raise ValueError("n_qubits does not match Lx*Ly")
        psi_arr = np.asarray(psi, dtype=np.complex128).reshape(-1)
        if psi_arr.size != 1 << n:
            raise ValueError(f"state vector length {psi_arr.size} != 2**{n}")

        path: List[int] = []
        for x in range(Lx):
            ys = range(Ly) if x % 2 == 0 else range(Ly - 1, -1, -1)
            for y in ys:
                path.append(x * Ly + y)

        # Reorder statevector bits so MPS site k corresponds to grid site path[k].
        idx = np.arange(1 << n, dtype=np.int64)
        dst = np.zeros_like(idx)
        for k, q in enumerate(path):
            dst |= ((idx >> k) & 1) << q
        mps = MPS.from_statevector(
            psi_arr[dst],
            n,
            max_bond=max_bond,
            cutoff=cutoff,
            prune_tol=_PRUNE_TOL,
        )

        # Grid bond axis (u=0, r=1, d=2, l=3, p=4) pointing to a neighbour delta.
        axis_of_delta = {(-1, 0): 0, (0, 1): 1, (1, 0): 2, (0, -1): 3}
        tensors: List[np.ndarray] = [None] * n  # type: ignore[list-item]
        for k, q in enumerate(path):
            Dl, d, Dr = mps.tensors[k].shape
            x, y = q // Ly, q % Ly
            prev_axis: int | None = None
            next_axis: int | None = None
            if k > 0:
                px, py = path[k - 1] // Ly, path[k - 1] % Ly
                prev_axis = axis_of_delta[(px - x, py - y)]
            if k < n - 1:
                nx, ny = path[k + 1] // Ly, path[k + 1] % Ly
                next_axis = axis_of_delta[(nx - x, ny - y)]
            boundary_axes = []
            if x == 0:
                boundary_axes.append(0)
            if y == Ly - 1:
                boundary_axes.append(1)
            if x == Lx - 1:
                boundary_axes.append(2)
            if y == 0:
                boundary_axes.append(3)
            if prev_axis is None:
                prev_axis = next(
                    ax for ax in (3, 0, 1, 2)
                    if ax in boundary_axes and ax != next_axis
                )
            if next_axis is None:
                next_axis = next(
                    ax for ax in (1, 2, 3, 0)
                    if ax in boundary_axes and ax != prev_axis
                )
            shape = [1, 1, 1, 1, 2]
            shape[prev_axis] = Dl
            shape[next_axis] = Dr
            T = np.zeros(shape, dtype=np.complex128)
            rem = [ax for ax in range(5) if ax not in (prev_axis, 4, next_axis)]
            view = T.transpose([prev_axis, 4, next_axis] + rem)
            view[:, :, :, 0, 0] = mps.tensors[k]
            tensors[q] = T
        peps = cls(tensors, Lx, Ly)
        peps.discarded_weight = mps.discarded_weight
        peps.truncation_events = mps.truncation_events
        return peps

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def num_parameters(self) -> int:
        return int(sum(int(t.size) for t in self.tensors))

    def num_parameters_of(self) -> int:
        return self.num_parameters

    @property
    def nbytes(self) -> int:
        return int(sum(int(t.nbytes) for t in self.tensors))

    @property
    def bond_dimensions(self) -> List[int]:
        dims: List[int] = []
        for x in range(self.Lx):
            for y in range(self.Ly):
                t = self.tensors[self._site(x, y)]
                if y < self.Ly - 1:
                    dims.append(int(t.shape[1]))
                if x < self.Lx - 1:
                    dims.append(int(t.shape[2]))
        return dims

    @property
    def max_bond_dimension(self) -> int:
        dims = self.bond_dimensions
        return max(dims) if dims else 1

    def copy(self) -> "PEPS":
        p = PEPS([t.copy() for t in self.tensors], self.Lx, self.Ly)
        p.discarded_weight = self.discarded_weight
        p.truncation_events = self.truncation_events
        return p

    def _internal_labels(self, x: int, y: int):
        """Return (labels, axes_to_keep) for the ket tensor at (x, y)."""
        labels: List[Any] = [None] * 5
        if x > 0:
            labels[0] = ("v", x - 1, y)
        if y < self.Ly - 1:
            labels[1] = ("h", x, y)
        if x < self.Lx - 1:
            labels[2] = ("v", x, y)
        if y > 0:
            labels[3] = ("h", x, y - 1)
        labels[4] = ("p", x, y)
        axes_keep = [ax for ax in range(5) if labels[ax] is not None]
        return [labels[ax] for ax in axes_keep], axes_keep

    # ------------------------------------------------------------------
    # Dense contraction
    # ------------------------------------------------------------------
    def to_dense(self, optimize: str = "auto") -> np.ndarray:
        net = TensorNetwork()
        for x in range(self.Lx):
            for y in range(self.Ly):
                t = self.tensors[self._site(x, y)]
                labels, axes_keep = self._internal_labels(x, y)
                arr = np.squeeze(t, axis=tuple(ax for ax in range(5) if ax not in axes_keep))
                if arr.ndim != len(labels):
                    # squeeze removes only size-1 axes, but boundary axes must
                    # all be size 1; validate defensively
                    raise ValueError(
                        f"PEPS site ({x},{y}) boundary axes must be dimension 1"
                    )
                # Internal dense path already holds canonical complex128
                # arrays; store views without the defensive copy in add_tensor.
                net.tensors[(x, y)] = arr
                net.inds[(x, y)] = tuple(labels)
        phys_out = [("p", x, y) for x in range(self.Lx) for y in range(self.Ly)]
        res = net.contract(output_inds=phys_out, optimize=optimize)
        shape = (2,) * self.n_qubits
        return np.asarray(res, dtype=np.complex128).reshape(shape)

    def to_statevector(self, optimize: str = "auto") -> np.ndarray:
        return tensor_to_vec(self.to_dense(optimize=optimize), self.n_qubits)

    # ------------------------------------------------------------------
    # Double-layer contractions
    # ------------------------------------------------------------------
    def _double_layer_tensor(
        self,
        t: np.ndarray,
        x: int,
        y: int,
        local_op: np.ndarray | None,
    ) -> Tuple[np.ndarray, List[Any]]:
        """Contract physical ket/bra axes of site (x,y) with local operator.

        Returns the reduced tensor and the list of remaining index labels
        (ket bonds use ``('h'/'v', ...)`` and bra bonds use ``('H'/'V', ...)``).
        """
        O = np.eye(2, dtype=np.complex128) if local_op is None else local_op
        # ket axes u,r,d,l,p ; bra axes U,R,D,L,P
        D = np.einsum("urdlp,URDLP,Pp->urdlURDL", t, t.conj(), O)
        # axes order: u(0), r(1), d(2), l(3), U(4), R(5), D(6), L(7)
        ket_labels: List[Any] = [None] * 4
        bra_labels: List[Any] = [None] * 4
        if x > 0:
            ket_labels[0] = ("v", x - 1, y)
            bra_labels[0] = ("V", x - 1, y)
        if y < self.Ly - 1:
            ket_labels[1] = ("h", x, y)
            bra_labels[1] = ("H", x, y)
        if x < self.Lx - 1:
            ket_labels[2] = ("v", x, y)
            bra_labels[2] = ("V", x, y)
        if y > 0:
            ket_labels[3] = ("h", x, y - 1)
            bra_labels[3] = ("H", x, y - 1)
        labels = ket_labels + bra_labels  # corresponds to D axes 0..3, 4..7
        axes_keep = [ax for ax in range(8) if labels[ax] is not None]
        kept_labels = [labels[ax] for ax in axes_keep]
        if axes_keep:
            D = np.squeeze(D, axis=tuple(ax for ax in range(8) if ax not in axes_keep))
        return D, kept_labels

    def _contract_double_layer(
        self,
        local_ops: Mapping[int, np.ndarray] | None = None,
        optimize: str = "auto",
    ) -> complex:
        net = TensorNetwork()
        for x in range(self.Lx):
            for y in range(self.Ly):
                q = self._site(x, y)
                t = self.tensors[q]
                op = None if local_ops is None else local_ops.get(q)
                D, labels = self._double_layer_tensor(t, x, y, op)
                if D.ndim == 0:
                    # single-site PEPS: scalar contribution
                    if len(net) == 0:
                        net.add_tensor((x, y), D.reshape(1), (("scalar", x, y),))
                    else:  # pragma: no cover
                        net.add_tensor((x, y), D.reshape(1), (("scalar", x, y),))
                    continue
                net.add_tensor((x, y), D, labels)
        # if only scalars were added (n=1) contract all open indices
        if len(net) == 1 and len(net.inds[next(iter(net.tensors))]) == 1:
            arr = next(iter(net.tensors.values()))
            return complex(np.squeeze(arr))
        return complex(net.contract(output_inds=[], optimize=optimize))

    def norm_squared(self, optimize: str = "auto") -> float:
        return max(float(np.real(self._contract_double_layer(None, optimize))), 0.0)

    def norm(self, optimize: str = "auto") -> float:
        return float(np.sqrt(self.norm_squared(optimize=optimize)))

    def expectation(
        self,
        observable: Any,
        *,
        normalize: bool = True,
        optimize: str = "auto",
    ) -> float | complex:
        from ._common import parse_observable

        terms = parse_observable(observable, self.n_qubits)
        total = 0.0 + 0.0j
        for codes, coeff in terms:
            ops = {
                q: pauli_matrix(int(code))
                for q, code in enumerate(codes)
                if int(code) != 0
            }
            total += coeff * self._contract_double_layer(ops, optimize)
        if normalize:
            ns = self.norm_squared(optimize=optimize)
            if ns > 0:
                total = total / ns
        return real_if_close(total)

    # ------------------------------------------------------------------
    # Gates
    # ------------------------------------------------------------------
    def apply_one_site_gate(self, U: np.ndarray, q: int) -> "PEPS":
        U = np.asarray(U, dtype=np.complex128)
        if U.shape != (2, 2):
            raise ValueError("one-site gate must be a 2x2 matrix")
        q = validate_qubit_indices([q], self.n_qubits)[0]
        t = self.tensors[q]
        # new[..., o] = sum_p t[..., p] U[o, p]
        self.tensors[q] = np.tensordot(t, U.T, axes=([4], [0]))
        return self

    def apply_two_site_gate(
        self,
        U: np.ndarray,
        qubits: Sequence[int],
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
    ) -> "PEPS":
        if len(qubits) != 2:
            raise ValueError("two-site gate requires exactly 2 qubits")
        U = np.asarray(U, dtype=np.complex128)
        if U.shape != (4, 4):
            raise ValueError("two-site gate must be a 4x4 matrix")
        q0, q1 = validate_qubit_indices(qubits, self.n_qubits)
        if q0 == q1:
            raise ValueError("two-site gate requires distinct qubits")
        cap, cut = validate_bond_cutoff(max_bond, cutoff)
        a, b = (q0, q1) if q0 < q1 else (q1, q0)
        xa, ya = self._coords(a)
        xb, yb = self._coords(b)
        same_row = xa == xb and abs(ya - yb) == 1
        same_col = ya == yb and abs(xa - xb) == 1
        if not (same_row or same_col):
            raise ValueError(
                "PEPS.apply_two_site_gate supports nearest-neighbour grid sites "
                f"only; got qubits {q0} at ({xa},{ya}) and {q1} at ({xb},{yb})"
            )
        U = _reorder_two_qubit_gate(U, [q0, q1], [a, b])
        Ta, Tb = self.tensors[a], self.tensors[b]
        if same_row:
            # b is right of a (a < b); shared: a.r (axis1) with b.l (axis3)
            shared_a, shared_b = 1, 3
        else:
            # b is below a; shared: a.d (axis2) with b.u (axis0)
            shared_a, shared_b = 2, 0
        ka = [k for k in range(5) if k != shared_a]
        kb = [k for k in range(5) if k != shared_b]
        M = np.tensordot(Ta, Tb, axes=([shared_a], [shared_b]))
        # axes: a-side remaining (in order ka), then b-side remaining (in order kb)
        # apply U to the two physical axes: pa is last of a block, pb last of b block
        idx_pa = len(ka) - 1
        idx_pb = len(ka) + len(kb) - 1
        M = self._apply_gate_to_merged(M, U, idx_pa, idx_pb)
        la = len(ka)
        dims_a = M.shape[:la]
        dims_b = M.shape[la:]
        Ra = int(np.prod(dims_a)) if dims_a else 1
        Rb = int(np.prod(dims_b)) if dims_b else 1
        Mat = M.reshape(Ra, Rb)
        Us, S, Vh, dropped = svd_truncate(
            Mat, max_bond=cap, cutoff=cut, prune_tol=_PRUNE_TOL
        )
        d_new = Us.shape[1]
        dropped_val = float(dropped)
        if dropped_val > TRUNCATION_WEIGHT_TOL:
            self.discarded_weight += dropped_val
            self.truncation_events += 1
        # rebuild site a tensor
        dims_a_new = tuple(int(d) for d in dims_a) + (d_new,)
        arr_a = Us.reshape(dims_a_new)
        meanings_a = [("u", "r", "d", "l", "p")[k] for k in ka] + ["bond"]
        self.tensors[a] = self._transpose_to_standard(arr_a, meanings_a, shared_a)
        # rebuild site b tensor
        dims_b_new = (d_new,) + tuple(int(d) for d in dims_b)
        arr_b = (S[:, None] * Vh).reshape(dims_b_new)
        meanings_b = ["bond"] + [("u", "r", "d", "l", "p")[k] for k in kb]
        self.tensors[b] = self._transpose_to_standard(arr_b, meanings_b, shared_b)
        return self

    @staticmethod
    def _apply_gate_to_merged(
        M: np.ndarray, U: np.ndarray, idx_a: int, idx_b: int
    ) -> np.ndarray:
        return apply_two_qubit_axes(M, U, idx_a, idx_b)

    @staticmethod
    def _transpose_to_standard(
        arr: np.ndarray, meanings: Sequence[str], bond_axis: int
    ) -> np.ndarray:
        shared_name = _AXIS_NAMES[bond_axis]
        standard = [
            "bond" if name == shared_name else name for name in _AXIS_NAMES
        ]
        pos = {name: i for i, name in enumerate(meanings)}
        perm = [pos[name] for name in standard]
        return np.asarray(arr.transpose(perm), dtype=np.complex128)

    def apply_gate(
        self,
        U: np.ndarray,
        qubits: int | Sequence[int],
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
    ) -> "PEPS":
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
        raise NotImplementedError("PEPS.apply_gate supports 1- and 2-qubit gates")

    def _grid_path(self, a: int, b: int) -> List[int]:
        """Shortest 4-neighbour grid path (site indices) from ``a`` to ``b``."""
        start = (a // self.Ly, a % self.Ly)
        goal = (b // self.Ly, b % self.Ly)
        prev: Dict[Tuple[int, int], Tuple[int, int] | None] = {start: None}
        queue: List[Tuple[int, int]] = [start]
        head = 0
        while head < len(queue):
            x, y = queue[head]
            head += 1
            if (x, y) == goal:
                break
            for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.Lx and 0 <= ny < self.Ly and (nx, ny) not in prev:
                    prev[(nx, ny)] = (x, y)
                    queue.append((nx, ny))
        path: List[int] = []
        cur: Tuple[int, int] | None = goal
        while cur is not None:
            path.append(self._site(cur[0], cur[1]))
            cur = prev[cur]
        path.reverse()
        return path

    def apply_circuit(
        self,
        circuit: Any,
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
        params: Mapping[str, Any] | None = None,
    ) -> "PEPS":
        cap, cut = validate_bond_cutoff(max_bond, cutoff)
        for name, qubits, U in iter_circuit_gates(circuit, params):
            if len(qubits) == 1:
                self.apply_one_site_gate(U, qubits[0])
                continue
            if len(qubits) != 2:
                raise NotImplementedError(
                    f"PEPS gate application does not support {len(qubits)}-qubit gate {name!r}"
                )
            q0, q1 = validate_qubit_indices(qubits, self.n_qubits)
            if q0 == q1:
                raise ValueError("two-site gate requires distinct qubits")
            a, b = (q0, q1) if q0 < q1 else (q1, q0)
            U_sorted = _reorder_two_qubit_gate(U, [q0, q1], [a, b])
            path = self._grid_path(a, b)
            if len(path) == 2:
                self.apply_two_site_gate(
                    U_sorted, [a, b], max_bond=cap, cutoff=cut
                )
                continue
            # Route logical qubit a along the shortest grid path next to b via
            # exact adjacent SWAPs (no truncation or counter updates), apply
            # the gate on the final edge, then undo the SWAP chain.
            for i in range(len(path) - 2):
                self.apply_two_site_gate(
                    _SWAP_LITTLE,
                    [path[i], path[i + 1]],
                    max_bond=None,
                    cutoff=0.0,
                )
            self.apply_two_site_gate(
                U_sorted, [path[-2], b], max_bond=cap, cutoff=cut
            )
            for i in range(len(path) - 3, -1, -1):
                self.apply_two_site_gate(
                    _SWAP_LITTLE,
                    [path[i], path[i + 1]],
                    max_bond=None,
                    cutoff=0.0,
                )
        return self

    # ------------------------------------------------------------------
    # Sampling / fidelity (dense; small grids)
    # ------------------------------------------------------------------
    def probabilities(self, optimize: str = "auto") -> np.ndarray:
        v = self.to_statevector(optimize=optimize)
        p = np.abs(v) ** 2
        s = p.sum()
        return p / s if s > 0 else p

    def sample(
        self, shots: int = 1000, seed: int | None = None, optimize: str = "auto"
    ) -> Dict[str, int]:
        return sample_counts_from_probabilities(
            self.probabilities(optimize=optimize), shots, self.n_qubits, seed=seed
        )

    def fidelity(self, other: Any, optimize: str = "auto") -> float:
        v = self.to_statevector(optimize=optimize)
        ns = float(np.vdot(v, v).real)
        if isinstance(other, PEPS):
            w = other.to_statevector(optimize=optimize)
            nw = float(np.vdot(w, w).real)
        else:
            w = np.asarray(other, dtype=np.complex128).reshape(-1)
            nw = float(np.vdot(w, w).real)
        ov = abs(np.vdot(w, v)) ** 2
        denom = ns * nw
        return float(ov / denom) if denom > 0 else 0.0

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"PEPS(Lx={self.Lx}, Ly={self.Ly}, max_bond={self.max_bond_dimension}, "
            f"num_parameters={self.num_parameters})"
        )


__all__ = ["PEPS"]
