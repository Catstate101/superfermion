"""Projected Entangled Pair States (PEPS) on an ``Lx x Ly x Lz`` cubic lattice.

Conventions
-----------
* Site ordering: ``q = (x * Ly + y) * Lz + z`` (row-major, little-endian qubit
  index).
* Each site tensor has seven axes ``(xm, xp, ym, yp, zm, zp, p)``: the six
  virtual bonds towards ``-x/+x/-y/+y/-z/+z`` neighbours and the physical axis
  of dimension 2.  Boundary virtual bonds have dimension 1.
* Neighbouring virtual bonds contract ``xp`` with the neighbour's ``xm``,
  ``yp`` with ``ym`` and ``zp`` with ``zm``.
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
)
from .core import TensorNetwork
from .mps import MPS, _SWAP_LITTLE, _reorder_two_qubit_gate

_AXIS_NAMES = ("xm", "xp", "ym", "yp", "zm", "zp", "p")
_PRUNE_TOL = 1e-12


class PEPS3D:
    """Cubic-lattice PEPS with exact double-layer contractions via opt_einsum."""

    def __init__(
        self,
        tensors: Sequence[np.ndarray],
        Lx: int,
        Ly: int,
        Lz: int,
        *,
        discarded_weight: float = 0.0,
        truncation_events: int = 0,
    ) -> None:
        self.Lx = int(Lx)
        self.Ly = int(Ly)
        self.Lz = int(Lz)
        if self.Lx < 1 or self.Ly < 1 or self.Lz < 1:
            raise ValueError("Lx, Ly and Lz must be >= 1")
        n = self.Lx * self.Ly * self.Lz
        if len(tensors) != n:
            raise ValueError(f"expected {n} site tensors, got {len(tensors)}")
        ts = []
        for q, t in enumerate(tensors):
            t = np.asarray(t, dtype=np.complex128)
            if t.ndim != 7:
                raise ValueError(
                    f"site {q} tensor must have 7 axes (xm,xp,ym,yp,zm,zp,p)"
                )
            if t.shape[6] != 2:
                raise ValueError(f"site {q} physical dimension must be 2")
            ts.append(t.copy())
        self.tensors: List[np.ndarray] = ts
        self.n_qubits = n
        self.discarded_weight = float(discarded_weight)
        self.truncation_events = int(truncation_events)
        self._validate()

    # ------------------------------------------------------------------
    def _site(self, x: int, y: int, z: int) -> int:
        return (x * self.Ly + y) * self.Lz + z

    def _coords(self, q: int) -> Tuple[int, int, int]:
        x = int(q) // (self.Ly * self.Lz)
        rem = int(q) % (self.Ly * self.Lz)
        return x, rem // self.Lz, rem % self.Lz

    def _validate(self) -> None:
        for x in range(self.Lx):
            for y in range(self.Ly):
                for z in range(self.Lz):
                    t = self.tensors[self._site(x, y, z)]
                    if x == 0 and t.shape[0] != 1:
                        raise ValueError(f"xm boundary bond at ({x},{y},{z}) must be 1")
                    if x == self.Lx - 1 and t.shape[1] != 1:
                        raise ValueError(f"xp boundary bond at ({x},{y},{z}) must be 1")
                    if y == 0 and t.shape[2] != 1:
                        raise ValueError(f"ym boundary bond at ({x},{y},{z}) must be 1")
                    if y == self.Ly - 1 and t.shape[3] != 1:
                        raise ValueError(f"yp boundary bond at ({x},{y},{z}) must be 1")
                    if z == 0 and t.shape[4] != 1:
                        raise ValueError(f"zm boundary bond at ({x},{y},{z}) must be 1")
                    if z == self.Lz - 1 and t.shape[5] != 1:
                        raise ValueError(f"zp boundary bond at ({x},{y},{z}) must be 1")
                    if x < self.Lx - 1:
                        right = t.shape[1]
                        nbr = self.tensors[self._site(x + 1, y, z)].shape[0]
                        if right != nbr:
                            raise ValueError(
                                f"x bond mismatch between ({x},{y},{z}) and "
                                f"({x+1},{y},{z}): {right} != {nbr}"
                            )
                    if y < self.Ly - 1:
                        right = t.shape[3]
                        nbr = self.tensors[self._site(x, y + 1, z)].shape[2]
                        if right != nbr:
                            raise ValueError(
                                f"y bond mismatch between ({x},{y},{z}) and "
                                f"({x},{y+1},{z}): {right} != {nbr}"
                            )
                    if z < self.Lz - 1:
                        right = t.shape[5]
                        nbr = self.tensors[self._site(x, y, z + 1)].shape[4]
                        if right != nbr:
                            raise ValueError(
                                f"z bond mismatch between ({x},{y},{z}) and "
                                f"({x},{y},{z+1}): {right} != {nbr}"
                            )

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @staticmethod
    def _entry_vector(item: Any) -> np.ndarray:
        if isinstance(item, str) and item in ("0", "1"):
            return np.array([1.0, 0.0]) if item == "0" else np.array([0.0, 1.0])
        if isinstance(item, (int, np.integer)) and int(item) in (0, 1):
            return np.array([1.0, 0.0]) if int(item) == 0 else np.array([0.0, 1.0])
        v = np.asarray(item, dtype=np.complex128).reshape(-1)
        if v.size != 2:
            raise ValueError("product state entries must be bits or length-2 vectors")
        return v

    @classmethod
    def product_state(cls, grid: Sequence[Sequence[Sequence[Any]]]) -> "PEPS3D":
        """Product PEPS from an ``Lx x Ly x Lz`` grid of bits or 2-vectors."""
        Lx = len(grid)
        Ly = len(grid[0]) if Lx else 0
        Lz = len(grid[0][0]) if Lx and Ly else 0
        if Lx < 1 or Ly < 1 or Lz < 1:
            raise ValueError("state grid must be non-empty")
        for plane in grid:
            if len(plane) != Ly:
                raise ValueError("state grid must be rectangular")
            for row in plane:
                if len(row) != Lz:
                    raise ValueError("state grid must be rectangular")
        tensors = []
        for x in range(Lx):
            for y in range(Ly):
                for z in range(Lz):
                    v = cls._entry_vector(grid[x][y][z])
                    t = np.zeros((1, 1, 1, 1, 1, 1, 2), dtype=np.complex128)
                    t[0, 0, 0, 0, 0, 0, :] = v
                    tensors.append(t)
        return cls(tensors, Lx, Ly, Lz)

    @classmethod
    def zero_state(cls, Lx: int, Ly: int, Lz: int) -> "PEPS3D":
        return cls.product_state(
            [[["0"] * int(Lz) for _ in range(int(Ly))] for _ in range(int(Lx))]
        )

    @classmethod
    def random_peps(
        cls,
        Lx: int,
        Ly: int,
        Lz: int,
        bond_dim: int = 2,
        seed: int | None = None,
    ) -> "PEPS3D":
        Lx, Ly, Lz = int(Lx), int(Ly), int(Lz)
        if Lx < 1 or Ly < 1 or Lz < 1:
            raise ValueError("Lx, Ly and Lz must be >= 1")
        D = int(bond_dim)
        if D < 1:
            raise ValueError("bond_dim must be >= 1")
        rng = np.random.default_rng(seed)
        xbond: Dict[Tuple[int, int, int], int] = {}
        ybond: Dict[Tuple[int, int, int], int] = {}
        zbond: Dict[Tuple[int, int, int], int] = {}
        for x in range(Lx):
            for y in range(Ly):
                for z in range(Lz):
                    if x < Lx - 1:
                        xbond[(x, y, z)] = D
                    if y < Ly - 1:
                        ybond[(x, y, z)] = D
                    if z < Lz - 1:
                        zbond[(x, y, z)] = D
        tensors = []
        for x in range(Lx):
            for y in range(Ly):
                for z in range(Lz):
                    dxm = 1 if x == 0 else xbond[(x - 1, y, z)]
                    dxp = 1 if x == Lx - 1 else xbond[(x, y, z)]
                    dym = 1 if y == 0 else ybond[(x, y - 1, z)]
                    dyp = 1 if y == Ly - 1 else ybond[(x, y, z)]
                    dzm = 1 if z == 0 else zbond[(x, y, z - 1)]
                    dzp = 1 if z == Lz - 1 else zbond[(x, y, z)]
                    shape = (dxm, dxp, dym, dyp, dzm, dzp, 2)
                    zarr = rng.normal(size=shape) + 1j * rng.normal(size=shape)
                    zarr /= np.sqrt(np.prod(shape[:-1]))
                    tensors.append(zarr.astype(np.complex128))
        obj = cls(tensors, Lx, Ly, Lz)
        vec = obj.to_statevector()
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            obj.tensors[0] = obj.tensors[0] / norm
        return obj

    @classmethod
    def from_grid(
        cls, grid: Sequence[Sequence[Sequence[np.ndarray]]]
    ) -> "PEPS3D":
        Lx = len(grid)
        Ly = len(grid[0]) if Lx else 0
        Lz = len(grid[0][0]) if Lx and Ly else 0
        if Lx < 1 or Ly < 1 or Lz < 1:
            raise ValueError("tensor grid must be non-empty")
        flat = []
        for x in range(Lx):
            if len(grid[x]) != Ly:
                raise ValueError("tensor grid must be rectangular")
            for y in range(Ly):
                if len(grid[x][y]) != Lz:
                    raise ValueError("tensor grid must be rectangular")
                for z in range(Lz):
                    flat.append(np.asarray(grid[x][y][z], dtype=np.complex128))
        return cls(flat, Lx, Ly, Lz)

    @classmethod
    def from_mps(cls, mps: MPS) -> "PEPS3D":
        """Embed a 1D MPS as a ``1 x 1 x n`` PEPS3D (exact, same tensors)."""
        n = mps.n_qubits
        tensors = []
        for A in mps.tensors:
            Dl, _, Dr = A.shape
            T = np.zeros((1, 1, 1, 1, Dl, Dr, 2), dtype=np.complex128)
            T[0, 0, 0, 0, :, :, :] = A.transpose(0, 2, 1)
            tensors.append(T)
        peps = cls(tensors, 1, 1, n)
        peps.discarded_weight = mps.discarded_weight
        peps.truncation_events = mps.truncation_events
        return peps

    @classmethod
    def from_statevector(
        cls,
        psi: Any,
        Lx: int,
        Ly: int,
        Lz: int,
        n_qubits: int | None = None,
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
    ) -> "PEPS3D":
        """Decompose a dense state vector into a PEPS3D on an ``Lx x Ly x Lz`` grid.

        The vector is decomposed into an MPS along a 3D Hamiltonian path that
        visits every site once with unit-length steps (alternating ``y`` per
        ``x`` plane and ``z`` per row), then each MPS tensor is mapped onto the
        path's virtual bonds.  The decomposition is exact up to the optional
        ``max_bond`` / ``cutoff`` truncation.
        """
        Lx, Ly, Lz = int(Lx), int(Ly), int(Lz)
        if Lx < 1 or Ly < 1 or Lz < 1:
            raise ValueError("Lx, Ly and Lz must be >= 1")
        n = Lx * Ly * Lz
        if n_qubits is not None and int(n_qubits) != n:
            raise ValueError("n_qubits does not match Lx*Ly*Lz")
        psi_arr = np.asarray(psi, dtype=np.complex128).reshape(-1)
        if psi_arr.size != 1 << n:
            raise ValueError(f"state vector length {psi_arr.size} != 2**{n}")

        path: List[int] = []
        for x in range(Lx):
            ys = range(Ly) if x % 2 == 0 else range(Ly - 1, -1, -1)
            for k, y in enumerate(ys):
                zs = (
                    range(Lz)
                    if (x * Ly + k) % 2 == 0
                    else range(Lz - 1, -1, -1)
                )
                for z in zs:
                    path.append((x * Ly + y) * Lz + z)

        idx = np.arange(1 << n, dtype=np.int64)
        dst = np.zeros_like(idx)
        for k, q in enumerate(path):
            dst |= ((idx >> k) & 1) << q
        mps = MPS.from_statevector(
            psi_arr[dst], n, max_bond=max_bond, cutoff=cutoff, prune_tol=_PRUNE_TOL
        )

        axis_of_delta = {
            (-1, 0, 0): 0,
            (1, 0, 0): 1,
            (0, -1, 0): 2,
            (0, 1, 0): 3,
            (0, 0, -1): 4,
            (0, 0, 1): 5,
        }
        def coords_of(qq: int) -> Tuple[int, int, int]:
            return qq // (Ly * Lz), (qq % (Ly * Lz)) // Lz, qq % Lz

        tensors: List[np.ndarray] = [None] * n  # type: ignore[list-item]
        for k, q in enumerate(path):
            Dl, _, Dr = mps.tensors[k].shape
            x, y, z = coords_of(q)
            prev_axis: int | None = None
            next_axis: int | None = None
            if k > 0:
                px, py, pz = coords_of(path[k - 1])
                prev_axis = axis_of_delta[(px - x, py - y, pz - z)]
            if k < n - 1:
                nx, ny, nz = coords_of(path[k + 1])
                next_axis = axis_of_delta[(nx - x, ny - y, nz - z)]
            boundary_axes = []
            if x == 0:
                boundary_axes.append(0)
            if x == Lx - 1:
                boundary_axes.append(1)
            if y == 0:
                boundary_axes.append(2)
            if y == Ly - 1:
                boundary_axes.append(3)
            if z == 0:
                boundary_axes.append(4)
            if z == Lz - 1:
                boundary_axes.append(5)
            if prev_axis is None:
                prev_axis = next(
                    ax
                    for ax in (0, 4, 2, 3, 5, 1)
                    if ax in boundary_axes and ax != next_axis
                )
            if next_axis is None:
                next_axis = next(
                    ax
                    for ax in (5, 1, 3, 2, 4, 0)
                    if ax in boundary_axes and ax != prev_axis
                )
            shape = [1, 1, 1, 1, 1, 1, 2]
            shape[prev_axis] = Dl
            shape[next_axis] = Dr
            T = np.zeros(shape, dtype=np.complex128)
            rem = [ax for ax in range(7) if ax not in (prev_axis, 6, next_axis)]
            view = T.transpose([prev_axis, 6, next_axis] + rem)
            view[:, :, :, 0, 0, 0, 0] = mps.tensors[k]
            tensors[q] = T
        peps = cls(tensors, Lx, Ly, Lz)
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
                for z in range(self.Lz):
                    t = self.tensors[self._site(x, y, z)]
                    if x < self.Lx - 1:
                        dims.append(int(t.shape[1]))
                    if y < self.Ly - 1:
                        dims.append(int(t.shape[3]))
                    if z < self.Lz - 1:
                        dims.append(int(t.shape[5]))
        return dims

    @property
    def max_bond_dimension(self) -> int:
        dims = self.bond_dimensions
        return max(dims) if dims else 1

    def copy(self) -> "PEPS3D":
        p = PEPS3D([t.copy() for t in self.tensors], self.Lx, self.Ly, self.Lz)
        p.discarded_weight = self.discarded_weight
        p.truncation_events = self.truncation_events
        return p

    def _internal_labels(self, x: int, y: int, z: int):
        labels: List[Any] = [None] * 7
        if x > 0:
            labels[0] = ("vx", x - 1, y, z)
        if x < self.Lx - 1:
            labels[1] = ("vx", x, y, z)
        if y > 0:
            labels[2] = ("vy", x, y - 1, z)
        if y < self.Ly - 1:
            labels[3] = ("vy", x, y, z)
        if z > 0:
            labels[4] = ("vz", x, y, z - 1)
        if z < self.Lz - 1:
            labels[5] = ("vz", x, y, z)
        labels[6] = ("p", x, y, z)
        axes_keep = [ax for ax in range(7) if labels[ax] is not None]
        return [labels[ax] for ax in axes_keep], axes_keep

    # ------------------------------------------------------------------
    # Dense contraction
    # ------------------------------------------------------------------
    def to_dense(self, optimize: str = "auto") -> np.ndarray:
        net = TensorNetwork()
        for x in range(self.Lx):
            for y in range(self.Ly):
                for z in range(self.Lz):
                    t = self.tensors[self._site(x, y, z)]
                    labels, axes_keep = self._internal_labels(x, y, z)
                    arr = np.squeeze(
                        t, axis=tuple(ax for ax in range(7) if ax not in axes_keep)
                    )
                    if arr.ndim != len(labels):
                        raise ValueError(
                            f"PEPS3D site ({x},{y},{z}) boundary axes must be dimension 1"
                        )
                    # Internal dense path already holds canonical complex128
                    # arrays; store views without the defensive copy.
                    net.tensors[(x, y, z)] = arr
                    net.inds[(x, y, z)] = tuple(labels)
        phys_out = [
            ("p", x, y, z)
            for x in range(self.Lx)
            for y in range(self.Ly)
            for z in range(self.Lz)
        ]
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
        z: int,
        local_op: np.ndarray | None,
    ) -> Tuple[np.ndarray, List[Any]]:
        O = np.eye(2, dtype=np.complex128) if local_op is None else local_op
        D = np.einsum("abcdefp,ABCDEFP,Pp->abcdefABCDEF", t, t.conj(), O)
        ket_labels: List[Any] = [None] * 6
        bra_labels: List[Any] = [None] * 6
        if x > 0:
            ket_labels[0] = ("vx", x - 1, y, z)
            bra_labels[0] = ("VX", x - 1, y, z)
        if x < self.Lx - 1:
            ket_labels[1] = ("vx", x, y, z)
            bra_labels[1] = ("VX", x, y, z)
        if y > 0:
            ket_labels[2] = ("vy", x, y - 1, z)
            bra_labels[2] = ("VY", x, y - 1, z)
        if y < self.Ly - 1:
            ket_labels[3] = ("vy", x, y, z)
            bra_labels[3] = ("VY", x, y, z)
        if z > 0:
            ket_labels[4] = ("vz", x, y, z - 1)
            bra_labels[4] = ("VZ", x, y, z - 1)
        if z < self.Lz - 1:
            ket_labels[5] = ("vz", x, y, z)
            bra_labels[5] = ("VZ", x, y, z)
        labels = ket_labels + bra_labels
        axes_keep = [ax for ax in range(12) if labels[ax] is not None]
        kept_labels = [labels[ax] for ax in axes_keep]
        if axes_keep:
            D = np.squeeze(
                D, axis=tuple(ax for ax in range(12) if ax not in axes_keep)
            )
        return D, kept_labels

    def _contract_double_layer(
        self,
        local_ops: Mapping[int, np.ndarray] | None = None,
        optimize: str = "auto",
    ) -> complex:
        net = TensorNetwork()
        for x in range(self.Lx):
            for y in range(self.Ly):
                for z in range(self.Lz):
                    q = self._site(x, y, z)
                    t = self.tensors[q]
                    op = None if local_ops is None else local_ops.get(q)
                    D, labels = self._double_layer_tensor(t, x, y, z, op)
                    if D.ndim == 0:
                        net.add_tensor((x, y, z), D.reshape(1), (("scalar", x, y, z),))
                        continue
                    net.add_tensor((x, y, z), D, labels)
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
    def apply_one_site_gate(self, U: np.ndarray, q: int) -> "PEPS3D":
        U = np.asarray(U, dtype=np.complex128)
        if U.shape != (2, 2):
            raise ValueError("one-site gate must be a 2x2 matrix")
        q = validate_qubit_indices([q], self.n_qubits)[0]
        t = self.tensors[q]
        self.tensors[q] = np.tensordot(t, U.T, axes=([6], [0]))
        return self

    def apply_two_site_gate(
        self,
        U: np.ndarray,
        qubits: Sequence[int],
        *,
        max_bond: int | None = None,
        cutoff: float = 0.0,
    ) -> "PEPS3D":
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
        xa, ya, za = self._coords(a)
        xb, yb, zb = self._coords(b)
        if xb == xa + 1 and yb == ya and zb == za:
            shared_a, shared_b = 1, 0
        elif yb == ya + 1 and xb == xa and zb == za:
            shared_a, shared_b = 3, 2
        elif zb == za + 1 and xb == xa and yb == ya:
            shared_a, shared_b = 5, 4
        else:
            raise ValueError(
                "PEPS3D.apply_two_site_gate supports nearest-neighbour lattice "
                f"sites only; got qubits {q0} at ({xa},{ya},{za}) and "
                f"{q1} at ({xb},{yb},{zb})"
            )
        U = _reorder_two_qubit_gate(U, [q0, q1], [a, b])
        Ta, Tb = self.tensors[a], self.tensors[b]
        ka = [k for k in range(7) if k != shared_a]
        kb = [k for k in range(7) if k != shared_b]
        M = np.tensordot(Ta, Tb, axes=([shared_a], [shared_b]))
        idx_pa = len(ka) - 1
        idx_pb = len(ka) + len(kb) - 1
        M = apply_two_qubit_axes(M, U, idx_pa, idx_pb)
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
        arr_a = Us.reshape(tuple(int(d) for d in dims_a) + (d_new,))
        meanings_a = [_AXIS_NAMES[k] for k in ka] + ["bond"]
        self.tensors[a] = self._transpose_to_standard(arr_a, meanings_a, shared_a)
        arr_b = (S[:, None] * Vh).reshape((d_new,) + tuple(int(d) for d in dims_b))
        meanings_b = ["bond"] + [_AXIS_NAMES[k] for k in kb]
        self.tensors[b] = self._transpose_to_standard(arr_b, meanings_b, shared_b)
        return self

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
    ) -> "PEPS3D":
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
        raise NotImplementedError("PEPS3D.apply_gate supports 1- and 2-qubit gates")

    def _grid_path(self, a: int, b: int) -> List[int]:
        """Shortest 6-neighbour lattice path (site indices) from ``a`` to ``b``."""
        start = self._coords(a)
        goal = self._coords(b)
        prev: Dict[Tuple[int, int, int], Tuple[int, int, int] | None] = {start: None}
        queue: List[Tuple[int, int, int]] = [start]
        head = 0
        neighbors = (
            (0, 0, 1),
            (0, 1, 0),
            (1, 0, 0),
            (0, 0, -1),
            (0, -1, 0),
            (-1, 0, 0),
        )
        while head < len(queue):
            x, y, z = queue[head]
            head += 1
            if (x, y, z) == goal:
                break
            for dx, dy, dz in neighbors:
                nx, ny, nz = x + dx, y + dy, z + dz
                if (
                    0 <= nx < self.Lx
                    and 0 <= ny < self.Ly
                    and 0 <= nz < self.Lz
                    and (nx, ny, nz) not in prev
                ):
                    prev[(nx, ny, nz)] = (x, y, z)
                    queue.append((nx, ny, nz))
        path: List[int] = []
        cur: Tuple[int, int, int] | None = goal
        while cur is not None:
            path.append(self._site(cur[0], cur[1], cur[2]))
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
    ) -> "PEPS3D":
        cap, cut = validate_bond_cutoff(max_bond, cutoff)
        for name, qubits, U in iter_circuit_gates(circuit, params):
            if len(qubits) == 1:
                self.apply_one_site_gate(U, qubits[0])
                continue
            if len(qubits) != 2:
                raise NotImplementedError(
                    "PEPS3D gate application does not support "
                    f"{len(qubits)}-qubit gate {name!r}"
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
            # Route logical qubit along the shortest lattice path with exact
            # adjacent SWAPs (no truncation or counter updates), apply the
            # physical gate on the final edge, then undo the SWAP chain.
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
    # Sampling / fidelity (dense; small lattices)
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
        if isinstance(other, PEPS3D):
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
            f"PEPS3D(Lx={self.Lx}, Ly={self.Ly}, Lz={self.Lz}, "
            f"max_bond={self.max_bond_dimension}, "
            f"num_parameters={self.num_parameters})"
        )


__all__ = ["PEPS3D"]
