"""Generic tensor network graph with an opt_einsum/einsum contraction engine."""

from __future__ import annotations

import functools
import string
from typing import Any, Dict, Hashable, List, Sequence, Tuple

import numpy as np

from ._common import _opt_einsum as _opt_einsum_mod

_ALPHABET = string.ascii_letters + string.digits


@functools.lru_cache(maxsize=256)
def _compiled_expression(
    expr: str,
    shapes: Tuple[Tuple[int, ...], ...],
    optimize: str,
):
    """Cache ``opt_einsum`` contraction expressions across identical topologies."""
    return _opt_einsum_mod.contract_expression(expr, *shapes, optimize=optimize)


@functools.lru_cache(maxsize=256)
def _distinct_index_count(
    tensor_inds: Tuple[Tuple[Hashable, ...], ...],
) -> int:
    """Number of distinct index labels appearing in a tensor-index topology."""
    seen = set()
    for inds in tensor_inds:
        seen.update(inds)
    return len(seen)


@functools.lru_cache(maxsize=256)
def _integer_topology(
    tensor_inds: Tuple[Tuple[Hashable, ...], ...],
    output_inds: Tuple[Hashable, ...],
) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]]:
    """Encode arbitrary index labels as dense integers for opt_einsum planning."""
    encoding: Dict[Hashable, int] = {}
    for inds in tensor_inds:
        for ix in inds:
            if ix not in encoding:
                encoding[ix] = len(encoding)
    for ix in output_inds:
        if ix not in encoding:
            encoding[ix] = len(encoding)
    subscripts = tuple(tuple(encoding[ix] for ix in inds) for inds in tensor_inds)
    out_sub = tuple(encoding[ix] for ix in output_inds)
    return subscripts, out_sub


def _build_general_plan(
    subscripts: Tuple[Tuple[int, ...], ...],
    output_sub: Tuple[int, ...],
    path: Sequence[Sequence[int]],
):
    """Convert an opt_einsum path into tensordot/batched-matmul steps."""
    pool: List[Tuple[int, ...]] = [tuple(inds) for inds in subscripts]
    out_set = set(output_sub)
    steps = []
    for step in path:
        if len(step) == 1 or int(step[0]) == int(step[1]):
            raise ValueError(
                "unary contraction steps are not supported by the >62-index "
                "tensordot executor"
            )
        i, j = int(step[0]), int(step[1])
        inds_a = pool[i]
        inds_b = pool[j]
        if len(set(inds_a)) != len(inds_a) or len(set(inds_b)) != len(inds_b):
            raise ValueError(
                "the >62-index contraction fallback does not support repeated "
                "indices within a single tensor"
            )
        set_b = set(inds_b)
        shared = [ix for ix in inds_a if ix in set_b]
        shared_set = set(shared)
        # An index shared by the pair is summed only if it is not needed by any
        # remaining operand or the requested output; otherwise it acts as a
        # batch (Hadamard) index that is kept in the intermediate result.
        remaining = set(out_set)
        for k, inds in enumerate(pool):
            if k != i and k != j:
                remaining.update(inds)
        batch = [ix for ix in shared if ix in remaining]
        removed = [ix for ix in shared if ix not in remaining]
        rest_a = [ix for ix in inds_a if ix not in shared_set]
        rest_b = [ix for ix in inds_b if ix not in shared_set]
        new_inds = tuple(batch) + tuple(rest_a) + tuple(rest_b)
        steps.append(
            (
                i,
                j,
                tuple(inds_a.index(ix) for ix in batch),
                tuple(inds_a.index(ix) for ix in removed),
                tuple(inds_a.index(ix) for ix in rest_a),
                tuple(inds_b.index(ix) for ix in batch),
                tuple(inds_b.index(ix) for ix in removed),
                tuple(inds_b.index(ix) for ix in rest_b),
            )
        )
        for idx in sorted((i, j), reverse=True):
            del pool[idx]
        pool.append(new_inds)
    if len(pool) != 1:
        raise ValueError(
            "contraction path did not reduce the network to a single tensor"
        )
    final_inds = pool[0]
    if set(final_inds) != set(output_sub):
        raise ValueError(
            "contraction path left an index mismatch with output_inds"
        )
    perm = tuple(final_inds.index(ix) for ix in output_sub)
    return tuple(steps), perm


class _ShapeProxy:
    """Minimal array-like exposing only ``shape`` for opt_einsum path planning."""

    __slots__ = ("shape",)

    def __init__(self, shape: Tuple[int, ...]) -> None:
        self.shape = tuple(int(d) for d in shape)


@functools.lru_cache(maxsize=256)
def _general_contraction_plan(
    subscripts: Tuple[Tuple[int, ...], ...],
    output_sub: Tuple[int, ...],
    shapes: Tuple[Tuple[int, ...], ...],
    optimize: str,
):
    """Plan (and cache) a >62-index contraction using opt_einsum's path search."""
    args: List[Any] = []
    for inds, shape in zip(subscripts, shapes):
        args.append(_ShapeProxy(shape))
        args.append(inds)
    args.append(output_sub)
    path_info = _opt_einsum_mod.contract_path(*args, optimize=optimize)
    return _build_general_plan(subscripts, output_sub, list(path_info[0]))


@functools.lru_cache(maxsize=256)
def _topology_expression(
    tensor_inds: Tuple[Tuple[Hashable, ...], ...],
    output_inds: Tuple[Hashable, ...],
) -> str:
    """Build a string subscript expression for a tensor-index topology."""
    all_inds: List[Hashable] = []
    seen = set()
    for inds in tensor_inds:
        for ix in inds:
            if ix not in seen:
                seen.add(ix)
                all_inds.append(ix)
    if len(all_inds) > len(_ALPHABET):
        raise ValueError(
            f"network has {len(all_inds)} distinct indices; at most "
            f"{len(_ALPHABET)} are supported by the string-subscript engine"
        )
    lab = {ix: _ALPHABET[k] for k, ix in enumerate(all_inds)}
    subscripts = ["".join(lab[ix] for ix in inds) for inds in tensor_inds]
    out_label = "".join(lab[ix] for ix in output_inds)
    return ",".join(subscripts) + "->" + out_label


class TensorNetwork:
    """A named-index tensor graph (the "generic tensor network" ansatz).

    Each tensor is registered with a name and a tuple of hashable index labels.
    Indices shared by two tensors are contracted; indices appearing once are
    open (output) indices.  Contraction uses ``opt_einsum`` when installed and
    falls back to ``numpy.einsum``.

    Example
    -------
    >>> net = TensorNetwork()
    >>> net.add_tensor("psi", np.ones((2, 2)) / 2, ("s0", "s1"))
    'psi'
    >>> net.add_tensor("phi", np.ones((2, 2)) / 2, ("s0", "s1"))
    'phi'
    >>> float(np.real(net.contract()))  # <psi|phi> style full contraction
    1.0
    """

    def __init__(self) -> None:
        self.tensors: Dict[Hashable, np.ndarray] = {}
        self.inds: Dict[Hashable, Tuple[Hashable, ...]] = {}

    # -- construction -----------------------------------------------------
    def add_tensor(
        self,
        name: Hashable,
        data: Any,
        inds: Sequence[Hashable],
    ) -> Hashable:
        if isinstance(inds, (str, bytes)):
            raise TypeError(
                "inds must be a sequence of index labels, not a string; "
                "pass a tuple/list such as ('a', 'b')"
            )
        arr = np.asarray(data, dtype=np.complex128)
        try:
            inds = tuple(inds)
        except TypeError as exc:
            raise TypeError(
                f"inds must be an iterable of index labels, got {type(inds)!r}"
            ) from exc
        if arr.ndim != len(inds):
            raise ValueError(
                f"tensor {name!r} has {arr.ndim} axes but {len(inds)} indices"
            )
        if name in self.tensors:
            raise ValueError(f"tensor {name!r} already exists in the network")
        self.tensors[name] = arr.copy()
        self.inds[name] = inds
        return name

    def add_tensor_auto(self, data: Any, inds: Sequence[Hashable]) -> Hashable:
        k = 0
        while k in self.tensors:
            k += 1
        return self.add_tensor(k, data, inds)

    def remove_tensor(self, name: Hashable) -> None:
        del self.tensors[name]
        del self.inds[name]

    def copy(self) -> "TensorNetwork":
        other = TensorNetwork()
        other.tensors = {k: v.copy() for k, v in self.tensors.items()}
        other.inds = dict(self.inds)
        return other

    def __len__(self) -> int:
        return len(self.tensors)

    def __contains__(self, name: Hashable) -> bool:
        return name in self.tensors

    @property
    def num_tensors(self) -> int:
        return len(self.tensors)

    @property
    def all_indices(self) -> List[Hashable]:
        seen: List[Hashable] = []
        counts: Dict[Hashable, int] = {}
        for inds in self.inds.values():
            for ix in inds:
                if ix not in counts:
                    seen.append(ix)
                counts[ix] = counts.get(ix, 0) + 1
        return seen

    @property
    def open_indices(self) -> List[Hashable]:
        counts = self._index_counts()
        return [ix for ix, c in counts.items() if c == 1]

    @property
    def bond_indices(self) -> List[Hashable]:
        totals: Dict[Hashable, int] = {}
        owners: Dict[Hashable, int] = {}
        for inds in self.inds.values():
            local: Dict[Hashable, int] = {}
            for ix in inds:
                local[ix] = local.get(ix, 0) + 1
            for ix, c in local.items():
                totals[ix] = totals.get(ix, 0) + c
                owners[ix] = owners.get(ix, 0) + 1
        return [
            ix
            for ix in self.all_indices
            if totals[ix] == 2 and owners[ix] == 2
        ]

    def _index_counts(self) -> Dict[Hashable, int]:
        counts: Dict[Hashable, int] = {}
        for inds in self.inds.values():
            for ix in inds:
                counts[ix] = counts.get(ix, 0) + 1
        return counts

    def index_dim(self, ind: Hashable) -> int:
        dims = set()
        found = False
        for name, inds in self.inds.items():
            shape = self.tensors[name].shape
            for ax, ix in enumerate(inds):
                if ix == ind:
                    found = True
                    dims.add(int(shape[ax]))
        if not found:
            raise KeyError(f"unknown index {ind!r}")
        if len(dims) != 1:
            raise ValueError(f"inconsistent dimensions for index {ind!r}: {dims}")
        return int(next(iter(dims)))

    def check_dimensions(self) -> None:
        """Raise ValueError if a shared index has conflicting dimensions."""
        for ind in self.all_indices:
            self.index_dim(ind)

    # -- statistics -------------------------------------------------------
    @property
    def num_parameters(self) -> int:
        return int(sum(int(t.size) for t in self.tensors.values()))

    @property
    def nbytes(self) -> int:
        return int(sum(int(t.nbytes) for t in self.tensors.values()))

    def num_parameters_of(self) -> int:
        return self.num_parameters

    # -- contraction ------------------------------------------------------
    def contract(
        self,
        output_inds: Sequence[Hashable] | None = None,
        optimize: str = "auto",
    ) -> np.ndarray:
        """Contract the whole network.

        Args:
            output_inds: ordered open indices to keep; ``None`` keeps every
                index that appears exactly once (in first-seen order). Pass
                ``[]`` for a scalar.
            optimize: contraction-path strategy forwarded to ``opt_einsum``.
        """
        if not self.tensors:
            if output_inds is not None:
                empty_output = list(output_inds)
                seen_empty: set = set()
                for ix in empty_output:
                    if ix in seen_empty:
                        raise ValueError(f"duplicate output index {ix!r}")
                    seen_empty.add(ix)
                for ix in empty_output:
                    raise KeyError(f"output index {ix!r} not present in network")
            return np.array(1.0, dtype=np.complex128)
        if output_inds is None:
            output = list(self.open_indices)
        else:
            output = list(output_inds)

        names = list(self.tensors.keys())
        arrays = [self.tensors[n] for n in names]
        counts = self._index_counts()

        # validate output indices
        seen_out = set()
        for ix in output:
            if ix not in counts:
                raise KeyError(f"output index {ix!r} not present in network")
            if ix in seen_out:
                raise ValueError(f"duplicate output index {ix!r}")
            seen_out.add(ix)

        # every non-output index must be contracted at least twice
        for ix, c in counts.items():
            if ix not in seen_out and c < 2:
                raise ValueError(
                    f"index {ix!r} is open (appears {c} time(s)) but was not "
                    "listed in output_inds; contraction would leave it dangling"
                )
        for ix, c in counts.items():
            if ix in seen_out and c < 1:
                raise KeyError(ix)

        tensor_inds = tuple(self.inds[n] for n in names)
        output_tuple = tuple(output)
        if _distinct_index_count(tensor_inds) > len(_ALPHABET):
            return self._contract_general(
                tensor_inds, output_tuple, arrays, optimize
            )

        expr = _topology_expression(tensor_inds, output_tuple)

        if len(arrays) == 1:
            arr = arrays[0]
            if _opt_einsum_mod is not None:
                return np.asarray(_opt_einsum_mod.contract(expr, arr, optimize=optimize))
            return np.asarray(np.einsum(expr, arr))

        if _opt_einsum_mod is not None:
            result = None
            if isinstance(optimize, str):
                shapes = tuple(a.shape for a in arrays)
                try:
                    compiled = _compiled_expression(expr, shapes, optimize)
                except Exception:
                    compiled = None
                if compiled is not None:
                    try:
                        result = compiled(*arrays)
                    except Exception:
                        result = None
            if result is None:
                result = _opt_einsum_mod.contract(
                    expr, *arrays, optimize=optimize, backend="numpy"
                )
        else:
            # numpy.einsum has no opt_einsum strategy names; map the standard
            # opt_einsum keywords explicitly and reject unknown ones.
            opt = optimize
            if isinstance(opt, str):
                if opt in ("auto", "auto-hq"):
                    opt = True
                elif opt in ("greedy", "optimal"):
                    pass
                else:
                    raise ValueError(
                        f"unknown optimize strategy {optimize!r}; expected "
                        "'auto', 'auto-hq', 'greedy', 'optimal', or an "
                        "explicit contraction path"
                    )
            result = np.einsum(expr, *arrays, optimize=opt)
        return np.asarray(result, dtype=np.complex128)

    def _contract_general(
        self,
        tensor_inds: Tuple[Tuple[Hashable, ...], ...],
        output_inds: Tuple[Hashable, ...],
        arrays: List[np.ndarray],
        optimize: str = "auto",
    ) -> np.ndarray:
        """Contract >62-index networks with an integer-labeled tensordot plan.

        ``opt_einsum`` plans the contraction order with dense integer labels,
        while evaluation uses ``numpy.tensordot`` and axis transposes, lifting
        the 62-symbol string-subscript ceiling of ``numpy.einsum``.
        """
        if _opt_einsum_mod is None:
            raise ValueError(
                "networks with more than 62 distinct indices require opt_einsum; "
                "install opt_einsum to contract this network"
            )
        subscripts, out_sub = _integer_topology(tensor_inds, output_inds)
        if len(arrays) == 1:
            inds = tensor_inds[0]
            if len(set(inds)) != len(inds):
                raise ValueError(
                    "the >62-index contraction fallback does not support "
                    "repeated indices within a single tensor"
                )
            keep_set = set(output_inds)
            sum_axes = tuple(
                ax for ax, ix in enumerate(inds) if ix not in keep_set
            )
            res = (
                np.sum(arrays[0], axis=sum_axes)
                if sum_axes
                else np.asarray(arrays[0])
            )
            kept = [ix for ix in inds if ix in keep_set]
            if out_sub:
                res = np.transpose(res, tuple(kept.index(ix) for ix in output_inds))
            return np.asarray(res, dtype=np.complex128)

        shapes = tuple(tuple(int(d) for d in a.shape) for a in arrays)
        plan = None
        if isinstance(optimize, str):
            try:
                plan = _general_contraction_plan(
                    subscripts, out_sub, shapes, optimize
                )
            except Exception:
                plan = None
        if plan is None:
            args: List[Any] = []
            for shape, inds in zip(shapes, subscripts):
                args.append(_ShapeProxy(shape))
                args.append(inds)
            args.append(out_sub)
            try:
                path_info = _opt_einsum_mod.contract_path(
                    *args, optimize=optimize
                )
            except Exception:
                path_info = _opt_einsum_mod.contract_path(
                    *args, optimize="auto"
                )
            plan = _build_general_plan(subscripts, out_sub, list(path_info[0]))
        steps, perm = plan
        pool = list(arrays)
        for step in steps:
            (
                i,
                j,
                axes_a_batch,
                axes_a_contract,
                axes_a_rest,
                axes_b_batch,
                axes_b_contract,
                axes_b_rest,
            ) = step
            arr_a = pool[i]
            arr_b = pool[j]
            if not axes_a_batch:
                output_arr = np.tensordot(
                    arr_a, arr_b, axes=(axes_a_contract, axes_b_contract)
                )
            else:
                a_t = np.transpose(
                    arr_a, axes_a_batch + axes_a_contract + axes_a_rest
                )
                b_t = np.transpose(
                    arr_b, axes_b_batch + axes_b_contract + axes_b_rest
                )
                batch_shape = tuple(arr_a.shape[ax] for ax in axes_a_batch)
                rest_a_shape = tuple(arr_a.shape[ax] for ax in axes_a_rest)
                rest_b_shape = tuple(arr_b.shape[ax] for ax in axes_b_rest)
                batch_size = int(np.prod(batch_shape)) if batch_shape else 1
                contract_size = (
                    int(np.prod([arr_a.shape[ax] for ax in axes_a_contract]))
                    if axes_a_contract
                    else 1
                )
                rest_a_size = int(np.prod(rest_a_shape)) if rest_a_shape else 1
                rest_b_size = int(np.prod(rest_b_shape)) if rest_b_shape else 1
                a_m = a_t.reshape(batch_size, contract_size, rest_a_size)
                b_m = b_t.reshape(batch_size, contract_size, rest_b_size)
                output_arr = np.matmul(
                    a_m.transpose(0, 2, 1), b_m
                ).reshape(batch_shape + rest_a_shape + rest_b_shape)
            for idx in sorted((i, j), reverse=True):
                del pool[idx]
            pool.append(output_arr)
        output = pool[0]
        if perm:
            output = np.transpose(output, perm)
        return np.asarray(output, dtype=np.complex128)

    def to_dense(self, output_inds: Sequence[Hashable] | None = None) -> np.ndarray:
        """Alias for :meth:`contract` returning the dense array."""
        return self.contract(output_inds)

    def contraction_info(self, output_inds: Sequence[Hashable] | None = None):
        """Return ``(contraction_cost, contraction_path)`` via opt_einsum."""
        if _opt_einsum_mod is None or not self.tensors:
            return (0, [])
        output = list(self.open_indices if output_inds is None else output_inds)
        names = list(self.tensors.keys())
        arrays = [self.tensors[n] for n in names]
        all_inds: List[Hashable] = []
        for n in names:
            for ix in self.inds[n]:
                if ix not in all_inds:
                    all_inds.append(ix)
        try:
            if len(all_inds) <= len(_ALPHABET):
                lab = {ix: _ALPHABET[k] for k, ix in enumerate(all_inds)}
                expr = (
                    ",".join("".join(lab[ix] for ix in self.inds[n]) for n in names)
                    + "->"
                    + "".join(lab[ix] for ix in output)
                )
                path_info = _opt_einsum_mod.contract_path(
                    expr, *arrays, optimize="auto"
                )
            else:
                tensor_inds = tuple(self.inds[n] for n in names)
                subscripts, out_sub = _integer_topology(
                    tensor_inds, tuple(output)
                )
                args: List[Any] = []
                for arr, inds in zip(arrays, subscripts):
                    args.append(arr)
                    args.append(inds)
                args.append(out_sub)
                path_info = _opt_einsum_mod.contract_path(*args, optimize="auto")
            path, info = path_info
            cost = float(getattr(info, "largest_intermediate", 0.0))
            return (cost, list(path))
        except Exception:
            return (0, [])

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"TensorNetwork(num_tensors={len(self.tensors)}, "
            f"num_indices={len(self.all_indices)}, "
            f"open={len(self.open_indices)})"
        )


__all__ = ["TensorNetwork"]
