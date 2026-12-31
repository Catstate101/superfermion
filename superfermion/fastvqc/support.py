"""Exact local-support compilers and polynomial utilities for FastVQC.

This module contains the pair-history support solver (V7), the coherent
orthogonal-support solver with a reselected reference chart, and the formal
power-series helpers used by the connected-defect tail.  All routines depend
only on NumPy and the circuit primitives.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from itertools import combinations, product
from time import perf_counter

import numpy as np

from superfermion.fastvqc.circuit import (
    OPTIONS,
    _coerce_integer,
    build_tape,
    charge_weights,
    gate_angles,
    kernels,
)

__all__ = [
    "BridgeTree",
    "CellTape",
    "History",
    "LocalHistorySector",
    "ProductTree",
    "ReferenceZero",
    "ReselectingSupport",
    "SparseCellAdjoint",
    "SupportAdjoint",
    "commit_unscaled",
    "defect_patterns",
    "formal_exponential",
    "polynomial_adjoint",
    "polynomial_product",
    "product_overlaps",
    "product_partials",
    "propagate",
    "propagate_reverse",
]


def defect_patterns(bridges, deficit):
    """Enumerate bridge assignments with the required net transfer."""
    bridges = _coerce_integer(bridges, "bridges")
    deficit = _coerce_integer(deficit, "deficit")
    if bridges < 0 or deficit < 0:
        raise ValueError("Use non-negative bridge and deficit counts")
    for reversed_count in range(deficit // 2 + 1):
        stay_count = deficit - 2 * reversed_count
        for reversed_bridges in combinations(range(bridges), reversed_count):
            available = (i for i in range(bridges) if i not in reversed_bridges)
            for stay_bridges in combinations(available, stay_count):
                for stays in product(range(1, 5), repeat=stay_count):
                    yield dict(zip(stay_bridges, stays)) | dict.fromkeys(reversed_bridges, 5)


@dataclass
class CellTape:
    """A compiled cell schedule with a dense vector view for merging."""

    tape: object
    dimension: int

    def forward(self, weights):
        states = self.tape.forward(weights)
        vector = np.zeros(self.dimension, dtype=complex)
        vector[list(self.tape.final_basis)] = states[-1]
        return states, vector

    def backward(self, states, cotangent, arrays, gradient):
        self.tape.backward(states, cotangent[list(self.tape.final_basis)], arrays, gradient)


class ProductTree:
    """Products over intervals of baseline norms, with a division-free pullback."""

    def __init__(self, norms):
        self.length = 1 << (len(norms) - 1).bit_length()
        self.depth = self.length.bit_length()
        self.value = np.ones(2 * self.length)
        self.value[self.length : self.length + len(norms)] = norms
        for start in (1 << k for k in reversed(range(self.depth - 1))):
            self.value[start : 2 * start] = (
                self.value[2 * start : 4 * start : 2] * self.value[2 * start + 1 : 4 * start : 2]
            )
        self.adjoint = np.zeros_like(self.value)

    def cover(self, start, stop):
        """Vectorized disjoint segment covers for half-open intervals."""
        left, right = start + self.length, stop + self.length
        segments = []
        for _ in range(self.depth):
            a = np.where((left < right) & (left % 2 == 1), left, 0)
            left = left + (a != 0)
            b = np.where((left < right) & (right % 2 == 1), right - 1, 0)
            left, right = left // 2, (right - (b != 0)) // 2
            segments.extend((a, b))
        return segments

    def reverse(self, cells):
        for i in range(1, self.length):
            self.adjoint[2 * i] += self.adjoint[i] * self.value[2 * i + 1]
            self.adjoint[2 * i + 1] += self.adjoint[i] * self.value[2 * i]
        return self.adjoint[self.length : self.length + cells]


@dataclass
class LocalHistorySector:
    """Prepared cell assignments for one measured charge sector."""

    used: tuple
    selections: np.ndarray
    changed_cells: np.ndarray
    kinds: np.ndarray


def product_overlaps(vectors, selections, changed_cells, alpha, sector_weight, block_size):
    """Evaluate the Hermitian history merge using only modified cells for each pair."""
    cell_count, history_count = selections.shape
    totals = np.zeros(history_count, dtype=complex)
    gram = [rows.conj() @ rows.T for rows in vectors]
    lengths = np.asarray([len(g) for g in gram], dtype=np.intp)
    offsets = np.r_[0, np.cumsum(lengths**2)]
    gram_flat = np.concatenate([g.ravel() for g in gram] + [np.ones(1, dtype=complex)])
    gram_adjoint = np.zeros_like(gram_flat)
    tree = ProductTree([g[0, 0].real for g in gram])
    for start in range(0, history_count**2, block_size):
        pair = np.arange(start, min(start + block_size, history_count**2), dtype=np.intp)
        i, j = pair // history_count, pair % history_count
        changed = np.hstack((changed_cells[i], changed_cells[j]))
        changed.sort(axis=1)
        if changed.shape[1]:
            duplicated = changed[:, 1:] == changed[:, :-1]
            changed[:, 1:][duplicated] = cell_count
            changed.sort(axis=1)

        # Positive identifiers refer to tree nodes. Negative identifiers refer to Gram entries.
        features = []
        lower = np.zeros(len(pair), dtype=np.intp)
        for column in changed.T:
            upper = column
            if not np.any(upper < cell_count):
                break
            features.extend(tree.cover(lower, upper))
            cell = np.minimum(upper, cell_count - 1)
            position = offsets[cell] + lengths[cell] * selections[cell, i] + selections[cell, j]
            features.append(np.where(upper < cell_count, -position - 1, 0))
            lower = np.minimum(upper + 1, cell_count)
        features.extend(tree.cover(lower, np.full(len(pair), cell_count, dtype=np.intp)))
        feature_ids = np.stack(features, axis=0)
        exceptional = feature_ids < 0
        tree_ids = np.maximum(feature_ids, 0)
        gram_ids = np.where(exceptional, -feature_ids - 1, offsets[-1])
        factor = tree.value[tree_ids] * gram_flat[gram_ids]
        forward = np.vstack((np.ones((1, len(pair)), complex), np.cumprod(factor, axis=0)))
        np.add.at(totals, i, forward[-1] * alpha[j])

        alpha_pair = sector_weight * alpha[i].conj() * alpha[j]
        suffix = np.ones(len(pair), dtype=complex)
        for k in reversed(range(len(features))):
            coefficient = alpha_pair * forward[k] * suffix
            ex = exceptional[k]
            np.add.at(gram_adjoint, gram_ids[k, ex], coefficient[ex])
            active = tree_ids[k] > 0
            np.add.at(tree.adjoint, tree_ids[k, active], coefficient[active].real)
            suffix *= factor[k]
    baseline_adjoint = tree.reverse(cell_count)
    derivatives = []
    for c, rows in enumerate(vectors):
        matrix = gram_adjoint[offsets[c] : offsets[c + 1]].reshape(len(rows), len(rows))
        matrix[0, 0] += baseline_adjoint[c]
        derivatives.append(matrix @ rows)
    return float(np.vdot(alpha, totals).real), totals, derivatives


class SparseCellAdjoint:
    """Sparse-exception coherent merge with optional inter-cell couplers on either side."""

    def __init__(self, circuit, cells, lower, upper, block_size=512):
        lower = _coerce_integer(lower, "lower")
        upper = _coerce_integer(upper, "upper")
        block_size = _coerce_integer(block_size, "block_size")
        if lower > upper or block_size <= 0:
            raise ValueError("Use an ordered charge interval and a positive pair block size")
        cells = [
            tuple(_coerce_integer(site, "site") for site in cell) for cell in cells
        ]
        if sorted(q for cell in cells for q in cell) != list(range(circuit.width)):
            raise ValueError("Cells must partition the sites")
        if any(not cell or min(cell) < circuit.cut <= max(cell) for cell in cells):
            raise ValueError("Each cell must be wholly on one side of the cut")

        self.charges = tuple(range(lower, upper + 1))
        self.gates = len(circuit.edges)
        self.block_size = block_size
        self.widths = [len(cell) for cell in cells]
        self.tapes = [{} for _ in cells]
        self.sectors = {}
        templates = [[] for _ in cells]
        location = {q: (c, i) for c, cell in enumerate(cells) for i, q in enumerate(cell)}
        incidence, cross, couplers, cut_gates = [], [], [], []
        for gate, (a, b) in enumerate(circuit.edges):
            ca, la = location[a]
            cb, lb = location[b]
            if ca == cb:
                templates[ca].append((gate, (la, lb), None))
                continue
            branch = len(incidence)
            cut_gates.append(gate)
            incidence.append((ca, cb))
            (cross if a < circuit.cut <= b else couplers).append(branch)
            templates[ca].append((gate, None, (branch, la, 0)))
            templates[cb].append((gate, None, (branch, lb, 1)))

        self.cut_gates = np.asarray(cut_gates, dtype=np.intp)
        self.couplers = len(couplers)
        self.bridges = len(cross)
        self.max_changed_cells = 0
        initial = [
            sum(((circuit.initial >> q) & 1) << j for j, q in enumerate(cell)) for cell in cells
        ]

        def cell_tape(c, key):
            if key not in self.tapes[c]:
                pin_overrides = dict(key)
                instructions = []
                for gate, edge, pin in templates[c]:
                    if pin is not None:
                        branch, site, side = pin
                        option = OPTIONS[0]
                        before, after = pin_overrides.get(
                            branch, (option[side], option[side + 2])
                        )
                        pin = (site, before, after)
                    instructions.append((gate, edge, pin))
                tape = build_tape(initial[c], instructions)
                self.tapes[c][key] = None if tape is None else CellTape(tape, 1 << self.widths[c])
            return self.tapes[c][key]

        for c in range(len(cells)):
            cell_tape(c, ())
        for charge in self.charges:
            deficit = len(cross) - (charge - circuit.initial_right)
            if not 0 <= deficit <= 2 * len(cross):
                continue
            used = [{(): 0} for _ in cells]
            assignments, kinds, exceptions = [], [], []
            for pattern in defect_patterns(len(cross), deficit):
                bridge_choices = {cross[i]: value for i, value in pattern.items()}
                for choices in product(range(6), repeat=len(couplers)):
                    options = bridge_choices | dict(zip(couplers, choices))
                    changed = {}
                    for branch, value in sorted(options.items()):
                        for side, cell in enumerate(incidence[branch]):
                            digits, default = OPTIONS[value], OPTIONS[0]
                            pin = (digits[side], digits[side + 2])
                            if pin != (default[side], default[side + 2]):
                                changed.setdefault(cell, []).append((branch, pin))
                    keys = {c: tuple(items) for c, items in changed.items()}
                    if not all(
                        cell_tape(c, keys.get(c, ())) is not None for c in range(len(cells))
                    ):
                        continue
                    kinds.append(
                        [OPTIONS[options.get(i, 0)][5] for i in range(len(incidence))]
                    )
                    assignments.append(
                        [(c, used[c].setdefault(key, len(used[c]))) for c, key in keys.items()]
                    )
                    exceptions.append(sorted(changed))
            if not assignments:
                continue
            largest = max(map(len, exceptions))
            self.max_changed_cells = max(largest, self.max_changed_cells)
            modified = np.full((len(assignments), largest), len(cells), dtype=np.int32)
            selection = np.zeros((len(cells), len(assignments)), dtype=np.intp)
            for history, mapping in enumerate(assignments):
                modified[history, : len(mapping)] = exceptions[history]
                for cell, idx in mapping:
                    selection[cell, history] = idx
            self.sectors[charge] = LocalHistorySector(
                tuple(tuple(item) for item in used),
                selection,
                modified,
                np.asarray(kinds, dtype=np.intp),
            )

    @property
    def histories(self):
        """Number of pair histories retained for each charge sector."""
        return {q: len(sector.kinds) for q, sector in self.sectors.items()}

    def evaluate(self, angles, weights, profile=False):
        angles = gate_angles(angles, self.gates)
        weights = charge_weights(weights, len(self.charges))
        results = np.zeros(len(weights))
        gradient = np.zeros_like(angles)
        arrays = kernels(angles)
        times = {"local_forward": 0.0, "coherent_merge": 0.0, "local_reverse": 0.0}
        states = [{} for _ in self.tapes]
        antistates = [{} for _ in self.tapes]
        for k, (q, weight) in enumerate(zip(self.charges, weights)):
            sector = self.sectors.get(q)
            if sector is None:
                continue
            start = perf_counter() if profile else 0.0
            vectors = []
            for cell, keys in enumerate(sector.used):
                for key in keys:
                    if key not in states[cell]:
                        tape = self.tapes[cell][key]
                        states[cell][key] = (
                            (None, np.zeros(1 << self.widths[cell], complex))
                            if tape is None
                            else tape.forward(arrays[0])
                        )
                vectors.append(np.stack([states[cell][key][1] for key in keys]))
            if profile:
                times["local_forward"] += perf_counter() - start
                start = perf_counter()
            factors = arrays[0][self.cut_gates[None, :], sector.kinds]
            alpha = np.prod(factors, axis=1)
            p, adj_alpha, derivatives = product_overlaps(
                vectors, sector.selections, sector.changed_cells, alpha, weight, self.block_size
            )
            results[k] = p
            if len(self.cut_gates):
                ones = np.ones((len(alpha), 1), dtype=complex)
                product_except = (
                    np.cumprod(np.c_[ones, factors[:, :-1]], axis=1)
                    * np.cumprod(np.c_[ones, factors[:, :0:-1]], axis=1)[:, ::-1]
                )
                for t in (0, 1):
                    dg = arrays[t + 1][self.cut_gates[None, :], sector.kinds]
                    gradient[self.cut_gates, t] += (
                        2 * weight * (adj_alpha.conj() @ (product_except * dg)).real
                    )
            for cell, (keys, rows) in enumerate(zip(sector.used, derivatives)):
                for key, row in zip(keys, rows):
                    if key in antistates[cell]:
                        antistates[cell][key] += row
                    else:
                        antistates[cell][key] = row.copy()
            if profile:
                times["coherent_merge"] += perf_counter() - start
        start = perf_counter() if profile else 0.0
        for cell, cell_states in enumerate(antistates):
            for key, row in cell_states.items():
                tape = self.tapes[cell][key]
                if tape is not None:
                    tape.backward(states[cell][key][0], row, arrays, gradient)
        if profile:
            times["local_reverse"] = perf_counter() - start
            self.last_profile = times
        return results, gradient


class ReferenceZero(RuntimeError):  # noqa: N818 - name preserved from FastVQC V9
    """Raised when a chosen all-forward reference amplitude vanishes."""


def product_partials(factors):
    """Return the full product and all product-with-one-factor-omitted values."""
    prefix = np.empty(len(factors) + 1, dtype=factors.dtype)
    prefix[0] = 1
    np.cumprod(factors, out=prefix[1:])
    suffix = np.r_[np.ones(1, dtype=factors.dtype), np.cumprod(factors[:0:-1])]
    return prefix[-1], prefix[:-1] * suffix[::-1]


class BridgeTree:
    """One log-scaled complex product tree and its accumulated adjoint."""

    def __init__(self, weights):
        self.count = len(weights)
        self.length = 1 << max(0, (len(weights) - 1).bit_length())
        self.values = np.ones(2 * self.length, dtype=weights.dtype)
        self.values[self.length : self.length + len(weights)] = weights[:, 2]
        for n in range(self.length - 1, 0, -1):
            self.values[n] = self.values[2 * n] * self.values[2 * n + 1]
        self.adjoint = np.zeros_like(self.values)
        self.weights = weights
        self.weight_adjoint = np.zeros_like(weights)

    def cover(self, lo, hi):
        lo, hi = lo + self.length, hi + self.length
        nodes = []
        while lo < hi:
            if lo & 1:
                nodes.append(lo)
                lo += 1
            if hi & 1:
                hi -= 1
                nodes.append(hi)
            lo, hi = lo // 2, hi // 2
        return nodes

    def prepare(self, exceptions):
        factors, labels = [], []
        previous = 0
        for gate, kind in (*exceptions, (len(self.weights), 0)):
            for node in self.cover(previous, gate):
                factors.append(self.values[node])
                labels.append((node, -1))
            if gate < len(self.weights):
                factors.append(self.weights[gate, kind])
                labels.append((gate, kind))
            previous = gate + 1
        value, partials = product_partials(np.asarray(factors, dtype=self.values.dtype))
        return value, partials, labels

    def accumulate(self, prepared, cotangent):
        _, partials, labels = prepared
        for (idx, kind), value in zip(labels, cotangent * partials.conj()):
            if kind < 0:
                self.adjoint[idx] += value
            else:
                self.weight_adjoint[idx, kind] += value

    def reverse(self):
        for n in range(1, self.length):
            a, b = 2 * n, 2 * n + 1
            self.adjoint[a] += self.adjoint[n] * self.values[b].conj()
            self.adjoint[b] += self.adjoint[n] * self.values[a].conj()
        self.weight_adjoint[:, 2] += self.adjoint[self.length : self.length + self.count]
        return self.weight_adjoint


@dataclass(frozen=True)
class History:
    """One changed-cell support plus exceptional bridge kernels."""

    cells: tuple
    bridges: tuple


def propagate(tape, coefficients, dimension):
    """Run a compiled tape and scatter its final basis into a dense cell vector."""
    states = [np.ones(1, dtype=coefficients.dtype)]
    for g, m in tape.maps:
        state = np.zeros(m.output_size, dtype=coefficients.dtype)
        np.add.at(state, m.row, coefficients[g, m.kind] * states[-1][m.col])
        states.append(state)
    result = np.zeros(dimension, dtype=coefficients.dtype)
    result[list(tape.final_basis)] = states[-1]
    return states, result


def propagate_reverse(tape, states, cotangent, arrays, gradient):
    """Reverse-mode pullback through one compiled tape."""
    u, dx, dz = arrays
    bar = cotangent[list(tape.final_basis)]
    for i in reversed(range(len(tape.maps))):
        g, m = tape.maps[i]
        terms = bar[m.row].conj() * states[i][m.col]
        gradient[g, 0] += 2 * np.dot(terms, dx[g, m.kind]).real
        gradient[g, 1] += 2 * np.dot(terms, dz[g, m.kind]).real
        old = np.zeros(m.input_size, dtype=bar.dtype)
        np.add.at(old, m.col, u[g, m.kind].conj() * bar[m.row])
        bar = old


class SupportAdjoint:
    """Coherently sum each orthogonal changed-cell support, without history pairs."""

    def __init__(self, circuit, cells, lower, upper):
        lower = _coerce_integer(lower, "lower")
        upper = _coerce_integer(upper, "upper")
        if lower > upper:
            raise ValueError("Use an ordered charge window")
        cells = tuple(tuple(_coerce_integer(site, "site") for site in cell) for cell in cells)
        if any(not cell or min(cell) < circuit.cut <= max(cell) for cell in cells):
            raise ValueError("Every cell belongs to one side")
        if sorted(q for cell in cells for q in cell) != list(range(circuit.width)):
            raise ValueError("Cells must partition the circuit")
        self.charges = tuple(range(lower, upper + 1))
        self.geometry = (circuit, cells, lower, upper)
        self.fallback = None
        self.gates = len(circuit.edges)
        self.dimensions = tuple(1 << len(cell) for cell in cells)
        self.last_route = None
        self.last_precision = None

        location = {q: (c, k) for c, cell in enumerate(cells) for k, q in enumerate(cell)}
        templates = [[] for _ in cells]
        incidence, cross, couplers, crossing_indices = [], [], [], []
        for g, (a, b) in enumerate(circuit.edges):
            ca, i = location[a]
            cb, j = location[b]
            if ca == cb:
                templates[ca].append((g, (i, j), None))
                continue
            k = len(incidence)
            (cross if a < circuit.cut <= b else couplers).append(k)
            crossing_indices.append(g)
            incidence.append((ca, cb))
            templates[ca].append((g, None, (k, i, 0)))
            templates[cb].append((g, None, (k, j, 1)))
        self.couplers = len(couplers)
        self.cross = len(cross)
        self.cuts = np.asarray(crossing_indices, dtype=np.intp)

        initial = [
            sum(((circuit.initial >> q) & 1) << j for j, q in enumerate(cell)) for cell in cells
        ]
        attempted = [{} for _ in cells]

        def local(c, key):
            saved = attempted[c]
            if key not in saved:
                instructions = []
                overrides = dict(key)
                for gate, edge, pin in templates[c]:
                    if pin is not None:
                        idx, site, side = pin
                        default = OPTIONS[0]
                        before, after = overrides.get(idx, (default[side], default[side + 2]))
                        pin = (site, before, after)
                    instructions.append((gate, edge, pin))
                saved[key] = build_tape(initial[c], instructions)
            return saved[key]

        # A rejected default rules out any history that leaves that cell unchanged.
        invalid = {c for c in range(len(cells)) if local(c, ()) is None}
        live = [{} for _ in cells]
        accepted = {}
        for charge in self.charges:
            deficit = len(cross) - (charge - circuit.initial_right)
            if not 0 <= deficit <= 2 * len(cross):
                continue
            histories = []
            for pattern in defect_patterns(len(cross), deficit):
                crossing = {cross[k]: value for k, value in pattern.items()}
                for same_side in product(range(6), repeat=len(couplers)):
                    options = crossing | dict(zip(couplers, same_side))
                    changed = {}
                    for idx, value in sorted(options.items()):
                        if value == 0:
                            continue
                        option, default = OPTIONS[value], OPTIONS[0]
                        for side, c in enumerate(incidence[idx]):
                            pair = (option[side], option[side + 2])
                            if pair != (default[side], default[side + 2]):
                                changed.setdefault(c, []).append((idx, pair))
                    if not invalid.issubset(changed):
                        continue
                    keys = tuple((c, tuple(k)) for c, k in sorted(changed.items()))
                    if any(local(c, key) is None for c, key in keys):
                        continue
                    for c, key in keys:
                        live[c][key] = attempted[c][key]
                    histories.append(
                        History(
                            keys,
                            tuple(
                                (idx, OPTIONS[o][5])
                                for idx, o in sorted(options.items())
                                if OPTIONS[o][5] != 2
                            ),
                        )
                    )
            if histories:
                accepted[charge] = histories

        defaults_rebased = {}
        self.default_keys = [() for _ in cells]
        if accepted:
            total = sum(map(len, accepted.values()))
            changed_counts = np.zeros(len(cells), dtype=np.intp)
            for histories in accepted.values():
                for h in histories:
                    for c, _ in h.cells:
                        changed_counts[c] += 1
            for c in range(len(cells)):
                if changed_counts[c] < total:
                    live[c][()] = attempted[c][()]
                else:
                    # All feasible histories differ here. Use a participating vector.
                    self.default_keys[c] = next(iter(live[c]))
                    defaults_rebased[c] = ()
        self.histories = {}
        for q, histories in accepted.items():
            result = []
            for h in histories:
                changes = defaults_rebased | dict(h.cells)
                result.append(
                    History(
                        tuple(
                            sorted((c, k) for c, k in changes.items() if k != self.default_keys[c])
                        ),
                        h.bridges,
                    )
                )
            self.histories[q] = result
        self.tapes = live
        self.excluded_tapes = sum(t is not None for c in attempted for t in c.values()) - sum(
            len(c) for c in live
        )
        self.infeasible_schedules = sum(t is None for c in attempted for t in c.values())
        self.stored_assignments = sum(
            len(h.cells) + len(h.bridges) for group in self.histories.values() for h in group
        )
        self.max_exceptions = max(
            (len(h.cells) for group in self.histories.values() for h in group), default=0
        )

    def scaled(self, angles, weights, precision="double", diagnostics=False):
        """Evaluate a weighted charge sum and its gradient in a scaled chart.

        Returns ``(probabilities, gradients, log_scale)`` where probabilities
        are stored up to the common positive factor ``exp(log_scale)``.
        """
        if precision not in ("double", "extended"):
            raise ValueError("Use double or extended precision")
        dtype = np.float64 if precision == "double" else np.longdouble
        angles = gate_angles(angles, self.gates).astype(dtype)
        weights = charge_weights(weights, len(self.charges)).astype(dtype)
        arrays = kernels(angles)
        p = np.zeros(len(weights), dtype=dtype)
        gradient = np.zeros_like(angles)
        if diagnostics:
            self.last_condition = np.ones(len(weights), dtype=dtype)
        if not self.histories:
            return p, gradient, dtype(0)
        outputs = [
            {key: propagate(t, arrays[0], dim) for key, t in cell.items()}
            for dim, cell in zip(self.dimensions, self.tapes)
        ]
        scale, anchor, scalar, perpendicular = [], [], [], []
        for c, vectors in enumerate(outputs):
            default = vectors[self.default_keys[c]][1]
            maximum = np.max(np.abs(default))
            if maximum == 0:
                raise ReferenceZero("The selected reference is zero at these parameters")
            norm = maximum * np.linalg.norm(default / maximum)
            u = default / norm
            scale.append(norm)
            anchor.append(u)
            projected = {
                key: np.vdot(u, value[1] / norm)
                for key, value in vectors.items()
                if key != self.default_keys[c]
            }
            scalar.append(projected)
            perpendicular.append(
                {key: vectors[key][1] / norm - u * a for key, a in projected.items()}
            )

        cut_weights = arrays[0][self.cuts]
        cut_scale = np.abs(cut_weights[:, 2])
        cut_scale = np.where(cut_scale == 0, 1.0, cut_scale)
        tree = BridgeTree(cut_weights / cut_scale[:, None])
        log_scale = 2 * (np.sum(np.log(np.asarray(scale))) + np.sum(np.log(cut_scale)))
        a_bars = [dict.fromkeys(a, 0j) for a in scalar]
        z_bars = [{k: np.zeros_like(v) for k, v in group.items()} for group in perpendicular]
        default_bars = np.zeros(len(scale), dtype=dtype)
        all_defaults = dtype(0)
        self.last_expansion_terms = 0

        def expansion(h, cut_value):
            for mask in range(1 << len(h.cells)):
                active, inactive, vec, vals = [], [], [], [cut_value]
                tensor = np.ones(1, dtype=arrays[0].dtype)
                for k, (c, key) in enumerate(h.cells):
                    if mask >> k & 1:
                        active.append((c, key))
                        value = perpendicular[c][key]
                        tensor = np.kron(tensor, value)
                        vec.append(value)
                    else:
                        inactive.append((c, key))
                        vals.append(scalar[c][key])
                factor, partials = product_partials(np.asarray(vals, dtype=arrays[0].dtype))
                yield (
                    tuple(c for c, _ in active),
                    active,
                    inactive,
                    vec,
                    tensor,
                    factor,
                    partials,
                )

        for j, (charge, weight) in enumerate(zip(self.charges, weights)):
            histories = self.histories.get(charge, ())
            ready = [tree.prepare(h.bridges) for h in histories]
            blocks = {}
            correction = {}
            term_norm_sum = dtype(0)
            for h, coefficient in zip(histories, ready):
                for support, _, _, _, tensor, factor, _ in expansion(h, coefficient[0]):
                    self.last_expansion_terms += 1
                    if support not in blocks:
                        blocks[support] = np.zeros_like(tensor)
                        correction[support] = np.zeros_like(tensor)
                    term = factor * tensor
                    if diagnostics:
                        term_norm_sum += np.linalg.norm(term)
                    delta = term - correction[support]
                    total = blocks[support] + delta
                    correction[support] = (total - blocks[support]) - delta
                    blocks[support] = total
            p[j] = sum(np.vdot(value, value).real for value in blocks.values())
            if diagnostics and term_norm_sum:
                self.last_condition[j] = (
                    term_norm_sum / np.sqrt(p[j]) if p[j] else np.inf
                )
            if weight == 0:
                continue
            for h, coefficient in zip(histories, ready):
                alpha_bar = 0j
                background = dtype(0)
                for support, active, inactive, vec, tensor, factor, partials in expansion(
                    h, coefficient[0]
                ):
                    target = weight * blocks[support]
                    fbar = np.vdot(tensor, target)
                    alpha_bar += fbar * partials[0].conj()
                    background += (fbar.conj() * factor).real
                    for n, (c, key) in enumerate(inactive, 1):
                        a_bars[c][key] += fbar * partials[n].conj()
                    for n, (c, key) in enumerate(active):
                        left = np.ones(1, dtype=tensor.dtype)
                        right = left.copy()
                        for item in vec[:n]:
                            left = np.kron(left, item)
                        for item in vec[n + 1 :]:
                            right = np.kron(right, item)
                        packed = target.reshape(len(left), len(vec[n]), len(right))
                        z_bars[c][key] += factor.conj() * np.einsum(
                            "a,amb,b->m", left.conj(), packed, right.conj(), optimize=False
                        )
                all_defaults += background
                for c, _ in h.cells:
                    default_bars[c] -= background
                tree.accumulate(coefficient, alpha_bar)

        bridge_bars = tree.reverse()
        for t, delta in enumerate(arrays[1:]):
            gradient[self.cuts, t] += 2 * np.sum(
                (bridge_bars.conj() * delta[self.cuts] / cut_scale[:, None]).real, axis=1
            )
        for c, (u, norm) in enumerate(zip(anchor, scale)):
            ubar = np.zeros_like(u)
            for key, abar in a_bars[c].items():
                zbar = z_bars[c][key]
                a = scalar[c][key]
                v = outputs[c][key][1] / norm
                effective = abar - np.vdot(u, zbar)
                ubar += v * effective.conj() - zbar * a.conj()
                vbar = zbar + u * effective
                propagate_reverse(
                    self.tapes[c][key], outputs[c][key][0], vbar / norm, arrays, gradient
                )
            default_bar = u * (all_defaults + default_bars[c])
            default_bar += ubar - u * np.vdot(u, ubar).real
            key = self.default_keys[c]
            propagate_reverse(
                self.tapes[c][key], outputs[c][key][0], default_bar / norm, arrays, gradient
            )
        return p, gradient, log_scale

    def evaluate(self, angles, weights, precision="double"):
        """Evaluate weighted charge probabilities and gradients.

        Falls back to pair-history merges when the selected reference vanishes.
        """
        try:
            p, g, log_scale = self.scaled(angles, weights, precision)
        except ReferenceZero:
            if self.fallback is None:
                self.fallback = SparseCellAdjoint(*self.geometry)
            self.last_route = "pair fallback"
            return self.fallback.evaluate(angles, weights)
        self.last_route = "orthogonal supports"

        def unscale(values):
            result = np.zeros_like(values)
            keep = values != 0
            result[keep] = np.sign(values[keep]) * np.exp(
                log_scale + np.log(np.abs(values[keep]))
            )
            return result

        return unscale(p), unscale(g)

    def log_probability_gradient(self, angles, charge, precision="double"):
        """Return ``(log p(charge), grad log p(charge))`` for one charge sector."""
        charge = _coerce_integer(charge, "charge")
        try:
            idx = self.charges.index(charge)
        except ValueError:
            raise ValueError("Requested charge lies outside the window") from None
        if precision not in ("auto", "double", "extended"):
            raise ValueError("Use double or extended precision")
        w = np.zeros(len(self.charges))
        w[idx] = 1.0
        try:
            if precision == "auto":
                p, g, scale = self.scaled(angles, w, "double", diagnostics=True)
                self.last_precision = "double"
                if self.last_condition[idx] * np.finfo(float).eps > 1e-9:
                    p, g, scale = self.scaled(angles, w, "extended", diagnostics=True)
                    self.last_precision = "extended"
            else:
                p, g, scale = self.scaled(angles, w, precision)
                self.last_precision = precision
        except ReferenceZero:
            fallback_precision = "extended" if precision == "auto" else precision
            self.last_precision = fallback_precision
            probabilities, gradient = self.evaluate(angles, w, fallback_precision)
            probability = probabilities[idx]
            if probability <= 0:
                raise ValueError(
                    "A positive probability is needed for the log derivative"
                ) from None
            return np.log(probability), gradient / probability
        if p[idx] <= 0:
            raise ValueError("A positive probability is needed for the log derivative")
        return scale + np.log(p[idx]), g / p[idx]


def polynomial_product(a, b):
    """Truncated product along the last axis, vectorized across independent rows."""
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim < 1 or b.ndim < 1:
        raise ValueError("Polynomials need a coefficient axis")
    if a.shape[-1] != b.shape[-1]:
        raise ValueError("Polynomials must have the same number of coefficients")
    try:
        np.broadcast_shapes(a.shape[:-1], b.shape[:-1])
    except ValueError:
        raise ValueError("Polynomial batch shapes do not broadcast") from None
    d = a.shape[-1]
    output = np.zeros_like(a + b)
    for j in range(d):
        output[..., j:] += a[..., j : j + 1] * b[..., : d - j]
    return output


def formal_exponential(log_series):
    """Coefficients of ``exp(sum_{j>=1} l_j z^j)`` truncated to ``len(log_series)``.

    The constant term ``log_series[0]`` is required to be zero and is not read.
    """
    series = np.asarray(log_series)
    if series.ndim != 1:
        raise ValueError("Use a one-dimensional log-series")
    dtype = series.dtype if np.issubdtype(series.dtype, np.inexact) else np.float64
    p = np.zeros(len(series), dtype=dtype)
    if len(series) == 0:
        return p
    p[0] = 1.0
    powers = np.arange(len(series)) * series
    for k in range(1, len(series)):
        p[k] = np.dot(powers[1 : k + 1], p[k - 1 :: -1]) / k
    return p


def polynomial_adjoint(weights, value):
    """Transpose of :func:`polynomial_product` in its last argument."""
    weights, value = np.asarray(weights), np.asarray(value)
    if weights.ndim < 1 or value.ndim < 1:
        raise ValueError("Polynomials need a coefficient axis")
    if weights.shape[-1] != value.shape[-1]:
        raise ValueError("Polynomials must have the same number of coefficients")
    try:
        batch = np.broadcast_shapes(weights.shape[:-1], value.shape[:-1])
    except ValueError:
        raise ValueError("Polynomial batch shapes do not broadcast") from None
    size = weights.shape[-1]
    if size == 0:
        return np.zeros(batch + (0,), dtype=np.result_type(weights, value))
    return np.stack(
        [
            np.sum(weights[..., j:] * value[..., : size - j], axis=-1)
            for j in range(size)
        ],
        axis=-1,
    )


def commit_unscaled(values, log_scale):
    """Multiply a scaled array by ``exp(log_scale)`` without overflowing early."""
    values = np.asarray(values)
    dtype = values.dtype if np.issubdtype(values.dtype, np.inexact) else np.float64
    result = np.zeros(values.shape, dtype=dtype)
    keep = values != 0
    result[keep] = np.sign(values[keep]) * np.exp(
        log_scale + np.log(np.abs(values[keep]))
    )
    return result


class ReselectingSupport(SupportAdjoint):
    """Rebase a singular support chart on a participating nonzero product vector."""

    def evaluate(self, angles, weights, precision="double"):
        try:
            p, g, scale = self.scaled(angles, weights, precision)
            self.last_route = "orthogonal supports"
            return commit_unscaled(p, scale), commit_unscaled(g, scale)
        except ReferenceZero:
            pass
        dtype = np.longdouble if precision == "extended" else np.float64
        a = gate_angles(angles, self.gates).astype(dtype)
        arrays = kernels(a)
        zero = [
            {
                key
                for key, tape in choices.items()
                if not np.any(propagate(tape, arrays[0], dim)[1])
            }
            for dim, choices in zip(self.dimensions, self.tapes, strict=True)
        ]
        singular = {c for c, default in enumerate(self.default_keys) if default in zero[c]}
        for group in self.histories.values():
            for history in group:
                changed = dict(history.cells)
                if singular <= changed.keys() and all(
                    key not in zero[c] for c, key in changed.items()
                ):
                    view = copy(self)
                    view.default_keys = self.default_keys.copy()
                    for c, key in changed.items():
                        view.default_keys[c] = key
                    old_defaults = {c: self.default_keys[c] for c in changed}
                    view.histories = {}
                    for q, histories in self.histories.items():
                        rebased = []
                        for h in histories:
                            changes = old_defaults | dict(h.cells)
                            exceptions = tuple(
                                sorted(
                                    (c, key)
                                    for c, key in changes.items()
                                    if key != view.default_keys[c]
                                )
                            )
                            rebased.append(History(exceptions, h.bridges))
                        view.histories[q] = rebased
                    self.last_rebased_exceptions = max(
                        len(h.cells)
                        for histories in view.histories.values()
                        for h in histories
                    )
                    p, g, scale = view.scaled(angles, weights, precision)
                    self.last_route = "reselected support reference"
                    return commit_unscaled(p, scale), commit_unscaled(g, scale)
        self.last_route = "all product vectors vanish"
        return np.zeros(len(self.charges), dtype=dtype), np.zeros_like(a)
