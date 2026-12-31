"""Matched sparse-window baseline for FastVQC validation.

The routines here implement a charge-flow support certificate and a single
sparse window pass.  They are exact independent baselines used for tests and
benchmarks; SciPy is imported lazily only when a flow certificate is built.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from superfermion.fastvqc.circuit import (
    _coerce_integer,
    build_tape,
    charge_weights,
    gate_angles,
    kernels,
    permitted_options,
    wire_filter,
)

__all__ = [
    "ChargeFlow",
    "JointSparseWindow",
    "PreparedWindow",
    "WindowFlow",
    "prepare_window",
    "suffix_changes",
    "window_inputs",
]


def _scipy_modules():
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components, maximum_flow
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise ImportError(
            "FastVQC flow certificates require SciPy; install superfermion with "
            "its algorithm dependencies or pip install scipy"
        ) from exc
    return csr_matrix, connected_components, maximum_flow


class ChargeFlow:
    """Unit wire arcs and two capacity-constrained region collectors."""

    def __init__(self, circuit):
        self.circuit = circuit
        self.edges = []
        self.wire_edges = []
        self.size = 4  # source, left collector, right collector, sink

        def wire():
            u = self.size
            self.size += 2
            self.wire_edges.append((u, u + 1))
            self.edges.append((u, u + 1, 1))
            return u

        active = [wire() for _ in range(circuit.width)]
        for q, u in enumerate(active):
            if circuit.initial >> q & 1:
                self.edges.append((0, u, 1))
        self.gate_wires = []
        for a, b in circuit.edges:
            x, y = active[a], active[b]
            u, v = wire(), wire()
            self.edges.extend((src + 1, dst, 1) for src in (x, y) for dst in (u, v))
            self.gate_wires.append((x, y, u, v))
            active[a], active[b] = u, v
        self.edges.extend(
            (u + 1, 1 + (q >= circuit.cut), 1) for q, u in enumerate(active)
        )

    def fixed_wires(self, right_charge):
        """Return wire values forced by a feasible flow of ``right_charge``."""
        right_charge = _coerce_integer(right_charge, "right_charge")
        csr_matrix, connected_components, maximum_flow = _scipy_modules()
        n = self.circuit.initial.bit_count()
        if not 0 <= right_charge <= n:
            return None
        edges = self.edges + [(1, 3, n - right_charge), (2, 3, right_charge)]
        rows, cols, capacities = zip(*edges)
        graph = csr_matrix((capacities, (rows, cols)), shape=(self.size, self.size))
        solved = maximum_flow(graph, 0, 3)
        if solved.flow_value != n:
            return None
        matrix = solved.flow.tocoo()
        flow = {(u, v): int(f) for u, v, f in zip(matrix.row, matrix.col, matrix.data)}

        # Any difference between feasible flows of value n is a circulation.
        # Only wire arcs are classified. Their unit capacity gives one residual direction.
        residual = []
        for u, v, cap in edges:
            amount = flow.get((u, v), 0)
            if amount < cap:
                residual.append((u, v))
            if amount:
                residual.append((v, u))
        a, b = zip(*residual) if residual else ([], [])
        adjacency = csr_matrix(
            (np.ones(len(a), dtype=np.int8), (a, b)), shape=(self.size, self.size)
        )
        _, components = connected_components(
            adjacency, directed=True, connection="strong"
        )
        return {
            u: flow.get((u, v), 0)
            for u, v in self.wire_edges
            if components[u] != components[v]
        }


class WindowFlow(ChargeFlow):
    """Lower-bounded circulation for a band of final regional occupations."""

    def window_certificate(self, lower, upper, certify=True, pins=None):
        lower = _coerce_integer(lower, "lower")
        upper = _coerce_integer(upper, "upper")
        csr_matrix, connected_components, maximum_flow = _scipy_modules()
        total = self.circuit.initial.bit_count()
        low = max(lower, 0, total - self.circuit.cut)
        high = min(upper, total, self.circuit.width - self.circuit.cut)
        if low > high:
            return None

        if pins:
            bounds = [
                (u, v, pins[u], pins[u]) if v == u + 1 and u in pins else (u, v, 0, cap)
                for u, v, cap in self.edges
            ]
        else:
            bounds = [(u, v, 0, cap) for u, v, cap in self.edges]
        bounds += [(1, 3, total - high, total - low), (2, 3, low, high)]
        balance = np.zeros(self.size, dtype=np.int64)
        # A fixed return arc from sink to source carries the initial particle count.
        balance[0], balance[3] = total, -total
        arcs = []
        for u, v, floor, capacity in bounds:
            balance[u] -= floor
            balance[v] += floor
            if floor < capacity:
                arcs.append((u, v, capacity - floor))

        source, sink = self.size, self.size + 1
        for node, amount in enumerate(balance):
            if amount > 0:
                arcs.append((source, node, amount))
            elif amount < 0:
                arcs.append((node, sink, -amount))
        demand = sum(balance[balance > 0])
        solution = {}
        if demand:
            row, col, cap = zip(*arcs)
            capacity = csr_matrix((cap, (row, col)), shape=(self.size + 2, self.size + 2))
            flow = maximum_flow(capacity, source, sink)
            if flow.flow_value != demand:
                return None
            matrix = flow.flow.tocoo()
            solution = {
                (u, v): int(x) for u, v, x in zip(matrix.row, matrix.col, matrix.data)
            }
        if not certify:
            return {}

        residual, wire_values = [], {}
        for u, v, floor, capacity in bounds:
            value = floor + solution.get((u, v), 0)
            if value < capacity:
                residual.append((u, v))
            if value > floor:
                residual.append((v, u))
            wire_values[u, v] = value
        rows, cols = zip(*residual) if residual else ([], [])
        graph = csr_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(self.size, self.size)
        )
        _, component = connected_components(
            graph, directed=True, connection="strong"
        )
        return {
            u: wire_values[u, v]
            for u, v in self.wire_edges
            if component[u] != component[v]
        }

    def maximum_right_charge(self):
        """Largest right-region charge reachable by a feasible flow."""
        total = self.circuit.initial.bit_count()
        feasible = self.circuit.initial_right
        bound = min(
            self.circuit.width - self.circuit.cut,
            total,
            feasible + len(self.circuit.bridges),
        )
        while feasible < bound:
            midpoint = (feasible + bound + 1) // 2
            if self.window_certificate(midpoint, bound, certify=False) is not None:
                feasible = midpoint
            else:
                bound = midpoint - 1
        return feasible


@dataclass(frozen=True)
class PreparedWindow:
    """Reusable flow certificate for one circuit and charge window."""

    circuit: object
    lower: int
    upper: int
    flow: WindowFlow
    fixed: dict | None


def prepare_window(circuit, lower, upper):
    """Compile a window-flow certificate for ``lower..upper``."""
    lower = _coerce_integer(lower, "lower")
    upper = _coerce_integer(upper, "upper")
    if lower > upper:
        raise ValueError("Empty charge window")
    flow = WindowFlow(circuit)
    return PreparedWindow(
        circuit, lower, upper, flow, flow.window_certificate(lower, upper)
    )


def window_inputs(circuit, lower, upper, prepared=None):
    """Return ``(flow, fixed)`` for a charge window, checking cache identity."""
    lower = _coerce_integer(lower, "lower")
    upper = _coerce_integer(upper, "upper")
    if lower > upper:
        raise ValueError("Empty charge window")
    if prepared is None:
        prepared = prepare_window(circuit, lower, upper)
    elif (prepared.circuit, prepared.lower, prepared.upper) != (circuit, lower, upper):
        raise ValueError(
            "The flow certificate belongs to a different circuit or charge window"
        )
    return prepared.flow, prepared.fixed


def suffix_changes(options):
    """Lower/upper suffix bounds on the number of charge-changing bridge moves."""
    lower = [0] * (len(options) + 1)
    upper = [0] * (len(options) + 1)
    for i in range(len(options) - 1, -1, -1):
        changes = [1 - option[4] for option in options[i]]
        lower[i] = lower[i + 1] + min(changes)
        upper[i] = upper[i + 1] + max(changes)
    return lower, upper


class JointSparseWindow:
    """Matched sparse one-pass distribution and VJP with window-flow support pruning."""

    def __init__(self, circuit, lower, upper, budget=None, prepared=None):
        lower = _coerce_integer(lower, "lower")
        upper = _coerce_integer(upper, "upper")
        if lower > upper:
            raise ValueError("Empty charge window")
        self.charges = tuple(range(lower, upper + 1))
        self.gates = len(circuit.edges)
        flow, fixed = window_inputs(circuit, lower, upper, prepared)
        self.tape = None
        self.labels = None
        if fixed is None:
            return
        gates = [(i, edge, None) for i, edge in enumerate(circuit.edges)]

        def accept(word):
            return lower <= (word >> circuit.cut).bit_count() <= upper

        filters = [
            wire_filter(wires[2:], edge, fixed)
            for wires, edge in zip(flow.gate_wires, circuit.edges)
        ]
        options = [
            permitted_options(flow.gate_wires[i], fixed) for i in circuit.bridges
        ]
        minimum, maximum = suffix_changes(options)
        limits = {
            i: (lower - maximum[k + 1], upper - minimum[k + 1], circuit.cut)
            for k, i in enumerate(circuit.bridges)
        }
        self.tape = build_tape(circuit.initial, gates, accept, filters, limits, budget)
        if self.tape is not None:
            self.labels = np.array(
                [
                    (word >> circuit.cut).bit_count() - lower
                    for word in self.tape.final_basis
                ],
                dtype=np.intp,
            )

    @property
    def entries(self):
        """Number of stored sparse transitions in the compiled window tape."""
        return self.tape.entries if self.tape else 0

    def evaluate(self, angles, weights, profile=False):
        """Evaluate weighted window probabilities and exact gradients."""
        start = perf_counter() if profile else 0.0
        angles = gate_angles(angles, self.gates)
        weights = charge_weights(weights, len(self.charges))
        gradient = np.zeros((self.gates, 2))
        if self.tape is None:
            if profile:
                self.last_profile = {"forward": 0.0, "merge": 0.0, "reverse": 0.0}
            return np.zeros(len(self.charges)), gradient
        arrays = kernels(angles)
        states = self.tape.forward(arrays[0])
        forward = perf_counter() if profile else 0.0
        distribution = np.bincount(
            self.labels,
            weights=np.abs(states[-1]) ** 2,
            minlength=len(self.charges),
        )
        cotangent = weights[self.labels] * states[-1]
        merged = perf_counter() if profile else 0.0
        self.tape.backward(states, cotangent, arrays, gradient)
        if profile:
            self.last_profile = {
                "forward": forward - start,
                "merge": merged - forward,
                "reverse": perf_counter() - merged,
            }
        return distribution, gradient
