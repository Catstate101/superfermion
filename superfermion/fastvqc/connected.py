"""Connected-defect tail expansion for number-conserving XXZ circuits.

The measured right-region charge differs from its all-forward reference by an
integer deficit.  ``ConnectedDefectPlan`` compiles the exact probability tail
for all deficits up to ``max_deficit`` and its reverse-mode gradient in cost
governed by linked bridge activities rather than by the exponentially many
raw bridge histories.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import factorial, prod
from time import perf_counter

import numpy as np

from superfermion.fastvqc.circuit import (
    DEFICITS,
    OPTIONS,
    PlanningBudget,
    _coerce_integer,
    build_tape,
    charge_weights,
    gate_angles,
    kernels,
)
from superfermion.fastvqc.support import (
    ReferenceZero,
    ReselectingSupport,
    commit_unscaled,
    defect_patterns,
    formal_exponential,
    polynomial_adjoint,
    polynomial_product,
    propagate,
    propagate_reverse,
)

__all__ = [
    "ActivityBatch",
    "ConnectedDefectPlan",
    "LayerFactors",
    "bridge_activity",
    "bridge_regions",
    "cell_edge_lists",
    "charge_circuit_geometry",
    "linked_groups",
    "short_edge_cycles",
    "ursell",
]


def charge_circuit_geometry(circuit, cells):
    """Compile cell templates, bridge incidences, and local initial bitmasks."""
    cells = tuple(
        tuple(_coerce_integer(site, "site") for site in cell) for cell in cells
    )
    site_map = {}
    for c, cell in enumerate(cells):
        if not cell or (min(cell) < circuit.cut <= max(cell)):
            raise ValueError("Each nonempty cell must be on one side of the measured cut")
        for position, site in enumerate(cell):
            if site in site_map or not 0 <= site < circuit.width:
                raise ValueError("Cells must partition the circuit")
            site_map[site] = (c, position)
    if len(site_map) != circuit.width:
        raise ValueError("Cells must partition the circuit")
    templates = [[] for _ in cells]
    incidences, cuts = [], []
    for gate, (a, b) in enumerate(circuit.edges):
        left, i = site_map[a]
        right, j = site_map[b]
        if left == right:
            templates[left].append((gate, (i, j), None))
        elif a < circuit.cut <= b:
            bridge = len(cuts)
            incidences.append((left, right))
            cuts.append(gate)
            templates[left].append((gate, None, (bridge, i, 0)))
            templates[right].append((gate, None, (bridge, j, 1)))
        else:
            raise ValueError("Absorb same-side couplers into cells before compiling")
    bits = circuit.initial.to_bytes((circuit.width + 7) // 8, "little")
    initials = tuple(
        sum(((bits[q // 8] >> (q % 8)) & 1) << j for j, q in enumerate(cell))
        for cell in cells
    )
    return cells, templates, tuple(incidences), np.asarray(cuts, dtype=np.intp), initials


class LayerFactors:
    """Compile charge-conserving local schedules and normalized double-layer factors."""

    def __init__(self, circuit, cells, budget=None):
        self.circuit = circuit
        self.budget = budget
        (
            self.cells,
            self.templates,
            self.incidences,
            self.cuts,
            self.initials,
        ) = charge_circuit_geometry(circuit, cells)
        self.pin_templates = [
            [pin for _, _, pin in cell if pin is not None] for cell in self.templates
        ]
        self.dimensions = tuple(1 << len(cell) for cell in self.cells)
        self.default, self.operands, self.refs = [], [], []
        self.variants = [{} for _ in self.cells]
        self.factor_ids = {}
        self.max_dim = max(self.dimensions, default=1)
        # Factor index zero is a constant one used as padding.
        self.operands.append((None, 0))
        self.refs.append(0)
        cut_operands = []
        for gate in self.cuts:
            base = len(self.operands)
            cut_operands.append((base, base + 1, base + 2))
            self.refs.extend([base + 2] * 3)
            self.operands.extend((None, (int(gate), k)) for k in range(3))
        self.bridge_operands = cut_operands
        self.default.extend(self.schedule(c, ()) for c in range(len(self.cells)))

    def spend(self, work):
        if self.budget is not None:
            self.budget.spend(work)

    def schedule(self, cell, key):
        memo = self.variants[cell]
        if key not in memo:
            overrides = {e: (src, dst) for e, src, dst in key}
            instructions = []
            for gate, edge, pin in self.templates[cell]:
                if pin is not None:
                    e, local, side = pin
                    default = OPTIONS[0]
                    src, dst = overrides.get(e, (default[side], default[side + 2]))
                    pin = local, src, dst
                instructions.append((gate, edge, pin))
            tape = build_tape(self.initials[cell], instructions, budget=self.budget)
            memo[key] = None
            if tape is not None:
                memo[key] = len(self.operands)
                self.operands.append((tape, self.dimensions[cell]))
                self.refs.append(memo[key] if not key else self.default[cell])
        return memo[key]

    def cell_operand(self, cell, options):
        changed = []
        for e, _, side in self.pin_templates[cell]:
            choice = options.get(e, 0)
            if choice:
                entry, default = OPTIONS[choice], OPTIONS[0]
                src, dst = entry[side], entry[side + 2]
                if (src, dst) != (default[side], default[side + 2]):
                    changed.append((e, src, dst))
        return self.schedule(cell, tuple(changed))

    def bridge_factor(self, bridge, a, b):
        row = self.bridge_operands[bridge]
        return self.factor(row[OPTIONS[a][5]], row[OPTIONS[b][5]])

    def factor(self, a, b):
        # Default cell norms and bridge masses divide themselves to one.
        if a == b == self.refs[a]:
            return 0
        key = a, b
        return self.factor_ids.setdefault(key, len(self.factor_ids) + 1)

    def finalize(self):
        indices = [(0, 0), *self.factor_ids]
        self.left = np.array([a for a, _ in indices], dtype=np.intp)
        self.right = np.array([b for _, b in indices], dtype=np.intp)
        self.refs = np.asarray(self.refs, dtype=np.intp)
        self.reference_rows = (
            np.flatnonzero(self.refs[1:] == np.arange(1, len(self.refs))) + 1
        )

    def values(self, angles, precision):
        """Evaluate all layer factors in a normalized reference chart."""
        if precision not in ("double", "extended"):
            raise ValueError("Use double or extended precision")
        if not hasattr(self, "reference_rows"):
            self.finalize()
        dtype = np.float64 if precision == "double" else np.longdouble
        angles = gate_angles(angles, len(self.circuit.edges)).astype(dtype)
        if any(i is None for i in self.default):
            raise ReferenceZero("The all-forward schedule is structurally infeasible")
        arrays = kernels(angles)
        vec = np.zeros((len(self.operands), self.max_dim), dtype=arrays[0].dtype)
        vec[0, 0] = 1.0
        states = [None] * len(self.operands)
        for i, (tape, meta) in enumerate(self.operands[1:], 1):
            if tape is None:
                vec[i, 0] = arrays[0][meta]
            else:
                states[i], vec[i, :meta] = propagate(tape, arrays[0], meta)
        anchors = vec[self.reference_rows]
        biggest = np.max(np.abs(anchors), axis=1)
        if np.any(biggest == 0):
            raise ReferenceZero("Some all-forward factor vanishes at these angles")
        norms = np.ones(len(vec), dtype=dtype)
        norms[self.reference_rows] = biggest * np.sqrt(
            np.sum(np.abs(anchors / biggest[:, None]) ** 2, axis=1)
        )
        log_origin = 2 * np.sum(np.log(norms[self.reference_rows]))
        denominators = norms[self.refs]
        vec /= denominators[:, None]
        values = np.einsum("ij,ij->i", vec[self.left], vec[self.right].conj())
        return values, (vec, denominators, states, arrays, log_origin)

    def reverse(self, context, factors, cotangents, base_objective):
        """Reverse-mode pullback through the normalized factor layer."""
        vec, scales, states, arrays, _ = context
        gradient = np.zeros((len(self.circuit.edges), 2), dtype=vec.real.dtype)
        delta = np.zeros_like(vec)
        a, b = self.left[1:], self.right[1:]
        c = cotangents[1:]
        np.add.at(delta, a, 0.5 * c.conj()[:, None] * vec[b])
        np.add.at(delta, b, 0.5 * c[:, None] * vec[a])
        bar_norm = np.zeros(len(vec), dtype=vec.real.dtype)
        bar_norm[self.reference_rows] = base_objective
        np.add.at(bar_norm, self.refs[a], -(c * factors[1:]).real)
        delta += bar_norm[:, None] * vec
        delta /= scales[:, None]
        for i, (tape, meta) in enumerate(self.operands[1:], 1):
            if not np.any(delta[i]):
                continue
            if tape is None:
                gate, kind = meta
                gradient[gate] += 2 * np.real(
                    delta[i, 0].conj()
                    * np.array([delta_u[gate, kind] for delta_u in arrays[1:]])
                )
            else:
                propagate_reverse(tape, states[i], delta[i, :meta], arrays, gradient)
        return gradient


def cell_edge_lists(incidences, cell_count):
    """Adjacency list of bridge incidences for each cell."""
    incident = [[] for _ in range(cell_count)]
    for edge, (a, b) in enumerate(incidences):
        incident[a].append((edge, b))
        incident[b].append((edge, a))
    return incident


def short_edge_cycles(incident, max_length, spend):
    """Enumerate simple bridge-edge cycles up to ``max_length`` bridges."""
    cycles = set()
    if max_length < 2:
        return cycles
    for root in range(len(incident)):

        def visit(vertex, visited, path):
            for edge, target in incident[vertex]:
                spend(1)
                if path and edge != path[-1] and target == root:
                    cycles.add(frozenset((*path, edge)))
                elif target > root and target not in visited and len(path) + 1 < max_length:
                    visit(target, visited | {target}, (*path, edge))

        visit(root, {root}, ())
    return cycles


def bridge_regions(incidences, cell_count, deficit, spend):
    """Enumerate connected bridge regions that can carry at most ``deficit``."""
    incident = cell_edge_lists(incidences, cell_count)
    adjacency = [
        set(edge for vertex in pair for edge, _ in incident[vertex]) - {i}
        for i, pair in enumerate(incidences)
    ]
    cycles = short_edge_cycles(incident, 2 * deficit, spend)

    def extend(seeds, maximum):
        seen, stack = set(seeds), list(seeds)
        while stack:
            edges = stack.pop()
            if len(edges) < maximum:
                for extra in set().union(*(adjacency[e] for e in edges)) - edges:
                    spend(1)
                    grown = edges | {extra}
                    if grown not in seen:
                        seen.add(grown)
                        stack.append(grown)
        return seen

    if deficit == 0:
        return (), cycles
    regions = extend([frozenset((e,)) for e in range(len(incidences))], deficit)
    if cycles:
        regions |= extend(sorted(cycles, key=lambda s: tuple(sorted(s))), 2 * deficit)
    # The sum of half-deficits costs at least one on every cut-edge of a region.
    cycle_index = [[] for _ in incidences]
    for cycle in cycles:
        cycle_index[min(cycle)].append(cycle)
    output = []
    for region in sorted(tuple(sorted(s)) for s in regions):
        cyclic = set()
        for e in region:
            cyclic.update(
                set().union(*(cycle for cycle in cycle_index[e] if cycle <= set(region)))
            )
        if 2 * len(region) - len(cyclic) <= 2 * deficit:
            output.append((region, bool(cyclic)))
    return output, cycles


def bridge_activity(layer, region, has_cycle, limit, pair_rows):
    """Build all paired local bridge activities inside one region."""
    vertices = tuple(sorted({c for e in region for c in layer.incidences[e]}))
    position = {c: i for i, c in enumerate(vertices)}
    endpoints = [tuple(position[c] for c in layer.incidences[e]) for e in region]
    by_charge = defaultdict(list)
    for d in range(limit + 1):
        for defects in defect_patterns(len(region), d):
            layer.spend(1)
            options = {region[i]: choice for i, choice in defects.items()}
            local = tuple(layer.cell_operand(c, options) for c in vertices)
            if None in local:
                continue
            statuses = tuple(defects.get(i, 0) for i in range(len(region)))
            signature = tuple(DEFICITS[k] for k in statuses)
            if has_cycle:
                charge = [0] * len(vertices)
                for (a, b), k in zip(endpoints, signature, strict=True):
                    charge[a] += k
                    charge[b] += k
                signature = tuple(charge)
            used = sum(1 << i for i in defects)
            by_charge[(d, signature)].append((used, statuses, local))
    first = len(pair_rows)
    minimum = limit + 1
    full = (1 << len(region)) - 1
    for (d, _), entries in by_charge.items():
        if d == 0 or 2 * d < len(region):
            continue
        for j, (bra_used, bra, right) in enumerate(entries):
            for i in range(j, len(entries)):
                layer.spend(1)
                ket_used, ket, left = entries[i]
                if (ket_used | bra_used) != full:
                    continue
                bridge = tuple(
                    layer.bridge_factor(e, a, b)
                    for e, a, b in zip(region, ket, bra, strict=True)
                )
                local = tuple(layer.factor(a, b) for a, b in zip(left, right, strict=True))
                dephased = all(
                    DEFICITS[a] == DEFICITS[b] for a, b in zip(ket, bra, strict=True)
                )
                pair_rows.append((d, bridge + local, 1 if i == j else 2, dephased))
                minimum = min(minimum, d)
    if len(pair_rows) == first:
        return None
    return vertices, minimum


@lru_cache(maxsize=4096)
def ursell(m, edges):
    """Signed sum over connected spanning subgraphs via root-component recursion."""
    neighbors = [0] * m
    for a, b in edges:
        neighbors[a] |= 1 << b
        neighbors[b] |= 1 << a
    independent = [False] * (1 << m)
    independent[0] = True
    for mask in range(1, 1 << m):
        low = mask & -mask
        independent[mask] = independent[mask ^ low] and not (
            mask & neighbors[low.bit_length() - 1]
        )
    connected = [0] * (1 << m)
    for mask in range(1, 1 << m, 2):
        total = int(independent[mask])
        rest = (mask - 1) & mask
        while rest:
            if rest & 1 and independent[mask ^ rest]:
                total -= connected[rest]
            rest = (rest - 1) & mask
        connected[mask] = total
    return connected[-1]


def linked_groups(activities, cell_count, limit, spend):
    """Group overlapping bridge activities into linked Ursell clusters."""
    at_cell = [set() for _ in range(cell_count)]
    vertex_sets = []
    for i, (vertices, _) in enumerate(activities):
        vertex_sets.append(set(vertices))
        for c in vertices:
            at_cell[c].add(i)
    grouped = defaultdict(list)
    for root, (vertices, cost) in enumerate(activities):
        stack = [((root,), set(vertices), cost)]
        seen = {(root,)}
        while stack:
            ids, used, degree = stack.pop()
            m = len(ids)
            if m == 1:
                coefficient = 1.0
            else:
                index_pairs = tuple(
                    (i, j)
                    for i, j in combinations(range(m), 2)
                    if vertex_sets[ids[i]] & vertex_sets[ids[j]]
                )
                multiplicities = {i: ids.count(i) for i in set(ids)}
                coefficient = ursell(m, index_pairs) / prod(
                    factorial(n) for n in multiplicities.values()
                )
            if coefficient:
                grouped[m].append((ids, coefficient))
            if degree < limit:
                for new in sorted(set().union(*(at_cell[c] for c in used))):
                    spend(1)
                    added = degree + activities[new][1]
                    if new < root or added > limit:
                        continue
                    key = tuple(sorted((*ids, new)))
                    if key not in seen:
                        seen.add(key)
                        stack.append((key, used | vertex_sets[new], added))
    return [
        (
            np.array([ids for ids, _ in rows], dtype=np.intp),
            np.array([value for _, value in rows]),
        )
        for _, rows in sorted(grouped.items())
    ]


@dataclass
class ActivityBatch:
    """Vectorized group of pair rows with identical factor lengths."""

    ids: np.ndarray
    degree: np.ndarray
    factors: np.ndarray
    coefficient: np.ndarray
    dephased: np.ndarray


class ConnectedDefectPlan:
    """Exact coefficients of the transfer tail from connected activity groups."""

    def __init__(self, circuit, cells, max_deficit, work_limit=None):
        max_deficit = _coerce_integer(max_deficit, "max_deficit")
        if not 0 <= max_deficit <= 2 * len(circuit.bridges):
            raise ValueError(
                "Deficit must be an integer between zero and twice the bridge count"
            )
        self.circuit = circuit
        self.cells = tuple(
            tuple(_coerce_integer(site, "site") for site in cell) for cell in cells
        )
        self.d = max_deficit
        highest = circuit.initial_right + len(circuit.bridges)
        self.charges = tuple(range(highest, highest - self.d - 1, -1))
        self.fallback = None
        budget = None if work_limit is None else PlanningBudget(work_limit)
        self.layer = LayerFactors(circuit, self.cells, budget)
        self.baseline_available = all(i is not None for i in self.layer.default)
        self.counts = {
            "connected_regions": 0,
            "activities": 0,
            "local_pairs": 0,
            "linked_groups": 0,
            "short_cycles": 0,
            "circulation_pairs": 0,
        }
        self.activities = 0
        self.groups = []
        self.pairs = []
        self.minimum_cycle = None
        self.last_route = None
        if not self.baseline_available:
            return
        regions, cycles = bridge_regions(
            self.layer.incidences, len(self.cells), self.d, self.layer.spend
        )
        self.minimum_cycle = min(map(len, cycles), default=None)
        grouped = defaultdict(list)
        activities = []
        for region, cyclic in regions:
            rows = []
            activity = bridge_activity(self.layer, region, cyclic, self.d, rows)
            if activity is None:
                continue
            i = len(activities)
            activities.append(activity)
            for degree, keys, multiplicity, dephased in rows:
                grouped[len(keys)].append((i, degree, keys, multiplicity, dephased))
        self.activities = len(activities)
        self.groups = linked_groups(
            activities, len(self.cells), self.d, self.layer.spend
        )
        self.pairs = [
            ActivityBatch(
                np.array(ids, dtype=np.intp),
                np.array(ds, dtype=np.intp),
                np.array(keys, dtype=np.intp),
                np.array(coefficient),
                np.array(dephased, dtype=bool),
            )
            for ids, ds, keys, coefficient, dephased in map(
                lambda rows: zip(*rows), grouped.values()
            )
        ]
        self.counts.update(
            connected_regions=len(regions),
            short_cycles=len(cycles),
            activities=len(activities),
            local_pairs=sum(len(batch.ids) for batch in self.pairs),
            circulation_pairs=sum(
                int(np.count_nonzero(~batch.dephased)) for batch in self.pairs
            ),
            linked_groups=sum(len(ids) for ids, _ in self.groups),
        )
        self.layer.finalize()

    def series(self, factors, weights, dephase=False):
        """Evaluate the truncated formal log series and its factor adjoint."""
        start = perf_counter()
        q = self.d + 1
        a = np.zeros((self.activities, q), dtype=factors.real.dtype)
        for batch in self.pairs:
            coeff = batch.coefficient * batch.dephased if dephase else batch.coefficient
            terms = factors[batch.factors].prod(axis=1).real * coeff
            np.add.at(a, (batch.ids, batch.degree), terms)
        self.last_activity_seconds = perf_counter() - start

        start = perf_counter()
        log_series = np.zeros(q, dtype=a.dtype)
        for ids, coefficient in self.groups:
            values = a[ids]
            product = values[:, 0]
            for j in range(1, ids.shape[1]):
                product = polynomial_product(product, values[:, j])
            log_series += np.sum(coefficient[:, None] * product, axis=0)
        probabilities = formal_exponential(log_series)
        if not np.all(np.isfinite(probabilities)):
            raise FloatingPointError("The normalized series exceeded the numerical range")
        self.last_series_seconds = perf_counter() - start
        bars = np.zeros_like(factors)
        if not np.any(weights):
            return probabilities, bars

        lbar = polynomial_adjoint(weights, probabilities)
        abar = np.zeros_like(a)
        for ids, coefficient in self.groups:
            values = a[ids]
            prefix = np.zeros_like(values)
            prefix[:, 0, 0] = 1.0
            for j in range(1, ids.shape[1]):
                prefix[:, j] = polynomial_product(prefix[:, j - 1], values[:, j - 1])
            rhs = np.zeros_like(prefix[:, 0])
            rhs[:, 0] = 1.0
            for j in reversed(range(ids.shape[1])):
                other = polynomial_product(prefix[:, j], rhs)
                np.add.at(
                    abar,
                    ids[:, j],
                    coefficient[:, None] * polynomial_adjoint(lbar, other),
                )
                rhs = polynomial_product(rhs, values[:, j])

        for batch in self.pairs:
            coeff = batch.coefficient * batch.dephased if dephase else batch.coefficient
            x = factors[batch.factors]
            prefix = np.ones_like(x)
            prefix[:, 1:] = np.cumprod(x[:, :-1], axis=1)
            suffix = np.ones_like(x)
            suffix[:, :-1] = np.cumprod(x[:, :0:-1], axis=1)[:, ::-1]
            bar = (abar[batch.ids, batch.degree] * coeff)[:, None]
            np.add.at(bars, batch.factors, bar * prefix * suffix)
        return probabilities, bars

    def scaled(self, angles, weights, precision="double", dephase=False):
        """Evaluate probabilities and gradients in the normalized series chart."""
        start = perf_counter()
        factors, context = self.layer.values(angles, precision)
        self.last_factor_seconds = perf_counter() - start
        weights = charge_weights(weights, self.d + 1).astype(factors.real.dtype)
        normalized, bars = self.series(factors, weights, dephase=dephase)
        log_origin = context[-1]
        if np.any(weights):
            gradient = self.layer.reverse(
                context, factors, bars, np.dot(weights, normalized)
            )
        else:
            gradient = np.zeros(
                (len(self.circuit.edges), 2), dtype=normalized.dtype
            )
        self.last_route = "connected defects"
        return normalized, gradient, log_origin

    def evaluate(self, angles, weights, precision="double", dephase=False):
        """Evaluate weighted tail probabilities and gradients.

        Returns ``(probabilities, gradients)`` ordered like ``self.charges``
        (highest charge first).  If the all-forward reference chart is
        infeasible or singular, the plan falls back to a reselected support
        chart unless ``dephase=True``.
        """
        weights = charge_weights(weights, self.d + 1)
        try:
            p, g, scale = self.scaled(angles, weights, precision, dephase)
        except ReferenceZero:
            if dephase:
                raise
            if self.fallback is None:
                self.fallback = ReselectingSupport(
                    self.circuit, self.cells, self.charges[-1], self.charges[0]
                )
            p, g = self.fallback.evaluate(angles, weights[::-1], precision)
            self.last_route = self.fallback.last_route
            return p[::-1], g
        return commit_unscaled(p, scale), commit_unscaled(g, scale)

    def log_probability_gradient(self, angles, deficit, precision="extended"):
        """Return ``(log P(deficit), grad log P(deficit))``.

        Gradients are with respect to the flattened ``(gates, 2)`` exchange
        and phase angle array.  If the all-forward reference chart is not
        usable, the reselected support fallback evaluates the same sector.
        """
        deficit = _coerce_integer(deficit, "deficit")
        if not 0 <= deficit <= self.d:
            raise ValueError("Requested deficit lies outside the plan")
        weights = np.zeros(self.d + 1)
        weights[deficit] = 1.0
        try:
            p, g, scale = self.scaled(angles, weights, precision)
        except ReferenceZero:
            if self.fallback is None:
                self.fallback = ReselectingSupport(
                    self.circuit, self.cells, self.charges[-1], self.charges[0]
                )
            p_ascending, g = self.fallback.evaluate(
                angles, weights[::-1], precision
            )
            self.last_route = self.fallback.last_route
            probability = p_ascending[::-1][deficit]
            if probability <= 0:
                raise ValueError(
                    "The log probability requires a positive resolved coefficient"
                )
            return np.log(probability), g / probability
        if p[deficit] <= 0:
            raise ValueError("The log probability requires a positive resolved coefficient")
        return scale + np.log(p[deficit]), g / p[deficit]

    def interference_response(self, angles, precision="extended"):
        """Separate record-preserving and record-changing tail contributions.

        Returns ``(recorded, difference)`` where ``recorded`` keeps bridge
        contributions whose bra/ket options have equal deficit and
        ``difference`` contains the coherent interference terms.  The total
        coherent probability is ``recorded + difference``.  This method needs
        a structurally feasible all-forward reference chart and raises
        :class:`ReferenceZero` otherwise.
        """
        factors, context = self.layer.values(angles, precision)
        q = self.d + 1
        record = np.zeros((self.activities, q), dtype=factors.real.dtype)
        cross = np.zeros_like(record)
        for batch in self.pairs:
            term = factors[batch.factors].prod(axis=1).real * batch.coefficient
            keep = batch.dephased
            np.add.at(record, (batch.ids[keep], batch.degree[keep]), term[keep])
            np.add.at(cross, (batch.ids[~keep], batch.degree[~keep]), term[~keep])
        record_log, cross_log = np.zeros(q, dtype=record.dtype), np.zeros(
            q, dtype=record.dtype
        )
        for ids, coefficient in self.groups:
            baseline, difference = record[ids[:, 0]], cross[ids[:, 0]]
            for i in range(1, ids.shape[1]):
                tr, inter = record[ids[:, i]], cross[ids[:, i]]
                difference = (
                    polynomial_product(difference, tr + inter)
                    + polynomial_product(baseline, inter)
                )
                baseline = polynomial_product(baseline, tr)
            record_log += np.sum(coefficient[:, None] * baseline, axis=0)
            cross_log += np.sum(coefficient[:, None] * difference, axis=0)
        record_probability = formal_exponential(record_log)
        cross_probability = formal_exponential(cross_log)
        cross_probability[0] = 0.0
        difference = polynomial_product(record_probability, cross_probability)
        log_origin = context[-1]
        return commit_unscaled(record_probability, log_origin), commit_unscaled(
            difference, log_origin
        )
