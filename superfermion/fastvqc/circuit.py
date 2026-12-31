"""Circuit geometry, gate primitives, and fixtures for FastVQC.

FastVQC targets number-conserving XXZ circuits built from two-site
exchange/ZZ gates followed by a bipartition charge measurement.  Sites are
grouped into ``cells`` that never cross the measured cut; cells interact
through exchange gates on their ports.  This module contains the lightweight
building blocks shared by the exact solver, the reference oracles, and the
tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb
from operator import index
from time import perf_counter

import numpy as np

# An exchange gate moves at most one particle across a bridge.  Each row lists
# the wire occupation before/after on the left port, before/after on the right
# port, the deficit contributed to the measured charge, and the kernel column.
OPTIONS = (
    (1, 0, 0, 1, 0, 2),
    (0, 0, 0, 0, 1, 0),
    (1, 1, 1, 1, 1, 0),
    (1, 0, 1, 0, 1, 1),
    (0, 1, 0, 1, 1, 1),
    (0, 1, 1, 0, 2, 2),
)
DEFICITS = tuple(row[4] for row in OPTIONS)


def _coerce_integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        return index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer") from None


@dataclass(frozen=True)
class XXZCircuit:
    """A number-conserving XXZ circuit on ``width`` sites.

    Args:
        width: Number of sites (must be at least two).
        cut: Bipartition index; sites ``0..cut-1`` form the left region and
            ``cut..width-1`` form the right region.
        edges: Ordered two-site exchange gates ``(a, b)``.  Each gate applies
            the block-diagonal XXZ exchange/phase unitary described in the
            package documentation.
        initial: Initial computational basis state encoded as a bitmask with
            site ``q`` in bit ``q`` (LSB = site 0).
    """

    width: int
    cut: int
    edges: tuple
    initial: int

    def __post_init__(self):
        width = _coerce_integer(self.width, "width")
        cut = _coerce_integer(self.cut, "cut")
        initial = _coerce_integer(self.initial, "initial")
        if width < 2 or not 0 < cut < width:
            raise ValueError("The circuit needs two nonempty regions")
        if initial < 0 or initial.bit_length() > width:
            raise ValueError("The initial occupation must fit the circuit")
        edges = []
        for a, b in self.edges:
            a = _coerce_integer(a, "site")
            b = _coerce_integer(b, "site")
            a, b = sorted((a, b))
            if not 0 <= a < b < width:
                raise ValueError("Exchange endpoints must be distinct sites in the circuit")
            edges.append((a, b))
        for name, value in (
            ("width", width),
            ("cut", cut),
            ("initial", initial),
            ("edges", tuple(edges)),
        ):
            object.__setattr__(self, name, value)

    @property
    def bridges(self) -> tuple:
        """Indices of exchange gates crossing the measured cut."""
        return tuple(i for i, (a, b) in enumerate(self.edges) if a < self.cut <= b)

    @property
    def initial_right(self) -> int:
        """Initial particle count in the right region."""
        return (self.initial >> self.cut).bit_count()


def brickwork(width: int, pairs_of_layers: int, initial: str = "wall") -> XXZCircuit:
    """Build an alternating nearest-neighbor brickwork XXZ circuit."""
    if initial not in ("wall", "staggered"):
        raise ValueError("Unknown input state")
    width = _coerce_integer(width, "width")
    if width < 2:
        raise ValueError("The circuit needs two nonempty regions")
    pairs_of_layers = _coerce_integer(pairs_of_layers, "pairs_of_layers")
    if pairs_of_layers < 0:
        raise ValueError("Use a non-negative number of gate pairs")
    if initial == "wall":
        bits = (1 << (width // 2)) - 1
    else:
        bits = sum(1 << q for q in range(0, width, 2))
    edges = tuple(
        (q, q + 1)
        for layer in range(2 * pairs_of_layers)
        for q in range(layer % 2, width - 1, 2)
    )
    return XXZCircuit(width, width // 2, edges, bits)


def occupations(word: int, edge: tuple) -> tuple:
    """Return the occupations of the two endpoints of ``edge`` in ``word``."""
    a, b = edge
    return (word >> a & 1, word >> b & 1)


@dataclass
class GateMap:
    """Index map for one sparse support transition of a gate."""

    row: np.ndarray
    col: np.ndarray
    kind: np.ndarray
    input_size: int
    output_size: int

    def apply(self, x, weights):
        out = np.zeros(self.output_size, dtype=complex)
        np.add.at(out, self.row, weights[self.kind] * x[self.col])
        return out

    def reverse(self, x, cotangent, weights, dx, dz):
        adjoint = np.zeros(self.input_size, dtype=complex)
        np.add.at(adjoint, self.col, weights[self.kind].conj() * cotangent[self.row])
        sum_over_entries = np.conj(cotangent[self.row]) * x[self.col]
        return adjoint, 2 * np.array(
            [sum_over_entries @ dx[self.kind], sum_over_entries @ dz[self.kind]]
        ).real


def gate_angles(angles, gates):
    """Validate and coerce one ``(theta, phase)`` row per gate."""
    raw = np.asarray(angles)
    if np.iscomplexobj(raw):
        raise ValueError("Gate angles must be real")
    if gates == 0 and raw.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    result = np.asarray(raw, dtype=np.float64)
    if result.shape != (gates, 2) or not np.all(np.isfinite(result)):
        raise ValueError("Use a finite real exchange and ZZ angle for each gate")
    return result


def charge_weights(weights, sectors):
    """Validate and coerce one finite real weight per measured sector."""
    raw = np.asarray(weights)
    if np.iscomplexobj(raw):
        raise ValueError("Charge weights must be real")
    result = np.asarray(raw, dtype=np.float64)
    if result.shape != (sectors,) or not np.all(np.isfinite(result)):
        raise ValueError("Use one finite real weight per charge")
    return result


class PlanningLimit(RuntimeError):  # noqa: N818 - name preserved from FastVQC V9
    """Raised when a solver plan exceeds its declared work or time budget."""


@dataclass
class PlanningBudget:
    """Deterministic work counter with optional wall-clock deadline."""

    limit: int
    used: int = 0
    deadline: float | None = None

    def __post_init__(self):
        self.limit = _coerce_integer(self.limit, "limit")
        self.used = _coerce_integer(self.used, "used")
        if self.limit < 0:
            raise ValueError("Work limit must be non-negative")
        if self.used < 0:
            raise ValueError("Used work must be non-negative")

    def spend(self, amount):
        amount = _coerce_integer(amount, "amount")
        if amount < 0:
            raise ValueError("Work amount must be non-negative")
        self.used += amount
        if self.used > self.limit:
            raise PlanningLimit(f"Work budget exceeded after {self.used:,} work units")
        if self.deadline is not None and perf_counter() >= self.deadline:
            raise PlanningLimit("Planning alone exceeded the competing route's total-time estimate")


def kernels(angles):
    """Return kernel weights and their derivatives for all gates.

    The gate on a pair has diagonal entries ``exp(-i*phase/2)`` on the even
    occupations and ``exp(+i*phase/2) * cos(theta)`` on the mixed occupations,
    with ``-i * exp(+i*phase/2) * sin(theta)`` on the exchange entries.
    """
    theta, phase = angles.T
    even, odd = np.exp(-0.5j * phase), np.exp(0.5j * phase)
    diagonals, swaps = odd * np.cos(theta), -1j * odd * np.sin(theta)
    weight = np.column_stack([even, diagonals, swaps, np.ones(len(theta))])
    dx = np.column_stack(
        [
            np.zeros(len(theta)),
            -odd * np.sin(theta),
            -1j * odd * np.cos(theta),
            np.zeros(len(theta)),
        ]
    )
    dz = weight * np.array([-0.5j, 0.5j, 0.5j, 0])
    return weight, dx, dz


def decide_move(word, edge, pin):
    """Yield ``(target_word, kernel_kind)`` transitions for one gate."""
    if pin is None:
        a, b = occupations(word, edge)
        yield word, int(a != b)
        if a != b:
            x, y = edge
            yield word ^ (1 << x) ^ (1 << y), 2
    else:
        q, source, target = pin
        if word >> q & 1 == source:
            yield word ^ ((source ^ target) << q), 3


def build_tape(initial, instructions, accept=None, filters=None, charge_limits=None, budget=None):
    """Compile the exact changing support of a sequence of gates.

    Args:
        initial: Initial bitmask.
        instructions: Sequence of ``(gate_index, edge, pin)`` tuples.
        accept: Optional predicate selecting output bitmasks.
        filters: Optional per-gate ``(must_one, must_zero)`` masks.
        charge_limits: Optional ``{gate: (lower, upper, cut)}`` constraints.
        budget: Optional :class:`PlanningBudget` charged for visited states.
    """
    if filters is not None and len(filters) != len(instructions):
        raise ValueError("Provide one filter pair per instruction")
    limits = filters if filters is not None else [(0, 0)] * len(instructions)
    bases = [{initial}]
    for (gate, edge, pin), (must_one, must_zero) in zip(instructions, limits, strict=True):
        if budget is not None:
            budget.spend(2 * len(bases[-1]))
        after = {
            y
            for x in bases[-1]
            for y, _ in decide_move(x, edge, pin)
            if y & must_one == must_one and y & must_zero == 0
        }
        if charge_limits is not None and gate in charge_limits:
            lower, upper, cut = charge_limits[gate]
            after = {word for word in after if lower <= (word >> cut).bit_count() <= upper}
        if not after:
            return None
        bases.append(after)
    if accept is not None:
        bases[-1] = {word for word in bases[-1] if accept(word)}
        if not bases[-1]:
            return None
    if accept is not None or any(pin is not None for _, _, pin in instructions):
        for t in range(len(instructions) - 1, -1, -1):
            if budget is not None:
                budget.spend(2 * len(bases[t]))
            _, edge, pin = instructions[t]
            bases[t] = {
                word
                for word in bases[t]
                if any(y in bases[t + 1] for y, _ in decide_move(word, edge, pin))
            }
    ordered = [tuple(sorted(basis)) for basis in bases]
    maps = []
    for t, (gate, edge, pin) in enumerate(instructions):
        if budget is not None:
            budget.spend(2 * len(ordered[t]))
        after = {word: q for q, word in enumerate(ordered[t + 1])}
        rows, cols, kinds = [], [], []
        for q, word in enumerate(ordered[t]):
            for target, kind in decide_move(word, edge, pin):
                idx = after.get(target)
                if idx is not None:
                    rows.append(idx)
                    cols.append(q)
                    kinds.append(kind)
        mapping = GateMap(
            *(np.asarray(a, dtype=np.intp) for a in (rows, cols, kinds)),
            len(ordered[t]),
            len(ordered[t + 1]),
        )
        maps.append((gate, mapping))
    return Tape(maps, ordered[-1])


@dataclass
class Tape:
    """Sparse linear maps for a compiled gate schedule."""

    maps: list
    final_basis: tuple

    def forward(self, weight):
        states = [np.ones(1, dtype=complex)]
        for i, mapping in self.maps:
            states.append(mapping.apply(states[-1], weight[i]))
        return states

    def backward(self, states, cotangent, arrays, gradient):
        weight, dx, dz = arrays
        for t in range(len(self.maps) - 1, -1, -1):
            i, mapping = self.maps[t]
            cotangent, update = mapping.reverse(
                states[t], cotangent, weight[i], dx[i], dz[i]
            )
            gradient[i] += update

    @property
    def entries(self):
        """Number of stored sparse transitions."""
        return sum(len(mapping.row) for _, mapping in self.maps)


def wire_filter(wires, sites, fixed):
    """Convert fixed output wire values at a gate into bit masks."""
    return tuple(
        sum(1 << site for wire, site in zip(wires, sites) if fixed.get(wire) == bit)
        for bit in (1, 0)
    )


def permitted_options(labels, fixed):
    """Return bridge options consistent with fixed wire occupations."""
    return [
        option
        for option in OPTIONS
        if all(
            wire not in fixed or fixed[wire] == bit
            for wire, bit in zip(labels, option, strict=False)
        )
    ]


def absorb_same_side(circuit: XXZCircuit, cells) -> tuple:
    """Merge cells connected by same-side exchange gates.

    The connected-defect solver assumes every inter-cell edge crosses the
    measured cut.  Calling this helper first contracts same-side edge
    components into single cells while preserving all sites.
    """
    cells = tuple(tuple(_coerce_integer(site, "site") for site in cell) for cell in cells)
    seen = set()
    for cell in cells:
        if not cell:
            raise ValueError("Each cell must be nonempty")
        if min(cell) < circuit.cut <= max(cell):
            raise ValueError("Each cell must be wholly on one side of the cut")
        for site in cell:
            if not 0 <= site < circuit.width or site in seen:
                raise ValueError("Cells must partition the circuit")
            seen.add(site)
    if len(seen) != circuit.width:
        raise ValueError("Cells must partition the circuit")
    location = {q: i for i, cell in enumerate(cells) for q in cell}
    parent = list(range(len(cells)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in circuit.edges:
        if (a < circuit.cut) == (b < circuit.cut):
            parent[root(location[a])] = root(location[b])
    groups = {}
    for i, cell in enumerate(cells):
        groups.setdefault(root(i), []).extend(cell)
    return tuple(tuple(group) for group in groups.values())


def dense_minor_circuit(order: int):
    """Build a degree-three cell graph with an explicit ``K_order`` minor."""
    order = _coerce_integer(order, "order")
    if order < 2:
        raise ValueError("Use a minor order of at least two")
    ports = {
        (u, v): u * (order - 1) + j
        for u in range(order)
        for j, v in enumerate(x for x in range(order) if x != u)
    }
    left_count = len(ports)
    subdivided = []
    owner = [u for u in range(order) for _ in range(order - 1)]
    for u in range(order):
        chain = [ports[u, v] for v in range(order) if v != u]
        for a, b in zip(chain, chain[1:]):
            subdivided.append((a, b))
            owner.append(u)
    for u, v in combinations(range(order), 2):
        subdivided.append((ports[u, v], ports[v, u]))
        owner.append(u)
    incidences = [[] for _ in owner]
    links = []
    for i, (a, b) in enumerate(subdivided, left_count):
        for u in (a, b):
            incidences[u].append(i)
            incidences[i].append(u)
            links.append((u, i))
    assert max(map(len, incidences)) <= 3
    width, cells, actual_ports = 0, [], {}
    for c, neighbors in enumerate(incidences):
        cells.append(tuple(range(width, width + len(neighbors) + 1)))
        actual_ports.update({(c, j): width + p for p, j in enumerate(neighbors)})
        width += len(neighbors) + 1
    cut = cells[left_count][0]
    bridges = [(actual_ports[a, b], actual_ports[b, a]) for a, b in links]
    intra = [(site, cell[-1]) for cell in cells for site in cell[:-1]]
    initial = sum(1 << q for q, _ in bridges)

    for u in range(order):
        same = {c for c, g in enumerate(owner) if g == u}
        active = {min(same)}
        while True:
            more = active | {v for c in active for v in incidences[c] if v in same}
            if more == active:
                break
            active = more
        assert active == same
    contracted = {tuple(sorted((owner[a], owner[b]))) for a, b in links if owner[a] != owner[b]}
    assert contracted == set(combinations(range(order), 2))
    circuit = XXZCircuit(width, cut, tuple(intra + bridges + intra[::-1]), initial)
    return circuit, cells, order - 1


def loop_transport(order: int):
    """Build a cycle of ``2 * order`` transport cells with coherent hub routing."""
    order = _coerce_integer(order, "order")
    if order < 1:
        raise ValueError("Use at least two cells")
    b = 2 * order
    cells = tuple(tuple(range(3 * c, 3 * c + 3)) for c in range(b))
    init = sum((3 if c < order else 4) << (3 * c) for c in range(b))
    first = [(cells[i][0], cells[order + i][0]) for i in range(order)]
    second = [(cells[i][1], cells[order + (i + 1) % order][1]) for i in range(order)]
    middle = [(site, cell[2]) for cell in cells for site in cell[:2]]
    return XXZCircuit(3 * b, 3 * order, tuple(first + middle + second), init), cells


def chain_transport(cell_count: int):
    """Build an alternating-side path of width-three cells with no spectators."""
    cell_count = _coerce_integer(cell_count, "cell_count")
    if cell_count < 3:
        raise ValueError("Use at least one internal cell")
    left = list(range(0, cell_count, 2))
    right = list(range(1, cell_count, 2))
    index = {node: i for i, node in enumerate(left + right)}
    cells = tuple(tuple(range(3 * i, 3 * i + 3)) for i in range(cell_count))
    use = [0] * cell_count
    layers = [[], []]
    for link in range(cell_count - 1):
        a, b = index[link], index[link + 1]
        layers[link % 2].append((cells[a][use[a]], cells[b][use[b]]))
        use[a] += 1
        use[b] += 1
    init = sum(
        ((1 << use[i]) - 1 if i < len(left) else 4) << (3 * i)
        for i in range(cell_count)
    )
    middle = [(site, cell[2]) for cell in cells for site in cell[:2]]
    gates = tuple(layers[0] + middle + layers[1])
    return XXZCircuit(3 * cell_count, 3 * len(left), gates, init), cells


def transport_parameters(circuit: XXZCircuit, seed: int, transfer=(0.82, 1.34)):
    """Generate reproducible angles for transport-style benchmark circuits."""
    rng = np.random.default_rng(seed)
    angles = np.column_stack(
        [
            rng.uniform(0.2, 0.74, len(circuit.edges)),
            rng.uniform(-1.2, 1.2, len(circuit.edges)),
        ]
    )
    angles[list(circuit.bridges), 0] = rng.uniform(*transfer, len(circuit.bridges))
    return angles


def candidate_history_count(bridges: int, deficit: int) -> int:
    """Count raw bridge histories up to ``deficit`` (V7 enumeration size)."""
    bridges = _coerce_integer(bridges, "bridges")
    deficit = _coerce_integer(deficit, "deficit")
    if bridges < 0 or deficit < 0:
        raise ValueError("Use non-negative bridge and deficit counts")
    return sum(
        comb(bridges, flips) * comb(bridges - flips, d - 2 * flips) * 4 ** (d - 2 * flips)
        for d in range(deficit + 1)
        for flips in range(d // 2 + 1)
    )


def extended_precision_bits() -> int:
    """Return the mantissa width (including the implicit bit) of ``longdouble``.

    Linux/Colab report 64 bits (80-bit extended); Windows reports 53 bits
    because MSVC ``long double`` is IEEE float64.  Callers that need more than
    float64 on every platform should use an external high-precision path.
    """
    return np.finfo(np.longdouble).nmant + 1
