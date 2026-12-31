"""Pure-Python stabilizer trajectory simulator for mid-circuit circuits.

The Rust stabilizer tableau (``crates/sf-ir/src/stabilizer.rs``) evolves a
Clifford state and samples terminal measurements in one pass; it treats
``MEASURE`` and ``RESET`` as no-ops because it has no per-shot feedback loop.
``method='stabilizer'`` therefore used to reject every dynamic circuit even
though the simulation is conceptually cheap: a stabilizer state stays a
stabilizer state under Clifford gates, measurement and reset.

This module implements the per-shot replay with an Aaronson-Gottesman
tableau (``2*n`` rows: the first ``n`` destabilizers, the next ``n``
stabilizer generators).  Each row stores two Python-int bitmasks ``X``/``Z``
and a phase exponent ``p`` in ``Z/4`` so row multiplication is exact::

    P = i**p * prod_q X_q**x_q Z_q**z_q

``measure_z`` collapses the state exactly like the statevector trajectory
engine: a random outcome when some stabilizer anticommutes with ``Z_a``,
the deterministic eigenvalue otherwise.  ``RESET`` is a Z measurement
followed by an X correction.  Classical register bits are tracked per shot
so ``c_if`` feed-forward and conditional measurements/resets work.

The simulator is intentionally independent of Rust: it works on the same
``circuit._gates`` records the other devices see, supports up to the same
4096-qubit tableau cap as ``_run_stabilizer`` (checked by the caller), and
returns little-endian count keys (qubit ``q`` is bit ``q`` of the integer
whose zero-padded binary string is the key) to match every other path.
"""

from __future__ import annotations

import math

import numpy as np


class StabilizerTableau:
    """Aaronson-Gottesman tableau with exact mod-4 phase tracking."""

    __slots__ = ("n", "x", "z", "p")

    def __init__(self, n: int) -> None:
        self.n = n
        # Rows 0..n-1: destabilizers X_i.  Rows n..2n-1: stabilizers Z_i.
        self.x = [0] * (2 * n)
        self.z = [0] * (2 * n)
        self.p = [0] * (2 * n)
        for i in range(n):
            self.x[i] = 1 << i
            self.z[n + i] = 1 << i

    # ── Single-qubit Clifford conjugations ──────────────────────────

    def h(self, a: int) -> None:
        bit = 1 << a
        x, z, p = self.x, self.z, self.p
        for i in range(len(x)):
            xa = x[i] & bit
            za = z[i] & bit
            if xa and za:
                p[i] ^= 2
            if bool(xa) != bool(za):
                x[i] ^= bit
                z[i] ^= bit

    def x_gate(self, a: int) -> None:
        bit = 1 << a
        x, z, p = self.x, self.z, self.p
        for i in range(len(x)):
            if z[i] & bit:
                p[i] ^= 2

    def z_gate(self, a: int) -> None:
        bit = 1 << a
        x, p = self.x, self.p
        for i in range(len(x)):
            if x[i] & bit:
                p[i] ^= 2

    def y_gate(self, a: int) -> None:
        bit = 1 << a
        x, z, p = self.x, self.z, self.p
        for i in range(len(x)):
            if bool(x[i] & bit) != bool(z[i] & bit):
                p[i] ^= 2

    def s(self, a: int) -> None:
        bit = 1 << a
        x, z, p = self.x, self.z, self.p
        for i in range(len(x)):
            if x[i] & bit:
                z[i] ^= bit
                p[i] = (p[i] + 1) & 3

    def sdg(self, a: int) -> None:
        bit = 1 << a
        x, z, p = self.x, self.z, self.p
        for i in range(len(x)):
            if x[i] & bit:
                z[i] ^= bit
                p[i] = (p[i] - 1) & 3

    def cnot(self, c: int, t: int) -> None:
        bit_c = 1 << c
        bit_t = 1 << t
        x, z = self.x, self.z
        for i in range(len(x)):
            if x[i] & bit_c:
                x[i] ^= bit_t
            if z[i] & bit_t:
                z[i] ^= bit_c

    def cz(self, a: int, b: int) -> None:
        self.h(b)
        self.cnot(a, b)
        self.h(b)

    def cy(self, c: int, t: int) -> None:
        # CY = (I ⊗ S) CX (I ⊗ S†)
        self.sdg(t)
        self.cnot(c, t)
        self.s(t)

    def swap(self, a: int, b: int) -> None:
        self.cnot(a, b)
        self.cnot(b, a)
        self.cnot(a, b)

    def sx(self, a: int) -> None:
        # sqrt(X) = H S H (the global phase is irrelevant for conjugation).
        self.h(a)
        self.s(a)
        self.h(a)

    def sxdg(self, a: int) -> None:
        self.h(a)
        self.sdg(a)
        self.h(a)

    def ecr(self, a: int, b: int) -> None:
        # ECR = S_a · M_b · CX(a,b) · X_a with M_b = e^{-iπ/4} sqrt(X_b)
        # (matching Circuit.to_qasm3's stdgates definition up to global phase).
        self.s(a)
        self.sx(b)
        self.cnot(a, b)
        self.x_gate(a)

    def iswap(self, a: int, b: int) -> None:
        # iSWAP = SWAP · CZ · (S ⊗ S) up to global phase.
        self.swap(a, b)
        self.cz(a, b)
        self.s(a)
        self.s(b)

    # ── Measurement ─────────────────────────────────────────────────

    def measure_z(self, a: int, rng: np.random.Generator) -> int:
        """Measure qubit ``a`` in the Z basis, collapse, return 0/1."""
        bit = 1 << a
        n = self.n
        x, z, p = self.x, self.z, self.p
        pivot = -1
        for r in range(n, 2 * n):
            if x[r] & bit:
                pivot = r
                break
        if pivot >= 0:
            # Random outcome (probability 1/2); collapse onto Z_a.
            outcome = int(rng.integers(0, 2))
            xp, zp, pp = x[pivot], z[pivot], p[pivot]
            d = pivot - n
            for i in range(2 * n):
                if i == pivot or i == d:
                    continue
                if x[i] & bit:
                    xi, zi = x[i], z[i]
                    p[i] = (p[i] + pp + 2 * (zi & xp).bit_count()) & 3
                    x[i] = xi ^ xp
                    z[i] = zi ^ zp
            # The paired destabilizer takes the old stabilizer generator; the
            # stabilizer slot becomes Z_a with the measured sign.
            x[d], z[d], p[d] = xp, zp, pp
            x[pivot] = 0
            z[pivot] = bit
            p[pivot] = outcome << 1
            return outcome

        # Deterministic: Z_a is in the stabilizer group.  Its coefficient on
        # stabilizer row i is the symplectic pairing with destabilizer row i,
        # which is just bit a of destabilizer row i's X mask.  Multiply the
        # selected stabilizer rows to recover the sign relative to +Z_a.
        rx = rz = rp = 0
        for i in range(n):
            if x[i] & bit:
                sx, sz, sp = x[n + i], z[n + i], p[n + i]
                rp = (rp + sp + 2 * (rz & sx).bit_count()) & 3
                rx ^= sx
                rz ^= sz
        # rx is 0 and rz is bit for a valid stabilizer state; rp is 0 (+Z_a)
        # or 2 (-Z_a).
        return (rp >> 1) & 1

    def reset_z(self, a: int, rng: np.random.Generator) -> None:
        if self.measure_z(a, rng):
            self.x_gate(a)


# Gate dispatch: (method name, number of qubits).  Aliases map to the same
# Clifford action; anything outside the list raises the same clean
# non-Clifford RuntimeError as method='stabilizer' on a static circuit.
# Parameterised gates are classified by angle and lowered to primitive
# Clifford conjugations (all decompositions checked against
# Circuit.to_unitary up to global phase).
_TWO_QUBIT = {
    "CNOT": "cnot",
    "CX": "cnot",
    "CZ": "cz",
    "CY": "cy",
    "SWAP": "swap",
    "ISWAP": "iswap",
    "ECR": "ecr",
}
_ONE_QUBIT = {
    "H": "h",
    "X": "x_gate",
    "Y": "y_gate",
    "Z": "z_gate",
    "S": "s",
    "SDG": "sdg",
    "SX": "sx",
    "SXDG": "sxdg",
}
_NOOP = {"ID", "I", "BARRIER"}

_PI = math.pi
_HALF_PI = math.pi / 2.0
_ANGLE_TOL = 1e-9
_MATRIX_TOL = 1e-8

# Single-qubit matrices matched up to global phase for opaque UNITARY / U3
# records.  Order is only for determinism; all nine operators are distinct.
_SINGLE_QUBIT_CLIFFORD_MATS = (
    ("I", (), np.eye(2, dtype=complex)),
    ("X", ("x_gate",), np.array([[0, 1], [1, 0]], dtype=complex)),
    ("Y", ("y_gate",), np.array([[0, -1j], [1j, 0]], dtype=complex)),
    ("Z", ("z_gate",), np.array([[1, 0], [0, -1]], dtype=complex)),
    ("H", ("h",), np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2.0)),
    ("S", ("s",), np.diag([1.0, 1j]).astype(complex)),
    ("SDG", ("sdg",), np.diag([1.0, -1j]).astype(complex)),
    (
        "SX",
        ("sx",),
        np.array([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]], dtype=complex),
    ),
    (
        "SXDG",
        ("sxdg",),
        np.array([[0.5 - 0.5j, 0.5 + 0.5j], [0.5 + 0.5j, 0.5 - 0.5j]], dtype=complex),
    ),
)

_CONTROLLED_PAULI = {
    "I": None,
    "X": "cnot",
    "Y": "cy",
    "Z": "cz",
}


def _as_float(value) -> float | None:
    """Return a finite real float for a gate parameter, or None."""
    if hasattr(value, "value"):
        value = value.value
    if np.iscomplexobj(value):
        c = complex(value)
        if abs(c.imag) > 1e-12:
            return None
        value = c.real
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _quarter_turns(theta: float) -> int | None:
    """Nearest k mod 4 with theta == k*pi/2, or None when not Clifford."""
    turns = theta / _HALF_PI
    k = int(round(turns))
    if abs(turns - k) <= _ANGLE_TOL:
        return k % 4
    return None


def _pi_turns(theta: float) -> int | None:
    """Nearest k mod 4 with theta == k*pi, or None."""
    turns = theta / _PI
    k = int(round(turns))
    if abs(turns - k) <= _ANGLE_TOL:
        return k % 4
    return None


def _rzz_ops(a: int, b: int, k: int) -> list[tuple]:
    if k == 0:
        return []
    if k == 2:
        return [("z_gate", a), ("z_gate", b)]
    return [
        ("cnot", a, b),
        ("s" if k == 1 else "sdg", b),
        ("cnot", a, b),
    ]


def _rxx_ops(a: int, b: int, k: int) -> list[tuple]:
    if k == 0:
        return []
    return [("h", a), ("h", b)] + _rzz_ops(a, b, k) + [("h", a), ("h", b)]


def _ryy_ops(a: int, b: int, k: int) -> list[tuple]:
    if k == 0:
        return []
    return (
        [("sdg", a), ("sdg", b), ("h", a), ("h", b)]
        + _rzz_ops(a, b, k)
        + [("h", a), ("h", b), ("s", a), ("s", b)]
    )


def _match_single_qubit_clifford(matrix) -> tuple[str, ...] | None:
    """Primitive method sequence for a 2x2 Clifford matrix, up to phase."""
    try:
        arr = np.asarray(matrix, dtype=complex)
    except (TypeError, ValueError):
        return None
    if arr.shape != (2, 2):
        return None
    for _label, methods, ref in _SINGLE_QUBIT_CLIFFORD_MATS:
        idx = np.unravel_index(np.argmax(np.abs(ref)), ref.shape)
        if abs(ref[idx]) < 1e-15:
            continue
        phase = arr[idx] / ref[idx]
        if abs(phase) < 1e-15:
            continue
        phase /= abs(phase)
        if np.max(np.abs(arr - phase * ref)) <= _MATRIX_TOL:
            return methods
    return None


def _u3_matrix(params) -> np.ndarray | None:
    vals = [_as_float(p) for p in tuple(params)[:3]]
    while len(vals) < 3:
        vals.append(0.0)
    if any(v is None for v in vals):
        return None
    theta, phi, lam = vals
    ct = math.cos(theta / 2.0)
    st = math.sin(theta / 2.0)
    return np.array(
        [
            [ct, -np.exp(1j * lam) * st],
            [np.exp(1j * phi) * st, np.exp(1j * (phi + lam)) * ct],
        ],
        dtype=complex,
    )


def _cu_ops(qubits: list[int], params) -> list[tuple] | None:
    """Lower ``CU(theta, phi, lambda, gamma)`` when e^{i gamma}U3 is Pauli."""
    vals = [_as_float(p) for p in tuple(params)[:4]]
    while len(vals) < 4:
        vals.append(0.0)
    if any(v is None for v in vals):
        return None
    theta, phi, lam, gamma = vals
    u3 = _u3_matrix((theta, phi, lam))
    if u3 is None:
        return None
    block = np.exp(1j * gamma) * u3
    ctrl, targ = qubits[0], qubits[1]
    paulis = (
        ("I", np.eye(2, dtype=complex)),
        ("X", np.array([[0, 1], [1, 0]], dtype=complex)),
        ("Y", np.array([[0, -1j], [1j, 0]], dtype=complex)),
        ("Z", np.array([[1, 0], [0, -1]], dtype=complex)),
    )
    # diag(1, c) on the control realises scalar phase c on the |1> branch.
    phases = (
        (1.0, None),
        (-1.0, "z_gate"),
        (1j, "s"),
        (-1j, "sdg"),
    )
    for pname, pmat in paulis:
        for scale, phase_method in phases:
            if np.max(np.abs(block - scale * pmat)) <= _MATRIX_TOL:
                ops: list[tuple] = []
                method = _CONTROLLED_PAULI[pname]
                if method is not None:
                    ops.append((method, ctrl, targ))
                if phase_method is not None:
                    ops.append((phase_method, ctrl))
                return ops
    return None


def _require_arity(name: str, qubits: list[int], expected: int) -> None:
    if len(qubits) != expected:
        noun = "qubit" if expected == 1 else "qubits"
        raise RuntimeError(
            f"Gate {name} expects {expected} {noun}, got {len(qubits)}"
        )


def _gate_ops(
    name: str,
    qubits: list[int],
    params=(),
    matrix=None,
) -> list[tuple] | None:
    """Return primitive tableau operations for a gate, or None if unsupported.

    A wrong qubit count for a known gate family raises RuntimeError.  An
    unsupported/non-Clifford operation returns None so the caller can emit the
    same ``non-Clifford`` error as the static path.
    """
    name = name.upper()
    params = tuple(params or ())
    if name in _NOOP:
        return []
    if name in _ONE_QUBIT:
        _require_arity(name, qubits, 1)
        return [(_ONE_QUBIT[name], qubits[0])]
    if name in _TWO_QUBIT:
        _require_arity(name, qubits, 2)
        return [(_TWO_QUBIT[name], qubits[0], qubits[1])]

    if name in ("RX", "RY", "RZ", "P", "R1", "U1"):
        _require_arity(name, qubits, 1)
        vals = [_as_float(p) for p in params[:1]]
        while len(vals) < 1:
            vals.append(0.0)
        if vals[0] is None:
            return None
        k = _quarter_turns(vals[0])
        if k is None:
            return None
        q = qubits[0]
        if name == "RX":
            methods = (None, "sx", "x_gate", "sxdg")[k]
            return [] if methods is None else [(methods, q)]
        if name == "RY":
            seqs = (
                (),
                ("sdg", "sx", "s"),
                ("sdg", "x_gate", "s"),
                ("sdg", "sxdg", "s"),
            )
            return [(m, q) for m in seqs[k]]
        methods = (None, "s", "z_gate", "sdg")[k]
        return [] if methods is None else [(methods, q)]

    if name in ("RZZ", "RXX", "RYY"):
        _require_arity(name, qubits, 2)
        vals = [_as_float(p) for p in params[:1]]
        while len(vals) < 1:
            vals.append(0.0)
        if vals[0] is None:
            return None
        k = _quarter_turns(vals[0])
        if k is None:
            return None
        a, b = qubits[0], qubits[1]
        if name == "RZZ":
            return _rzz_ops(a, b, k)
        if name == "RXX":
            return _rxx_ops(a, b, k)
        return _ryy_ops(a, b, k)

    if name == "CP":
        _require_arity(name, qubits, 2)
        vals = [_as_float(p) for p in params[:1]]
        while len(vals) < 1:
            vals.append(0.0)
        if vals[0] is None:
            return None
        k = _pi_turns(vals[0])
        if k is None:
            return None
        return [("cz", qubits[0], qubits[1])] if k % 2 else []

    if name in ("CRX", "CRY", "CRZ"):
        _require_arity(name, qubits, 2)
        vals = [_as_float(p) for p in params[:1]]
        while len(vals) < 1:
            vals.append(0.0)
        if vals[0] is None:
            return None
        k = _pi_turns(vals[0])
        if k is None:
            return None
        ctrl, targ = qubits[0], qubits[1]
        if k == 0:
            return []
        if k == 2:
            return [("z_gate", ctrl)]
        controlled = {"CRX": "cnot", "CRY": "cy", "CRZ": "cz"}[name]
        ops = [(controlled, ctrl, targ)]
        ops.append(("sdg" if k == 1 else "s", ctrl))
        return ops

    if name in ("CU", "CU3"):
        _require_arity(name, qubits, 2)
        return _cu_ops(qubits, params)

    if name in ("U", "U3"):
        _require_arity(name, qubits, 1)
        mat = _u3_matrix(params)
        if mat is None:
            return None
        methods = _match_single_qubit_clifford(mat)
        if methods is None:
            return None
        return [(m, qubits[0]) for m in methods]

    if name == "UNITARY":
        if len(qubits) != 1 or matrix is None:
            return None
        methods = _match_single_qubit_clifford(matrix)
        if methods is None:
            return None
        return [(m, qubits[0]) for m in methods]

    return None


def stabilizer_gate_supported(
    name: str,
    qubits: list[int],
    params=(),
    matrix=None,
) -> bool:
    """True when the Python tableau can apply ``name`` with these arguments."""
    try:
        return _gate_ops(name, qubits, params, matrix) is not None
    except (RuntimeError, TypeError, ValueError):
        return False


def _non_clifford_error(name: str) -> RuntimeError:
    return RuntimeError(
        f"Circuit contains non-Clifford gate '{name}' — cannot use "
        "method='stabilizer'.\n"
        "  Use method='statevector' or method='mps' instead."
    )


def _validate_gate(
    name: str,
    qubits: list[int],
    params=(),
    matrix=None,
) -> None:
    ops = _gate_ops(name, qubits, params, matrix)
    if ops is None:
        raise _non_clifford_error(name)


def _apply_gate(
    tab: StabilizerTableau,
    name: str,
    qubits: list[int],
    params=(),
    matrix=None,
) -> None:
    ops = _gate_ops(name, qubits, params, matrix)
    if ops is None:
        raise _non_clifford_error(name)
    for op in ops:
        method = getattr(tab, op[0])
        method(*op[1:])


def simulate_dynamic_stabilizer(circuit, shots: int, seed: int) -> dict[str, int]:
    """Run ``shots`` trajectories of a Clifford+measure/reset circuit.

    Returns a dict mapping little-endian bitstring keys to counts, matching
    the Rust trajectory engine's convention: qubit ``q`` is bit ``q`` of the
    integer whose zero-padded binary string is the key (so the rightmost
    character is qubit 0).
    """
    circuit._ensure_gates()
    gates = circuit._gates
    n_qubits = int(circuit.n_qubits)
    n_cbits = int(circuit.n_cbits)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    counts: dict[str, int] = {}

    # Pre-validate gates once so a non-Clifford gate fails on shot 0 instead
    # of after burning through trajectories.
    for g in gates:
        name = g.name.upper()
        if name in ("MEASURE", "RESET"):
            continue
        _validate_gate(
            name,
            g.qubits,
            getattr(g, "params", ()),
            getattr(g, "matrix", None),
        )

    for _ in range(shots):
        tab = StabilizerTableau(n_qubits)
        creg = [0] * max(n_cbits, 1)
        for g in gates:
            cond = g.condition
            if cond is not None:
                cbit, value = cond
                if creg[cbit] != value:
                    continue
            name = g.name.upper()
            if name == "MEASURE":
                q = g.qubits[0]
                outcome = tab.measure_z(q, rng)
                cbit = g.classical_bits[0] if g.classical_bits else q
                if cbit < len(creg):
                    creg[cbit] = outcome
            elif name == "RESET":
                tab.reset_z(g.qubits[0], rng)
            else:
                _apply_gate(
                    tab,
                    name,
                    g.qubits,
                    getattr(g, "params", ()),
                    getattr(g, "matrix", None),
                )

        # Sample the final Z basis state of every qubit, like the Rust
        # trajectory engine.  Already-measured qubits return deterministically.
        value = 0
        for q in range(n_qubits):
            if tab.measure_z(q, rng):
                value |= 1 << q
        key = format(value, f"0{n_qubits}b")
        counts[key] = counts.get(key, 0) + 1

    return counts
