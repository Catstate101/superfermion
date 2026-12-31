"""Superfermion Extended QEC Codes - small perfect codes and bivariate bicycle qLDPC.

This module is additive: it complements ``linear.py`` (repetition, Shor,
Steane, Bacon-Shor, generic CSS) and ``topological.py`` (surface, rotated
surface, toric, 4D hypercube, colour, Floquet) without changing either.

* :class:`FourQubitCode` -- the ``[[4, 2, 2]]`` CSS error-detecting code.
* :class:`FiveQubitCode` -- the ``[[5, 1, 3]]`` non-CSS perfect code.
* :class:`BivariateBicycleCode` -- Bravyi et al. (2024) bivariate bicycle
  qLDPC codes: ``[[72, 12, 6]]``, ``[[90, 8, 10]]``, ``[[108, 8, 10]]``,
  ``[[144, 12, 12]]`` (Gross code) and ``[[288, 12, 18]]``, plus arbitrary
  custom ``(l, m, a_powers, b_powers)`` parameters.
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import superfermion as sf

from .topological import _syndrome_circuit


# ── GF(2) helpers (bitmask arithmetic; n <= a few hundred qubits) ────────────

def _masks_from_checks(
    checks: Sequence[Sequence[int]], n_data: int
) -> List[int]:
    """Turn check support lists into integer GF(2) bitmasks."""
    masks: List[int] = []
    for support in checks:
        mask = 0
        for q in support:
            qi = int(q)
            if 0 <= qi < n_data:
                mask ^= 1 << qi
        if mask:
            masks.append(mask)
    return masks


def _gf2_rank(rows: Sequence[int]) -> int:
    """Rank of a GF(2) matrix given as integer bitmask rows."""
    basis: Dict[int, int] = {}
    for x in rows:
        x = int(x)
        while x:
            pivot = x.bit_length() - 1
            if pivot in basis:
                x ^= basis[pivot]
            else:
                basis[pivot] = x
                break
    return len(basis)


def _gf2_echelon_basis(rows: Sequence[int]) -> Dict[int, int]:
    """Row-echelon basis ``{pivot_bit: row_mask}`` for reducing vectors."""
    basis: Dict[int, int] = {}
    for x in rows:
        x = int(x)
        while x:
            pivot = x.bit_length() - 1
            if pivot in basis:
                x ^= basis[pivot]
            else:
                basis[pivot] = x
                break
    return basis


def _gf2_reduce(x: int, basis: Dict[int, int]) -> int:
    """Reduce ``x`` modulo an echelon basis; returns 0 iff ``x`` is in span."""
    while x:
        pivot = x.bit_length() - 1
        if pivot in basis:
            x ^= basis[pivot]
        else:
            break
    return x


def _gf2_rref(rows: Sequence[int], n_cols: int) -> Tuple[List[int], List[int]]:
    """Reduced row echelon form over GF(2).

    Returns ``(rref_rows, pivot_columns)`` where every pivot column has a
    single 1 (in its own row).
    """
    work = [int(r) for r in rows if int(r)]
    pivot_cols: List[int] = []
    rank = 0
    for col in range(n_cols):
        bit = 1 << col
        pivot = None
        for i in range(rank, len(work)):
            if work[i] & bit:
                pivot = i
                break
        if pivot is None:
            continue
        work[rank], work[pivot] = work[pivot], work[rank]
        prow = work[rank]
        for i in range(len(work)):
            if i != rank and (work[i] & bit):
                work[i] ^= prow
        pivot_cols.append(col)
        rank += 1
        if rank == len(work):
            break
    return work[:rank], pivot_cols


def _gf2_nullspace(rows: Sequence[int], n_cols: int) -> List[int]:
    """Basis of ``{x : H x = 0}`` over GF(2), one bitmask per free column."""
    rref, pivots = _gf2_rref(rows, n_cols)
    pivot_set = set(pivots)
    basis: List[int] = []
    for free in range(n_cols):
        if free in pivot_set:
            continue
        x = 1 << free
        for row, pc in zip(rref, pivots):
            if (row >> free) & 1:
                x |= 1 << pc
        basis.append(x)
    return basis


def _greedy_reduce_weight(mask: int, stabilizer_masks: Sequence[int]) -> int:
    """Single-row stabilizer weight descent (legacy helper).

    Multiplying a logical operator by any stabilizer of the same sector
    preserves the full logical algebra (all stabilizers commute with the
    logicals of the opposite sector). This is the fast single-row pass also
    used as the descent step of :func:`_reduce_logical_weight`; it stops at a
    single-row local minimum.
    """
    return _local_descent(mask, stabilizer_masks)


def _local_descent(mask: int, stabilizer_masks: Sequence[int]) -> int:
    """Greedy single-row stabilizer descent to a local weight minimum."""
    best = int(mask)
    best_weight = best.bit_count()
    while True:
        improved = False
        for row in stabilizer_masks:
            candidate = best ^ int(row)
            weight = candidate.bit_count()
            if weight < best_weight:
                best = candidate
                best_weight = weight
                improved = True
        if not improved:
            return best


def _pair_stabilizer_masks(stabilizer_masks: Sequence[int]) -> List[int]:
    """All distinct ``row_i ^ row_j`` pair moves (bounded for huge codes)."""
    rows = [int(row) for row in stabilizer_masks]
    if len(rows) > 160:
        return []
    pairs = set()
    for i, left in enumerate(rows):
        for right in rows[i + 1:]:
            pairs.add(left ^ right)
    return list(pairs)


def _reduce_logical_weight(
    mask: int,
    stabilizer_masks: Sequence[int],
    pair_masks: Sequence[int],
    rng: random.Random,
    restarts: int = 300,
) -> int:
    """Deterministic multi-start stabilizer reduction of one logical mask.

    Starts with a single-row descent, then runs ``restarts`` seeded
    perturbations (XOR of 2-5 stabilizer rows followed by descent from the
    current best), and finishes with alternating single-row and pairwise
    stabilizer moves until no move of either size lowers the weight. The
    result is a local optimum under all single and pairwise stabilizer moves;
    it is not an exact minimum-weight solver (coset leader decoding is
    NP-hard in general).
    """
    rows = [int(row) for row in stabilizer_masks]
    if not rows:
        return int(mask)
    best = _local_descent(mask, rows)
    best_weight = best.bit_count()
    for _ in range(restarts):
        start = best
        for _ in range(rng.randint(2, 5)):
            start ^= rows[rng.randrange(len(rows))]
        candidate = _local_descent(start, rows)
        weight = candidate.bit_count()
        if weight < best_weight:
            best = candidate
            best_weight = weight
    while True:
        candidate = _local_descent(best, rows)
        candidate_weight = candidate.bit_count()
        if pair_masks:
            pair_best = candidate
            pair_weight = candidate_weight
            for pair in pair_masks:
                trial = candidate ^ pair
                weight = trial.bit_count()
                if weight < pair_weight:
                    pair_best = trial
                    pair_weight = weight
            if pair_weight < candidate_weight:
                best = pair_best
                continue
        return candidate


def _gf2_invert(matrix: Sequence[int], k: int) -> List[int]:
    """Invert a ``k x k`` GF(2) matrix given as bitmask rows."""
    rows = [int(matrix[i]) | (1 << (k + i)) for i in range(k)]
    for col in range(k):
        bit = 1 << col
        pivot = None
        for i in range(col, k):
            if rows[i] & bit:
                pivot = i
                break
        if pivot is None:
            raise ValueError("logical pairing matrix is singular")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        prow = rows[col]
        for i in range(k):
            if i != col and (rows[i] & bit):
                rows[i] ^= prow
    mask = (1 << k) - 1
    return [(row >> k) & mask for row in rows]


def _masks_to_supports(masks: Sequence[int], n_data: int) -> List[List[int]]:
    return [
        [q for q in range(n_data) if (int(mask) >> q) & 1] for mask in masks
    ]


def _css_logical_pairs(
    x_checks: Sequence[Sequence[int]],
    z_checks: Sequence[Sequence[int]],
    n_data: int,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Compute ``k`` anticommuting logical pairs for any CSS code.

    ``z_logicals`` form a basis of ``ker(H_X) / rowspace(H_Z)`` and
    ``x_logicals`` a basis of ``ker(H_Z) / rowspace(H_X)``; the X basis is then
    transformed by the inverse of the mod-2 commutation matrix so that
    ``{X_i, Z_j} = 0`` for ``i != j`` and ``1`` for ``i == j``. Finally each
    logical is weight-reduced by :func:`_reduce_logical_weight` using
    stabilizers of its own sector, which keeps the commutation relations
    unchanged.
    """
    hx = _masks_from_checks(x_checks, n_data)
    hz = _masks_from_checks(z_checks, n_data)
    rank_x = _gf2_rank(hx)
    rank_z = _gf2_rank(hz)
    k = n_data - rank_x - rank_z
    if k <= 0:
        return [], []

    # Z logicals: ker(H_X) modulo rowspace(H_Z). Keep one echelon basis
    # containing both the stabilizer row space and the selected logicals so
    # every accepted vector is independent modulo rowspace(H_Z).
    z_combined = _gf2_echelon_basis(hz)
    z_logicals: List[int] = []
    for vec in _gf2_nullspace(hx, n_data):
        r = _gf2_reduce(vec, z_combined)
        if not r:
            continue
        z_combined[r.bit_length() - 1] = r
        z_logicals.append(r)
        if len(z_logicals) == k:
            break

    # X logicals: ker(H_Z) modulo rowspace(H_X).
    x_combined = _gf2_echelon_basis(hx)
    x_logicals: List[int] = []
    for vec in _gf2_nullspace(hz, n_data):
        r = _gf2_reduce(vec, x_combined)
        if not r:
            continue
        x_combined[r.bit_length() - 1] = r
        x_logicals.append(r)
        if len(x_logicals) == k:
            break

    if len(x_logicals) != k or len(z_logicals) != k:
        raise ValueError(
            f"failed to find {k} logical operator pairs from the check matrices"
        )

    # Symplectic pairing P[i][j] = <X_i, Z_j> mod 2; P must be invertible.
    pairing: List[int] = []
    for i in range(k):
        row = 0
        for j in range(k):
            if (x_logicals[i] & z_logicals[j]).bit_count() & 1:
                row |= 1 << j
        pairing.append(row)
    inv = _gf2_invert(pairing, k)
    paired_x: List[int] = []
    for i in range(k):
        coeffs = inv[i]
        vec = 0
        for j in range(k):
            if (coeffs >> j) & 1:
                vec ^= x_logicals[j]
        paired_x.append(vec)
    x_rows = list(dict.fromkeys(hx))
    z_rows = list(dict.fromkeys(hz))
    x_pairs = _pair_stabilizer_masks(x_rows)
    z_pairs = _pair_stabilizer_masks(z_rows)
    x_rng = random.Random(0xBB10C1E5)
    z_rng = random.Random(0xBB20C1E5)
    paired_x = [
        _reduce_logical_weight(vec, x_rows, x_pairs, x_rng)
        for vec in paired_x
    ]
    z_logicals = [
        _reduce_logical_weight(vec, z_rows, z_pairs, z_rng)
        for vec in z_logicals
    ]
    return (
        _masks_to_supports(paired_x, n_data),
        _masks_to_supports(z_logicals, n_data),
    )


# ── Small codes ──────────────────────────────────────────────────────────────

class FourQubitCode:
    """The ``[[4, 2, 2]]`` CSS error-detecting code.

    Stabilizer generators are ``XXXX`` and ``ZZZZ`` on the four data qubits.
    The code encodes ``k = n - rank(H_X) - rank(H_Z) = 4 - 1 - 1 = 2`` logical
    qubits with distance 2: every single-qubit Pauli error produces a non-zero
    syndrome (it is detected), but two different single-qubit errors share a
    syndrome so the code does not correct them.

    ``stabilizers()`` and ``build()`` follow the same CSS interface as the
    other Superfermion codes, so the class works with ``QECManager`` and the
    detector / MWPM / Union-Find decoders. ``logical_operators()`` returns two
    weight-2 anticommuting pairs computed by GF(2) linear algebra.
    """

    def __init__(self):
        self.n_data = 4
        self.k = 2
        self.distance = 2
        self._logicals: Optional[
            Tuple[List[List[int]], List[List[int]]]
        ] = None

    def stabilizers(self) -> Tuple[List[List[int]], List[List[int]]]:
        """``(x_checks, z_checks)`` -- one weight-4 generator per sector."""
        return [[0, 1, 2, 3]], [[0, 1, 2, 3]]

    def logical_operators(self) -> Tuple[List[List[int]], List[List[int]]]:
        """``(x_logicals, z_logicals)`` -- ``k = 2`` weight-2 pairs."""
        if self._logicals is None:
            x_checks, z_checks = self.stabilizers()
            self._logicals = _css_logical_pairs(
                x_checks, z_checks, self.n_data
            )
        x_logicals, z_logicals = self._logicals
        return [list(v) for v in x_logicals], [list(v) for v in z_logicals]

    def build(self) -> sf.Circuit:
        """Syndrome-extraction circuit: one ancilla per stabilizer."""
        x_checks, z_checks = self.stabilizers()
        return _syndrome_circuit(self.n_data, x_checks, z_checks)


class FiveQubitCode:
    """The ``[[5, 1, 3]]`` perfect non-CSS code.

    The four independent stabilizer generators are the cyclic shifts::

        X Z Z X I
        I X Z Z X
        X I X Z Z
        Z X I X Z

    with logical operators ``X_L = XXXXX`` and ``Z_L = ZZZZZ``. The code is
    *not* CSS, so it does not expose the ``stabilizers() -> (x_checks,
    z_checks)`` interface. Instead it exposes :meth:`pauli_stabilizers` (mixed
    Pauli generators as strings) and :meth:`prepare_logical_zero`, which are
    understood by ``QECManager.run_logical_lifecycle`` for non-CSS codes.

    ``build()`` measures all four generators with one ``|+>`` ancilla each,
    applying a controlled Pauli (``CNOT`` / ``CZ`` / ``CY``) from the ancilla
    to every qubit in the generator's support, then ``H`` and measurement.
    """

    _GENERATORS = ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ")
    LOGICAL_X = "XXXXX"
    LOGICAL_Z = "ZZZZZ"
    # Clifford gates on the five data qubits mapping |00000> to the joint +1
    # eigenstate of the four generators and Z_L = ZZZZZ (logical |0_L>).
    # Synthesized by symplectic stabilizer reduction and verified with
    # deterministic Clifford simulation (all generators read 0 without error,
    # and every single-qubit Pauli maps to its analytic syndrome).
    _LOGICAL_ZERO_GATES = (
        ("h", 4),
        ("cnot", 4, 3),
        ("h", 4),
        ("sdg", 4),
        ("cnot", 4, 2),
        ("cnot", 3, 2),
        ("h", 4),
        ("h", 3),
        ("sdg", 3),
        ("h", 2),
        ("sdg", 2),
        ("cnot", 4, 1),
        ("cnot", 3, 1),
        ("cnot", 2, 1),
        ("h", 4),
        ("h", 3),
        ("h", 1),
        ("cnot", 3, 0),
        ("cnot", 2, 0),
        ("cnot", 1, 0),
        ("h", 3),
        ("h", 0),
    )

    def __init__(self):
        self.n_data = 5
        self.k = 1
        self.distance = 3

    def pauli_stabilizers(self) -> List[str]:
        """The four independent Pauli stabilizer generators as strings."""
        return list(self._GENERATORS)

    def logical_operators(self) -> Tuple[List[str], List[str]]:
        """``(x_logicals, z_logicals)`` as single Pauli strings each."""
        return [self.LOGICAL_X], [self.LOGICAL_Z]

    def prepare_logical_zero(self) -> sf.Circuit:
        """Circuit on the five data qubits preparing logical ``|0_L>``.

        The resulting state is the joint ``+1`` eigenstate of all four
        :meth:`pauli_stabilizers` and of ``ZZZZZ`` (``logical_operators()[1]``).
        """
        c = sf.Circuit(self.n_data, 0)
        for gate in self._LOGICAL_ZERO_GATES:
            name = gate[0]
            if name == "h":
                c.h(gate[1])
            elif name == "sdg":
                c.sdg(gate[1])
            elif name == "cnot":
                c.cnot(gate[1], gate[2])
            else:  # pragma: no cover - guard against table edits
                raise ValueError(f"unsupported preparation gate {name!r}")
        return c

    def build(self) -> sf.Circuit:
        """Pauli-syndrome circuit with four stabilizer-measurement ancillas."""
        generators = self.pauli_stabilizers()
        n_data = self.n_data
        n_anc = len(generators)
        c = sf.Circuit(n_data + n_anc, n_anc)
        for a, generator in enumerate(generators):
            anc = n_data + a
            c.h(anc)
            for q, pauli in enumerate(generator):
                if pauli == "X":
                    c.cnot(anc, q)
                elif pauli == "Z":
                    c.cz(anc, q)
                elif pauli == "Y":
                    c.cy(anc, q)
            c.h(anc)
            c.measure(anc, a)
        return c


# ── Bivariate Bicycle qLDPC codes (Bravyi et al., 2024) ─────────────────────

class BivariateBicycleCode:
    """Bivariate Bicycle (BB) qLDPC codes of Bravyi et al. (2024).

    The construction lives on ``F_2[x, y] / (x^l - 1, y^m - 1)`` with
    ``n = 2 l m`` data qubits: an "L" block ``0 .. lm-1`` and an "R" block
    ``lm .. 2lm-1``. With ``a_powers = (a, b, c)`` and ``b_powers = (d, e, f)``::

        A = x^a + y^b + y^c            B = y^d + x^e + x^f
        H_X = [A | B]                  H_Z = [B^T | A^T]

    This is the exact parameterisation used by
    ``deltakit_explorer.codes.BivariateBicycleCode(l, m, A_powers, B_powers)``;
    passing the same powers builds identical check matrices in the same
    row/column order.

    The five codes from the paper are available through :meth:`from_preset`
    (or the :attr:`PRESETS` mapping)::

        [[72, 12, 6]]    l=6,  m=6,  a=(3,1,2), b=(3,1,2)
        [[90, 8, 10]]    l=15, m=3,  a=(9,1,2), b=(0,2,7)
        [[108, 8, 10]]   l=9,  m=6,  a=(3,1,2), b=(3,1,2)
        [[144, 12, 12]]  l=12, m=6,  a=(3,1,2), b=(3,1,2)
        [[288, 12, 18]]  l=12, m=12, a=(3,2,7), b=(3,1,2)

    ``k = n - rank(H_X) - rank(H_Z)`` is computed exactly over GF(2) at
    construction time. Distances for the presets are the literature values
    from Bravyi et al. (2024); the distance is not recomputed here and custom
    parameters leave ``distance=None``.

    ``stabilizers()`` returns the standard Superfermion CSS interface
    ``(x_checks, z_checks)`` (each a list of data-qubit index lists), so the
    class plugs directly into ``QECManager`` and the graph-based decoders.
    ``logical_operators()`` computes ``k`` anticommuting logical pairs over
    GF(2) on first use and reduces their weight with a deterministic
    multi-start local search over stabilizer rows of the same sector (single
    and pairwise stabilizer moves; local optimality under those moves, not an
    exact minimum-weight guarantee for arbitrary parameters).

    Input validation mirrors ``deltakit_explorer``'s ``BivariateBicycleCode``:
    powers must lie in ``[0, l)`` / ``[0, m)``, the two x powers in ``B`` and
    the two y powers in ``A`` must be distinct, and at most one of the six
    powers may be zero.
    """

    PRESETS: Dict[str, Tuple[int, int, Tuple[int, int, int], Tuple[int, int, int], int]] = {
        "[[72,12,6]]": (6, 6, (3, 1, 2), (3, 1, 2), 6),
        "[[90,8,10]]": (15, 3, (9, 1, 2), (0, 2, 7), 10),
        "[[108,8,10]]": (9, 6, (3, 1, 2), (3, 1, 2), 10),
        "[[144,12,12]]": (12, 6, (3, 1, 2), (3, 1, 2), 12),
        "[[288,12,18]]": (12, 12, (3, 2, 7), (3, 1, 2), 18),
    }

    _PRESET_ALIASES = {
        "gross": "[[144,12,12]]",
        "gross_code": "[[144,12,12]]",
        "72": "[[72,12,6]]",
        "90": "[[90,8,10]]",
        "108": "[[108,8,10]]",
        "144": "[[144,12,12]]",
        "288": "[[288,12,18]]",
    }

    def __init__(
        self,
        l: int = 6,
        m: int = 6,
        a_powers: Sequence[int] = (3, 1, 2),
        b_powers: Sequence[int] = (3, 1, 2),
        distance: Optional[int] = None,
    ):
        for label, value in (("l", l), ("m", m)):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or int(value) < 1
            ):
                raise ValueError(
                    f"BivariateBicycleCode needs an integer {label} >= 1, "
                    f"got {value!r}"
                )
        l = int(l)
        m = int(m)
        a = self._validate_powers("a_powers", a_powers)
        b = self._validate_powers("b_powers", b_powers)
        self._validate_power_ranges(l, m, a, b)

        lm = l * m
        n = 2 * lm
        a_mat = np.zeros((lm, lm), dtype=np.int64)
        b_mat = np.zeros((lm, lm), dtype=np.int64)

        def add_x_power(mat: np.ndarray, power: int) -> None:
            shift = power % l
            for i in range(l):
                row_base = i * m
                col_base = ((i + shift) % l) * m
                for j in range(m):
                    mat[row_base + j, col_base + j] ^= 1

        def add_y_power(mat: np.ndarray, power: int) -> None:
            shift = power % m
            for i in range(l):
                base = i * m
                for j in range(m):
                    mat[base + j, base + (j + shift) % m] ^= 1

        # A = x^a + y^b + y^c ; B = y^d + x^e + x^f
        add_x_power(a_mat, a[0])
        add_y_power(a_mat, a[1])
        add_y_power(a_mat, a[2])
        add_y_power(b_mat, b[0])
        add_x_power(b_mat, b[1])
        add_x_power(b_mat, b[2])

        hx = np.hstack([a_mat, b_mat]) % 2
        hz = np.hstack([b_mat.T, a_mat.T]) % 2

        self.l = l
        self.m = m
        self.n = n
        self.n_data = n
        self.a_powers = a
        self.b_powers = b
        self.distance = distance
        self._Hx = hx.astype(np.uint8)
        self._Hz = hz.astype(np.uint8)
        self._x_checks: List[List[int]] = [
            np.flatnonzero(row).astype(int).tolist() for row in hx
        ]
        self._z_checks: List[List[int]] = [
            np.flatnonzero(row).astype(int).tolist() for row in hz
        ]
        self._rank_x = _gf2_rank(_masks_from_checks(self._x_checks, n))
        self._rank_z = _gf2_rank(_masks_from_checks(self._z_checks, n))
        self.k = n - self._rank_x - self._rank_z
        self._logicals: Optional[
            Tuple[List[List[int]], List[List[int]]]
        ] = None

    @staticmethod
    def _validate_power_ranges(
        l: int,
        m: int,
        a: Tuple[int, int, int],
        b: Tuple[int, int, int],
    ) -> None:
        """Enforce the Bravyi et al. (2024) parameter constraints."""
        if sum(1 for value in (*a, *b) if value == 0) > 1:
            raise ValueError(
                "at most one of the six exponents may be zero "
                f"(got a_powers={a}, b_powers={b})"
            )
        for label, value in (
            ("a_powers[0] (x power)", a[0]),
            ("b_powers[1] (x power)", b[1]),
            ("b_powers[2] (x power)", b[2]),
        ):
            if not 0 <= value < l:
                raise ValueError(
                    f"{label} must satisfy 0 <= power < l={l}, got {value}"
                )
        if b[1] == b[2]:
            raise ValueError(
                f"x powers in b_powers must be distinct, got {b[1]} and {b[2]}"
            )
        for label, value in (
            ("a_powers[1] (y power)", a[1]),
            ("a_powers[2] (y power)", a[2]),
            ("b_powers[0] (y power)", b[0]),
        ):
            if not 0 <= value < m:
                raise ValueError(
                    f"{label} must satisfy 0 <= power < m={m}, got {value}"
                )
        if a[1] == a[2]:
            raise ValueError(
                f"y powers in a_powers must be distinct, got {a[1]} and {a[2]}"
            )

    @staticmethod
    def _validate_powers(
        name: str, powers: Sequence[int]
    ) -> Tuple[int, int, int]:
        try:
            values = list(powers)
        except TypeError as exc:
            raise ValueError(f"{name} must be a sequence of 3 integers") from exc
        if len(values) != 3:
            raise ValueError(
                f"{name} must contain exactly 3 exponents "
                f"(A = x^a + y^b + y^c, B = y^d + x^e + x^f), got {values!r}"
            )
        out: List[int] = []
        for value in values:
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, np.integer)
            ):
                raise ValueError(
                    f"{name} exponents must be integers, got {value!r}"
                )
            if int(value) < 0:
                raise ValueError(
                    f"{name} exponents must be non-negative, got {value!r}"
                )
            out.append(int(value))
        return out[0], out[1], out[2]

    @classmethod
    def from_preset(cls, name: str) -> "BivariateBicycleCode":
        """Build one of the five Bravyi et al. (2024) preset codes.

        ``name`` accepts a preset key such as ``"[[144,12,12]]"``, the alias
        ``"gross"``, or the numeric shorthand ``"144"``.
        """
        key = str(name).strip()
        if key not in cls.PRESETS:
            key = cls._PRESET_ALIASES.get(key.lower(), key)
        if key not in cls.PRESETS:
            available = ", ".join(cls.PRESETS)
            raise ValueError(
                f"Unknown bivariate bicycle preset {name!r}; "
                f"available: {available}"
            )
        l, m, a, b, distance = cls.PRESETS[key]
        return cls(l, m, a, b, distance=distance)

    @classmethod
    def preset_names(cls) -> List[str]:
        """The five preset identifiers, smallest code first."""
        return list(cls.PRESETS)

    def parity_check_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        """``(H_X, H_Z)`` as fresh uint8 arrays (copies)."""
        return self._Hx.copy(), self._Hz.copy()

    def stabilizers(self) -> Tuple[List[List[int]], List[List[int]]]:
        """``(x_checks, z_checks)`` -- rows of ``H_X`` and ``H_Z`` as supports."""
        return (
            [list(check) for check in self._x_checks],
            [list(check) for check in self._z_checks],
        )

    def logical_operators(self) -> Tuple[List[List[int]], List[List[int]]]:
        """``(x_logicals, z_logicals)`` -- ``k`` anticommuting pairs.

        Computed on first call from the parity-check matrices over GF(2):
        Z logicals span ``ker(H_X) / rowspace(H_Z)``, X logicals span
        ``ker(H_Z) / rowspace(H_X)``, the X basis is transformed so that
        ``X_i`` anticommutes only with ``Z_i``, and each logical is greedily
        weight-reduced by stabilizers of its own sector.
        """
        if self._logicals is None:
            self._logicals = _css_logical_pairs(
                self._x_checks, self._z_checks, self.n_data
            )
        x_logicals, z_logicals = self._logicals
        return [list(v) for v in x_logicals], [list(v) for v in z_logicals]

    def build(self) -> sf.Circuit:
        """Syndrome-extraction circuit measuring every X and Z check."""
        x_checks, z_checks = self.stabilizers()
        return _syndrome_circuit(self.n_data, x_checks, z_checks)
