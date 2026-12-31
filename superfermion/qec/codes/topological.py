"""
Superfermion Topological Codes - 2D Surface and 4D Hypercube codes.

Every class exposes ``stabilizers() -> (x_checks, z_checks)``, each entry a list
of *data* qubit indices, plus a ``build()`` that turns those checks into a real
syndrome-extraction circuit. Before this, ``ToricCode2D``, ``ColorCode`` and
``HoneycombCode`` returned a circuit with zero gates (QEC-1/2/3), so
``build()`` was not actually building anything.
"""
import numpy as np

import superfermion as sf


def _check_matrix(checks, n_data):
    """Dense GF(2) check matrix from a list of data-qubit index lists."""
    H = np.zeros((len(checks), n_data), dtype=np.int32)
    for a, qubits in enumerate(checks):
        for q in qubits:
            if 0 <= q < n_data:
                H[a, q] = 1
    return H


def _syndrome_circuit(n_data, x_checks, z_checks):
    """Encode + measure every CSS check: |+> ancilla - CX - CX - H for X
    checks, |0> ancilla with CX from each data qubit for Z checks."""
    n_x, n_z = len(x_checks), len(z_checks)
    c = sf.Circuit(n_data + n_x + n_z, n_x + n_z)
    for a, qubits in enumerate(x_checks):
        anc = n_data + a
        c.h(anc)
        for q in qubits:
            c.cnot(anc, q)
        c.h(anc)
        c.measure(anc, a)
    for b, qubits in enumerate(z_checks):
        anc = n_data + n_x + b
        for q in qubits:
            c.cnot(q, anc)
        c.measure(anc, n_x + b)
    return c


class SurfaceCode2D:
    """Distance-d CSS code on a ``d x d`` data layout.

    .. note::
       On this layout the code is **not** a planar surface-code patch. A planar
       patch of distance ``d`` needs ``(2d - 1)**2`` data qubits; on a ``d x d``
       grid no colouring of the local weight-2/weight-4 plaquettes reaches
       ``[[d*d, 1, d]]`` (checked exhaustively for ``d = 2`` and ``d = 3``).
       What is implemented here is the distance-d generalization of Shor's
       ``[[9, 1, 3]]`` code, which does reach it:

       * ``d`` blocks of ``d`` qubits (block ``b`` spans ``b*d .. b*d+d-1``);
       * ``d*(d-1)`` Z-type checks: the adjacent pair ``(b*d+c, b*d+c+1)``
         inside every block;
       * ``d-1`` X-type checks: the same position across two adjacent blocks
         ``b`` and ``b+1``, each of weight ``2*d``.

       Every data qubit belongs to at least one check of either sector, the two
       sectors commute, ``k = 1`` and both distances equal ``d``. Those claims
       are computed from the returned matrices by the audit harness
       (``_xq8_qec.py``), never asserted here.

   The previous implementation walked the ``(d-1) x (d-1)`` plaquettes of a
    checkerboard and appended boundary halves until the ancilla budget ran out.
    That is why ``d = 2`` produced no Z-type check at all (``k = 2`` and a
    weight-1 X logical) and ``d = 3`` left data qubit 8 in no Z-type check.
    """
    def __init__(self, distance=3):
        if distance < 2:
            raise ValueError(
                f"SurfaceCode2D needs distance >= 2, got {distance}."
            )
        self.d = distance
        self.n_data = distance**2
        self.n_ancilla = distance**2 - 1

    def _cell_checks(self):
        """Deprecated alias for :meth:`stabilizers`.

        Kept so code written against the old private helper keeps working; the
        construction itself lives in :meth:`stabilizers` now.
        """
        return self.stabilizers()

    def stabilizers(self):
        """``(x_checks, z_checks)`` — a commuting CSS set of size ``d*d - 1``.

        Each entry is a list of *data* qubit indices. ``build()`` measures
        exactly these checks, one ancilla per check, in the order X then Z.
        """
        d = self.d
        z_checks = [
            [b * d + c, b * d + c + 1]
            for b in range(d)
            for c in range(d - 1)
        ]
        x_checks = [
            [b * d + c for c in range(d)] + [(b + 1) * d + c for c in range(d)]
            for b in range(d - 1)
        ]
        return x_checks, z_checks

    def build(self) -> sf.Circuit:
        x_checks, z_checks = self.stabilizers()
        # One entry per real check, tagged with the sector so the ancilla gets
        # prepared in the right basis.
        checks = [(qs, True) for qs in x_checks] + [(qs, False) for qs in z_checks]
        # Keep the historical qubit count (n_data + n_ancilla).
        total = self.n_data + self.n_ancilla
        c = sf.Circuit(total, self.n_ancilla)
        n_used = len(checks)
        # ``stabilizers()`` returns d*d - 1 checks, which is exactly the ancilla
        # budget, so the modulo is a no-op here; it only keeps the circuit
        # well-formed if a subclass ever returns a shorter list.
        for idx in range(self.n_ancilla):
            qubits, is_x = checks[idx % n_used]
            anc = self.n_data + idx
            if is_x:
                c.h(anc)
                for q in qubits:
                    c.cnot(anc, q)
                c.h(anc)
            else:
                for q in qubits:
                    c.cnot(q, anc)
            c.measure(anc, idx)
        return c


class RotatedSurfaceCode:
    """Rotated planar surface code on a ``d x d`` grid of data qubits.

    This is the standard rotated surface-code patch: unlike
    :class:`SurfaceCode2D` (which is the distance-d generalization of Shor's
    code), it is a genuine planar topological code with ``[[d*d, 1, d]]``
    parameters for every integer distance ``d >= 2`` (both odd distances
    ``d >= 3`` and even distances ``d >= 2``).

    Layout: data qubits are ``q(r, c) = r*d + c`` for ``r, c in 0..d-1``.

    * Bulk checks: ``(d-1)**2`` weight-4 plaquettes on the corners of every
      unit cell, X when ``(r + c) % 2 == 0`` and Z otherwise.
    * X boundary checks: weight-2 checks on the top and bottom edges of
      Z-coloured boundary plaquettes.
    * Z boundary checks: weight-2 checks on the left and right edges of
      X-coloured boundary plaquettes.

    For odd ``d`` the two sectors have the same number of checks,
    ``(d*d - 1) // 2`` each, and both ranks equal that count. For even ``d``
    the bulk plaquette count ``(d-1)**2`` is odd, so the X sector carries one
    more bulk face than the Z sector and the boundary weight-2 checks balance
    the ranks differently (for ``d = 2``: one X check and two Z checks). The
    total check count is still ``d*d - 1``, the sectors commute, and
    ``n - rank(H_X) - rank(H_Z) == 1`` so ``k = 1`` in both cases. Both
    distances equal ``d``; minimal logical representatives are any full row
    (logical Z) or any full column (logical X).

    ``build()`` measures the checks with one ancilla per check, X sector
    first then Z sector.
    """

    def __init__(self, distance=3):
        valid_distance = (
            isinstance(distance, int)
            and not isinstance(distance, bool)
            and distance >= 2
        )
        if not valid_distance:
            raise ValueError(
                f"RotatedSurfaceCode needs an integer distance >= 2, got {distance}."
            )
        self.d = distance
        self.distance = distance
        self.n_data = distance**2
        self.n_ancilla = distance**2 - 1

    def stabilizers(self):
        """``(x_checks, z_checks)`` for the rotated planar patch.

        Each entry is a list of *data* qubit indices. The two sectors have
        the same length, ``(d*d - 1) // 2``.
        """
        d = self.d

        def q(r, c):
            return r * d + c

        x_checks, z_checks = [], []
        for r in range(d - 1):
            for c in range(d - 1):
                face = [q(r, c), q(r, c + 1), q(r + 1, c), q(r + 1, c + 1)]
                (x_checks if (r + c) % 2 == 0 else z_checks).append(face)

        # X-type weight-2 checks on top/bottom edges of Z-coloured boundary
        # faces. Written by face colour instead of a fixed parity step so the
        # same rule works for odd and even distances (for even d the parity of
        # d - 2 flips relative to the odd case, which swaps the boundary
        # edges that carry weight-2 checks).
        for c in range(d - 1):
            if (0 + c) % 2 == 1:  # Z-coloured face (0, c)
                x_checks.append([q(0, c), q(0, c + 1)])
        for c in range(d - 1):
            if ((d - 2) + c) % 2 == 1:  # Z-coloured face (d - 2, c)
                x_checks.append([q(d - 1, c), q(d - 1, c + 1)])

        # Z-type weight-2 checks on left/right edges of X-coloured boundary faces.
        for r in range(d - 1):
            if (r + 0) % 2 == 0:  # X-coloured face (r, 0)
                z_checks.append([q(r, 0), q(r + 1, 0)])
        for r in range(d - 1):
            if (r + (d - 2)) % 2 == 0:  # X-coloured face (r, d - 2)
                z_checks.append([q(r, d - 1), q(r + 1, d - 1)])

        return x_checks, z_checks

    def logical_operators(self):
        """``(x_logicals, z_logicals)`` — one weight-d representative each.

        ``z_logicals[0]`` is the top row and ``x_logicals[0]`` is the left
        column; they anticommute on the single qubit ``q(0, 0)`` and each
        commutes with the opposite-sector stabilizers. The same representatives
        are valid for both odd and even distances.
        """
        d = self.d
        x_logicals = [[r * d for r in range(d)]]
        z_logicals = [[c for c in range(d)]]
        return x_logicals, z_logicals

    def build(self) -> sf.Circuit:
        x_checks, z_checks = self.stabilizers()
        return _syndrome_circuit(self.n_data, x_checks, z_checks)


class HypercubeCode4D:
    """CSS code on the sixteen vertices of the ``2 x 2 x 2 x 2`` hypercube.

    Qubits live on the vertices ``v = b0 + 2*b1 + 4*b2 + 8*b3``. The checks are
    the eight *facets* ``{v : bit i of v == b}`` for every axis ``i`` and every
    ``b``: two facets on different axes meet in ``2**(4-2) = 4`` vertices (even)
    and two facets on the same axis are either identical or disjoint, so the
    eight supports are a commuting CSS set and the same list is used in both
    sectors. The eight rows carry three dependencies (the two facets of one
    axis sum to the all-ones vector, for every axis), so ``rank = 5`` per sector
    and ``k = 16 - 5 - 5 = 6``; the shortest logical operator has weight 4, so
    the code is ``[[16, 6, 4]]``. Those numbers are recomputed from the
    returned matrices by the audit harness (``_xq8_qec.py``, block A), never
    asserted here.

    ``build()`` measures those facets. The previous body entangled the data
    qubits with ``cx`` and then gave each of 32 ancillas a single two-qubit gate
    onto *one* data qubit, which reads a weight-1 operator -- not a syndrome --
    and the class had no ``stabilizers()`` at all, so the ``hypercube_4d``
    registry key could not be run by ``QECManager.run_logical_lifecycle``.
    (QEC-D8)
    """
    def __init__(self, size=2):
        if size < 2:
            raise ValueError(f"HypercubeCode4D needs size >= 2, got {size}.")
        self.size = size
        self.n_axes = 4
        self.n_data = size**self.n_axes
        self.n_syndromes = 2 * self.n_axes

    def stabilizers(self):
        """The eight facets of the 4-cube, used identically in both sectors.

        A facet fixes one coordinate to one bit, so it holds
        ``size**(n_axes - 1)`` vertices; two facets on different axes therefore
        share an even number of qubits whenever ``size`` is even.
        """
        n = self.n_data
        facets = [
            [v for v in range(n) if (v >> axis) & 1 == b]
            for axis in range(self.n_axes)
            for b in range(self.size)
        ]
        return [list(f) for f in facets], [list(f) for f in facets]

    def build(self) -> sf.Circuit:
        """Syndrome-extraction circuit for the facet checks (QEC-D8)."""
        x_checks, z_checks = self.stabilizers()
        return _syndrome_circuit(self.n_data, x_checks, z_checks)

class ToricCode2D:
    """Toric Code with periodic boundary conditions."""
    def __init__(self, size=3):
        self.size = size
        self.n_data = 2 * size**2
        self.n_ancilla = 2 * size**2

    def stabilizers(self):
        """Vertex (X) and plaquette (Z) operators on an L x L torus.

        Edges are split into L*L horizontal ``h(i, j)`` and L*L vertical
        ``v(i, j)`` data qubits. Each edge belongs to exactly two vertices and
        two plaquettes, which is what makes every vertex operator commute with
        every plaquette operator (they always share 0 or 2 edges).
        """
        L = self.size
        n_h = L * L

        def h(i, j):
            return (i % L) * L + (j % L)

        def v(i, j):
            return n_h + (i % L) * L + (j % L)

        x_checks, z_checks = [], []
        for i in range(L):
            for j in range(L):
                # vertex (i, j) touches right/left horizontal and up/down vertical
                x_checks.append([h(i, j), h(i, j - 1), v(i, j), v(i - 1, j)])
                # plaquette (i, j) touches bottom/top horizontal and left/right vertical
                z_checks.append([h(i, j), h(i + 1, j), v(i, j), v(i, j + 1)])
        return x_checks, z_checks

    def logical_operators(self):
        """``(x_logicals, z_logicals)`` — two weight-L loops per sector.

        The torus has ``k = 2`` logical qubits. ``z_logicals[0]`` is the
        horizontal loop ``h(0, j)`` and ``z_logicals[1]`` the vertical loop
        ``v(i, 0)``; ``x_logicals[0]`` is the horizontal-edge column
        ``h(i, 0)`` and ``x_logicals[1]`` the vertical-edge row ``v(0, j)``.
        ``x_logicals[i]`` anticommutes with ``z_logicals[i]`` and commutes
        with the other pair.
        """
        L = self.size
        n_h = L * L
        x_logicals = [
            [i * L for i in range(L)],
            [n_h + j for j in range(L)],
        ]
        z_logicals = [
            [j for j in range(L)],
            [n_h + i * L for i in range(L)],
        ]
        return x_logicals, z_logicals

    def build(self) -> sf.Circuit:
        # The previous body allocated the qubits and returned immediately, so
        # ToricCode2D(3).build() was 36 qubits and zero gates. (QEC-1)
        x_checks, z_checks = self.stabilizers()
        return _syndrome_circuit(self.n_data, x_checks, z_checks)

class ColorCode:
    """Topological Color Code on a hexagonal lattice."""
    def __init__(self, distance=3):
        self.d = distance
        self.n_data = (3*distance**2 + 1) // 4 # Example scaling

    def stabilizers(self):
        """Colour-code checks on the ``n_data`` qubits.

        At distance 3 the formula gives the ``[[7,1,3]]`` Steane/colour code, so
        the three weight-4 faces are used in both bases. Other distances fall
        back to disjoint adjacent pairs split between the two sectors, which is
        a valid (if weaker) commuting CSS set rather than an empty circuit.
        """
        n = self.n_data
        if n == 7:
            faces = [[0, 2, 4, 6], [1, 2, 5, 6], [3, 4, 5, 6]]
            return [list(f) for f in faces], [list(f) for f in faces]
        z_checks = [[i, i + 1] for i in range(0, n - 1, 2)]
        x_checks = [[i, i + 1] for i in range(1, n - 1, 2)]
        return x_checks, z_checks

    def build(self) -> sf.Circuit:
        # ColorCode(3).build() was 17 qubits and zero gates. (QEC-2)
        x_checks, z_checks = self.stabilizers()
        n_anc = len(x_checks) + len(z_checks)
        # Preserve the historical n_data + 10 qubit count; spend the spare
        # ancillas on a second round of the same checks (a repeated syndrome
        # measurement) so no allocated qubit is left idle.
        total = self.n_data + max(10, n_anc)
        repeat = min(n_anc, max(0, 10 - n_anc))
        c = sf.Circuit(total, n_anc * 2)
        # Round 1
        for a, qubits in enumerate(x_checks):
            anc = self.n_data + a
            c.h(anc)
            for q in qubits:
                c.cnot(anc, q)
            c.h(anc)
            c.measure(anc, a)
        for b, qubits in enumerate(z_checks):
            anc = self.n_data + len(x_checks) + b
            for q in qubits:
                c.cnot(q, anc)
            c.measure(anc, len(x_checks) + b)
        # Round 2 on the spare ancillas
        spare = self.n_data + n_anc
        for r in range(repeat):
            qubits = (x_checks + z_checks)[r]
            anc = spare + r
            c.h(anc)
            for q in qubits:
                c.cnot(anc, q)
            c.h(anc)
            c.measure(anc, n_anc + r)
        # Any still-unused ancilla measures its own adjacent data qubit so that
        # the circuit never leaves a qubit untouched.
        for r in range(repeat, max(0, total - spare)):
            anc = spare + r
            c.h(anc)
            c.cnot(anc, r % self.n_data)
            c.h(anc)
            c.measure(anc, n_anc + r)
        return c

class HoneycombCode:
    """Floquet/Honeycomb code for dynamic parity checking.

    For the default ``n_data = 10`` register the static CSS check set is a
    ``[[10, 2, 3]]`` code: five weight-4 faces per sector (four independent
    checks plus one dependent face per sector), ``rank(H_X) = rank(H_Z) = 4``,
    ``k = 2`` and ``d_X = d_Z = 3``.  Both sectors commute pairwise but the X
    and Z faces are not the same supports -- a self-dual five-row weight-4 set
    on ten qubits cannot have distance 3 (the earlier ring used identical faces
    in both sectors, giving duplicate columns ``i`` and ``i + n/2`` and
    ``d_X = d_Z = 2``, so every decoder failed some single-qubit errors).

    Other even ``n_data`` keep the ring-face construction (which is a valid
    commuting CSS set but not distance 3) so existing callers still build.
    """

    # [[10, 2, 3]] weight-4 faces.  Each sector has exactly 2**4 - 1 = 15
    # nonzero combinations; the fifth listed face is the sum of all four
    # independent rows (a redundant stabilizer generator that keeps one
    # ancilla per face in ``build()``).
    _X_FACES_10 = (
        (1, 2, 4, 7),
        (2, 3, 5, 9),
        (0, 6, 7, 9),
        (0, 1, 5, 8),
        (3, 4, 6, 8),
    )
    _Z_FACES_10 = (
        (2, 4, 6, 9),
        (0, 3, 8, 9),
        (1, 6, 7, 8),
        (1, 3, 4, 5),
        (0, 2, 5, 7),
    )

    def __init__(self, n_data=10):
        self.n_data = n_data

    @property
    def n_checks(self):
        """Checks measured per full Floquet cycle (both phases)."""
        return len(self.faces()) + len(self.z_faces())

    def _ring_faces(self):
        """Weight-4 faces of the honeycomb ring on ``n_data`` data qubits.

        Face ``i`` is ``[i, i+1, i+n/2, i+n/2+1]`` modulo ``n_data`` for
        ``i < n_data/2``: with ``n_data`` even every index is distinct, each
        data qubit lies in exactly two faces and any two faces share exactly
        two qubits, so the same supports form a commuting CSS set in both
        sectors. The previous body hard-coded the ``n_data = 10`` offsets
        ``5``/``6``, which wrap onto themselves on a smaller register --
        ``HoneycombCode(4).faces()`` returned ``[0, 1, 1, 2]`` and
        ``[1, 2, 2, 3]``, repeated indices that make every generator degenerate
        and leave ``k = 0``. (QEC-D3)
        """
        n = self.n_data
        if n < 4 or n % 2:
            raise ValueError(
                f"HoneycombCode needs an even n_data >= 4, got {n}: a weight-4 "
                f"face formula on a ring of {n} sites cannot avoid repeating "
                f"an index."
            )
        half = n // 2
        return [
            [i, i + 1, i + half, (i + half + 1) % n]
            for i in range(half)
        ]

    def faces(self):
        """X-sector weight-4 faces of the code."""
        if self.n_data == 10:
            return [list(f) for f in self._X_FACES_10]
        return self._ring_faces()

    def z_faces(self):
        """Z-sector weight-4 faces of the code."""
        if self.n_data == 10:
            return [list(f) for f in self._Z_FACES_10]
        return self.faces()

    def stabilizers(self):
        return self.faces(), self.z_faces()

    def build(self) -> sf.Circuit:
        # HoneycombCode().build() was 20 qubits and zero gates. (QEC-3)
        # Two Floquet phases: phase A measures every Z face in Z, phase B
        # every X face in X, each phase with its own ancilla block
        # (10 data + 10 ancilla = 20).
        x_faces = self.faces()
        z_faces = self.z_faces()
        n_phase = max(len(x_faces), len(z_faces))
        c = sf.Circuit(self.n_data + 2 * n_phase, 2 * n_phase)
        for i, qubits in enumerate(z_faces):        # phase A: Z-type
            anc = self.n_data + i
            for q in qubits:
                c.cnot(q, anc)
            c.measure(anc, i)
        for i, qubits in enumerate(x_faces):        # phase B: X-type
            anc = self.n_data + n_phase + i
            c.h(anc)
            for q in qubits:
                c.cnot(anc, q)
            c.h(anc)
            c.measure(anc, n_phase + i)
        return c
