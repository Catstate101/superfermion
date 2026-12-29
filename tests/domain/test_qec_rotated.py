"""Tests for the rotated planar surface code and code logical operators."""

import itertools

import numpy as np
import pytest

pytestmark = pytest.mark.domain

qec = pytest.importorskip("superfermion.qec", reason="qec module unavailable")

RotatedSurfaceCode = qec.RotatedSurfaceCode
ToricCode2D = qec.ToricCode2D
MWPMDecoder = qec.MWPMDecoder
UnionFindDecoder = qec.UnionFindDecoder
QECManager = qec.QECManager


def _masks(checks):
    return [sum(1 << q for q in support) for support in checks]


def _rank(checks, n):
    """Rank over GF(2) of a check family given as index lists."""
    rows = _masks(checks)
    r = 0
    for bit in range(n):
        pivot = next(
            (i for i in range(r, len(rows)) if (rows[i] >> bit) & 1), None
        )
        if pivot is None:
            continue
        rows[r], rows[pivot] = rows[pivot], rows[r]
        for i in range(r + 1, len(rows)):
            if (rows[i] >> bit) & 1:
                rows[i] ^= rows[r]
        r += 1
    return r


def _span(checks):
    """All vectors in the GF(2) row space, as bit masks."""
    span = {0}
    for m in _masks(checks):
        span |= {v ^ m for v in span}
    return span


def _commutes(checks_a, checks_b):
    rows_a, rows_b = _masks(checks_a), _masks(checks_b)
    return all(bin(a & b).count("1") % 2 == 0 for a in rows_a for b in rows_b)


def _overlap_parity(a, b):
    ma = sum(1 << q for q in a)
    mb = sum(1 << q for q in b)
    return bin(ma & mb).count("1") % 2


def _in_rowspace(checks, vector, n):
    """Whether ``vector`` (0/1 array) lies in the GF(2) span of ``checks``."""
    rows = _masks(checks)
    target = sum(1 << q for q in range(n) if vector[q] % 2)
    return target in _span_masks_from(rows)


def _span_masks_from(rows):
    span = {0}
    for m in rows:
        span |= {v ^ m for v in span}
    return span


def _min_logical_weight(checks_same, checks_dual, n, max_weight):
    """Lightest vector in ker(checks_same) outside span(checks_dual)."""
    dual = _span(checks_dual)
    rows = _masks(checks_same)
    for weight in range(1, max_weight + 1):
        for comb in itertools.combinations(range(n), weight):
            v = sum(1 << q for q in comb)
            if any(bin(v & r).count("1") % 2 for r in rows):
                continue
            if v not in dual:
                return weight
    return None


class TestRotatedSurfaceCode:
    @pytest.mark.parametrize("d", [2, 3, 4, 5, 6, 7])
    def test_parameters_and_commuting_checks(self, d):
        code = RotatedSurfaceCode(distance=d)
        assert code.d == d
        assert code.distance == d
        assert code.n_data == d * d
        assert code.n_ancilla == d * d - 1

        x_checks, z_checks = code.stabilizers()
        assert len(x_checks) + len(z_checks) == d * d - 1
        if d % 2 == 1:
            assert len(x_checks) == len(z_checks) == (d * d - 1) // 2
        assert all(len(c) in (2, 4) for c in x_checks + z_checks)
        assert _commutes(x_checks, z_checks)

        n = code.n_data
        assert _rank(x_checks, n) + _rank(z_checks, n) == d * d - 1
        assert n - _rank(x_checks, n) - _rank(z_checks, n) == 1

    @pytest.mark.parametrize("d", [2, 3, 4, 5])
    def test_distance_equals_d(self, d):
        code = RotatedSurfaceCode(distance=d)
        x_checks, z_checks = code.stabilizers()
        n = code.n_data
        assert _min_logical_weight(x_checks, z_checks, n, d) == d
        assert _min_logical_weight(z_checks, x_checks, n, d) == d

    @pytest.mark.parametrize("d", [2, 3, 4, 5])
    def test_logical_operators(self, d):
        code = RotatedSurfaceCode(distance=d)
        x_checks, z_checks = code.stabilizers()
        x_logicals, z_logicals = code.logical_operators()
        assert len(x_logicals) == len(z_logicals) == 1
        lx, lz = x_logicals[0], z_logicals[0]
        assert len(lx) == len(set(lx)) == d
        assert len(lz) == len(set(lz)) == d
        assert _overlap_parity(lx, lz) == 1
        assert _commutes([lx], z_checks)
        assert _commutes([lz], x_checks)

    @pytest.mark.parametrize("d", [2, 3, 4])
    def test_build_circuit(self, d):
        code = RotatedSurfaceCode(distance=d)
        circuit = code.build()
        assert circuit.n_qubits == code.n_data + code.n_ancilla == 2 * d * d - 1
        assert circuit.gate_count > 0
        gate_names = {g["name"] for g in circuit.to_gate_list()}
        assert gate_names.issubset({"H", "CNOT", "CX", "MEASURE"})

    @pytest.mark.parametrize("bad", [0, 1, -3, 3.0, True])
    def test_rejects_too_small_or_non_integer_distance(self, bad):
        with pytest.raises(ValueError, match="integer distance >= 2"):
            RotatedSurfaceCode(distance=bad)

    @pytest.mark.parametrize("d", [2, 4])
    @pytest.mark.parametrize("decoder_cls", [MWPMDecoder, UnionFindDecoder])
    def test_even_distance_single_pauli_errors_are_corrected(self, d, decoder_cls):
        code = RotatedSurfaceCode(distance=d)
        x_checks, z_checks = code.stabilizers()
        x_logicals, z_logicals = code.logical_operators()
        n = code.n_data
        sectors = (
            (z_checks, x_checks, x_logicals[0]),
            (x_checks, z_checks, z_logicals[0]),
        )
        for checks_same, checks_dual, logical in sectors:
            logical_vec = np.zeros(n, dtype=np.int32)
            for q in logical:
                logical_vec[q] ^= 1
            matrix = np.zeros((len(checks_same), n), dtype=np.int32)
            for a, support in enumerate(checks_same):
                for q in support:
                    matrix[a, q] ^= 1
            decoder = decoder_cls(n, checks_same)
            for q in range(n):
                err = np.zeros(n, dtype=np.int32)
                err[q] = 1
                syndrome = (matrix @ err) % 2
                correction = decoder.decode(syndrome)
                c = np.zeros(n, dtype=np.int32)
                for idx, _pauli in correction:
                    if 0 <= idx < n:
                        c[idx] ^= 1
                assert np.array_equal((matrix @ c) % 2, syndrome)
                residual = (err ^ c) % 2
                if d >= 3:
                    # Distance d corrects one error: residual is a stabilizer.
                    assert _in_rowspace(checks_dual, residual, n)
                else:
                    # Distance 2 only detects one error; the residual must be
                    # either a stabilizer or the weight-d logical coset.
                    assert _in_rowspace(checks_dual, residual, n) or (
                        _in_rowspace(checks_dual, (residual ^ logical_vec) % 2, n)
                    )

    @pytest.mark.parametrize("decoder_cls", [MWPMDecoder, UnionFindDecoder])
    def test_single_x_error_is_corrected(self, decoder_cls):
        code = RotatedSurfaceCode(distance=3)
        x_checks, z_checks = code.stabilizers()
        n = code.n_data
        z_matrix = np.zeros((len(z_checks), n), dtype=np.int32)
        for a, support in enumerate(z_checks):
            for q in support:
                z_matrix[a, q] ^= 1

        decoder = decoder_cls(n, z_checks)
        for q in range(n):
            err = np.zeros(n, dtype=np.int32)
            err[q] = 1
            syndrome = (z_matrix @ err) % 2
            correction = decoder.decode(syndrome)
            c = np.zeros(n, dtype=np.int32)
            for idx, _pauli in correction:
                if 0 <= idx < n:
                    c[idx] ^= 1
            # The returned correction clears the syndrome...
            assert np.array_equal((z_matrix @ c) % 2, syndrome)
            # ...and the residual is an X stabilizer (no logical flip).
            residual = (err ^ c) % 2
            assert np.array_equal(
                (z_matrix @ residual) % 2, np.zeros(len(z_checks), dtype=np.int32)
            )
            assert _in_rowspace(x_checks, residual, n)

    def test_qec_manager_registry_and_lifecycle(self):
        manager = QECManager()
        code = manager.get_code("rotated_surface", distance=3)
        assert isinstance(code, RotatedSurfaceCode)
        assert code.build().gate_count > 0
        result = manager.run_logical_lifecycle(
            "rotated_surface", error_type="X", error_qubit=4, decoder="mwpm"
        )
        assert result["success"] is True
        assert result["error_corrected"] is True


class TestToricLogicalOperators:
    @pytest.mark.parametrize("size", [3, 5])
    def test_logical_loops(self, size):
        code = ToricCode2D(size=size)
        x_checks, z_checks = code.stabilizers()
        x_logicals, z_logicals = code.logical_operators()
        assert len(x_logicals) == len(z_logicals) == 2
        for lx in x_logicals:
            assert len(lx) == len(set(lx)) == size
            assert _commutes([lx], z_checks)
        for lz in z_logicals:
            assert len(lz) == len(set(lz)) == size
            assert _commutes([lz], x_checks)
        for i in range(2):
            for j in range(2):
                expected = 1 if i == j else 0
                assert _overlap_parity(x_logicals[i], z_logicals[j]) == expected
