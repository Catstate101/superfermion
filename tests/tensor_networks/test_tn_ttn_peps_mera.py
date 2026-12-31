"""Tests for Tree Tensor Networks, PEPS and binary MERA."""

from __future__ import annotations

import numpy as np
import pytest

import superfermion as sf
from superfermion.tensor_networks import MERA, MPS, PEPS, PurePythonState, TTN, pauli_matrix


def _sf_vec(circuit):
    return np.asarray(
        sf.run(circuit, shots=1, method="statevector").statevector,
        dtype=np.complex128,
    ).reshape(-1)


def _circuit4():
    c = sf.Circuit(4)
    c.h(0)
    c.ry(0.37, 1)
    c.rx(0.22, 2)
    c.rz(-0.51, 3)
    c.cx(0, 1)
    c.cx(1, 2)
    c.cx(2, 3)
    c.ry(0.19, 0)
    return c


def test_ttn_constructors_from_statevector_and_representation():
    ttn = TTN.product_state(["1", "0", 1, 0])
    vec = ttn.to_statevector()
    expected = np.zeros(16, dtype=np.complex128)
    expected[0b0101] = 1.0
    np.testing.assert_allclose(vec, expected, atol=1e-13)
    assert ttn.num_nodes >= 4
    assert ttn.num_parameters == ttn.num_parameters_of() > 0
    assert ttn.nbytes > 0
    assert ttn.max_bond_dimension >= 1

    zero = TTN.zero_state(4)
    np.testing.assert_allclose(zero.to_statevector(), np.eye(1, 16).ravel())
    np.testing.assert_allclose(zero.to_dense(), zero.to_dense())  # shape present
    assert zero.to_dense().shape == (2, 2, 2, 2)

    rng = np.random.default_rng(20)
    psi = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi = psi / np.linalg.norm(psi)
    exact = TTN.from_statevector(psi, 4)
    np.testing.assert_allclose(exact.to_statevector(), psi, atol=1e-11)
    assert exact.fidelity(psi) == pytest.approx(1.0, abs=1e-11)
    assert exact.norm_squared() == pytest.approx(1.0, abs=1e-11)

    # Numerical-zero pruning gives minimal bonds without counting as truncation.
    compact = TTN.from_statevector(expected, 4)
    assert compact.max_bond_dimension == 1
    assert compact.discarded_weight == 0.0
    assert compact.truncation_events == 0
    np.testing.assert_allclose(compact.to_statevector(), expected, atol=1e-13)

    truncated = TTN.from_statevector(psi, 4, max_bond=1, cutoff=1e-12)
    assert truncated.max_bond_dimension <= 1
    assert truncated.discarded_weight > 0.0
    assert truncated.truncation_events >= 1
    assert 0.0 < truncated.fidelity(psi) < 1.0 - 1e-6

    tree = TTN.random_tree(4, bond_dim=2, seed=5)
    np.testing.assert_allclose(tree.probabilities().sum(), 1.0, atol=1e-10)
    assert tree.max_bond_dimension <= 2
    assert tree.fidelity(tree.to_statevector()) == pytest.approx(1.0, abs=1e-10)

    with pytest.raises(ValueError):
        TTN.from_statevector(np.ones(5), 2)
    with pytest.raises(ValueError):
        TTN.product_state(["0", "2"])


def test_ttn_gates_circuit_expectation_and_conversion():
    circuit = _circuit4()
    exact = _sf_vec(circuit)
    result = sf.run(circuit, shots=10, method="statevector")
    ttn = TTN.zero_state(4)
    returned = ttn.apply_circuit(circuit)
    assert returned is ttn
    np.testing.assert_allclose(ttn.to_statevector(), exact, atol=1e-10)
    assert ttn.fidelity(exact) == pytest.approx(1.0, abs=1e-10)
    np.testing.assert_allclose(ttn.probabilities(), np.abs(exact) ** 2, atol=1e-12)

    for obs in ("ZIII", "IIZI", {"ZZII": 0.5, "XXYY": -0.25, "ZIZI": 0.75}):
        expected = complex(result.expectation(obs))
        assert complex(ttn.expectation(obs)) == pytest.approx(expected, abs=1e-9)

    counts = ttn.sample(shots=300, seed=4)
    assert sum(counts.values()) == 300
    assert counts == ttn.sample(shots=300, seed=4)

    ttn2 = TTN.from_statevector(exact, 4)
    mps_from_ttn = MPS.from_statevector(ttn2.to_statevector(), 4)
    assert mps_from_ttn.fidelity(exact) == pytest.approx(1.0, abs=1e-10)
    np.testing.assert_allclose(mps_from_ttn.to_statevector(), ttn2.to_statevector(), atol=1e-10)

    clone = ttn.copy()
    clone.apply_one_site_gate(pauli_matrix(1), 0)
    assert np.max(np.abs(clone.to_statevector() - ttn.to_statevector())) > 0.1
    with pytest.raises((ValueError, IndexError, KeyError)):
        ttn.apply_one_site_gate(pauli_matrix(1), 99)


def test_peps_constructors_and_decomposition_orientations():
    grid = [[0, 0], [0, 1]]
    peps = PEPS.product_state(grid)
    assert (peps.Lx, peps.Ly) == (2, 2)
    expected = np.zeros(16, dtype=np.complex128)
    expected[0b1000] = 1.0
    np.testing.assert_allclose(peps.to_statevector(), expected, atol=1e-13)
    assert peps.to_dense().shape == (2, 2, 2, 2)
    assert peps.num_parameters == peps.num_parameters_of() > 0
    assert peps.nbytes > 0
    assert peps.max_bond_dimension >= 1
    assert len(peps.bond_dimensions) >= 1

    zero = PEPS.zero_state(2, 2)
    np.testing.assert_allclose(zero.to_statevector(), np.eye(1, 16).ravel())

    rng = np.random.default_rng(21)
    psi = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi = psi / np.linalg.norm(psi)
    for lx, ly, shape in [(4, 1, (2, 2, 2, 2)), (1, 4, (2, 2, 2, 2)), (2, 2, (2, 2, 2, 2))]:
        p = PEPS.from_statevector(psi, lx, ly)
        assert (p.Lx, p.Ly) == (lx, ly)
        assert p.to_dense().shape == shape
        np.testing.assert_allclose(p.to_statevector(), psi, atol=1e-10)
        assert p.fidelity(psi) == pytest.approx(1.0, abs=1e-10)
        assert p.norm_squared() == pytest.approx(1.0, abs=1e-10)

    # 2D decomposition honours optional bond cap / cutoff with truncation accounting
    capped = PEPS.from_statevector(psi, 2, 2, max_bond=1)
    assert capped.max_bond_dimension <= 1
    assert capped.discarded_weight > 0.0
    assert capped.truncation_events >= 1
    assert 0.0 < capped.fidelity(psi) < 1.0

    # rectangular 2D grids also decompose exactly
    rng_rect = np.random.default_rng(23)
    psi6 = rng_rect.normal(size=64) + 1j * rng_rect.normal(size=64)
    psi6 = psi6 / np.linalg.norm(psi6)
    for lx, ly in ((2, 3), (3, 2)):
        p_rect = PEPS.from_statevector(psi6, lx, ly)
        assert (p_rect.Lx, p_rect.Ly) == (lx, ly)
        np.testing.assert_allclose(p_rect.to_statevector(), psi6, atol=1e-10)

    from_mps = PEPS.from_mps(MPS.from_statevector(psi, 4))
    np.testing.assert_allclose(from_mps.to_statevector(), psi, atol=1e-10)

    random_peps = PEPS.random_peps(2, 2, bond_dim=2, seed=9)
    np.testing.assert_allclose(random_peps.probabilities().sum(), 1.0, atol=1e-9)
    assert random_peps.max_bond_dimension <= 2
    obs = {"ZIII": 0.4, "XXII": -0.6}
    np.testing.assert_allclose(
        complex(random_peps.expectation(obs)),
        complex(PurePythonState(random_peps.to_statevector()).expectation(obs)),
        atol=1e-10,
    )

    bad = [np.zeros((2, 2, 2, 2, 2))] * 3
    with pytest.raises(ValueError):
        PEPS(bad, 2, 2)
    with pytest.raises(ValueError):
        PEPS([np.zeros((2, 2, 2, 2, 3))] * 4, 2, 2)


def test_peps_gate_evolution_routing_and_sampling():
    circuit = sf.Circuit(4)
    circuit.h(0)
    circuit.ry(0.3, 1)
    circuit.cx(0, 1)
    circuit.rx(0.2, 2)
    circuit.cx(2, 3)
    circuit.cx(1, 3)
    exact = _sf_vec(circuit)
    result = sf.run(circuit, shots=10, method="statevector")

    peps = PEPS.zero_state(2, 2)
    returned = peps.apply_circuit(circuit)
    assert returned is peps
    np.testing.assert_allclose(peps.to_statevector(), exact, atol=1e-10)
    assert peps.fidelity(exact) == pytest.approx(1.0, abs=1e-10)
    np.testing.assert_allclose(peps.probabilities(), np.abs(exact) ** 2, atol=1e-12)

    for obs in ("ZIII", "IZII", {"ZZII": 0.6, "XXYY": 0.4}):
        expected = complex(result.expectation(obs))
        assert complex(peps.expectation(obs)) == pytest.approx(expected, abs=1e-9)

    counts = peps.sample(shots=400, seed=11)
    assert sum(counts.values()) == 400
    assert counts == peps.sample(shots=400, seed=11)

    # 1D column PEPS routes non-adjacent gates via SWAPs
    c1d = sf.Circuit(4)
    c1d.h(0)
    c1d.cx(0, 2)
    c1d.cx(1, 3)
    c1d.ry(0.4, 2)
    exact1d = _sf_vec(c1d)
    col_peps = PEPS.zero_state(1, 4).apply_circuit(c1d)
    np.testing.assert_allclose(col_peps.to_statevector(), exact1d, atol=1e-10)
    row_peps = PEPS.zero_state(4, 1).apply_circuit(c1d)
    np.testing.assert_allclose(row_peps.to_statevector(), exact1d, atol=1e-10)

    # non-nearest-neighbour gates on a true 2D grid route along shortest grid paths
    c_2d = sf.Circuit(4)
    c_2d.h(0)
    c_2d.cx(0, 3)
    c_2d.cx(1, 2)
    c_2d.ry(0.37, 3)
    c_2d.cx(3, 0)
    exact_2d = _sf_vec(c_2d)
    peps_2d = PEPS.zero_state(2, 2).apply_circuit(c_2d)
    np.testing.assert_allclose(peps_2d.to_statevector(), exact_2d, atol=1e-10)

    # manual single-qubit gate on zero PEPS
    p = PEPS.zero_state(2, 2)
    p.apply_one_site_gate(pauli_matrix(1), 0)
    target = np.zeros(16, dtype=np.complex128)
    target[1] = 1.0
    np.testing.assert_allclose(p.to_statevector(), target, atol=1e-13)

    clone = peps.copy()
    clone.apply_one_site_gate(pauli_matrix(1), 0)
    assert np.max(np.abs(clone.to_statevector() - peps.to_statevector())) > 0.1


def test_peps_numerical_zero_pruning_and_truncation_accounting():
    cx = sf.Circuit(2).cx(0, 1).to_unitary()
    product = PEPS.zero_state(1, 2)
    product.apply_gate(cx, [0, 1])
    assert product.max_bond_dimension == 1
    assert product.discarded_weight == 0.0
    np.testing.assert_allclose(
        product.to_statevector(), [1, 0, 0, 0], atol=1e-14
    )

    H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
    bell_state = np.array([1, 0, 0, 1], dtype=np.complex128) / np.sqrt(2)
    bell = PEPS.zero_state(1, 2)
    bell.apply_one_site_gate(H, 0)
    bell.apply_gate(cx, [0, 1])
    assert bell.max_bond_dimension == 2
    assert bell.discarded_weight == 0.0
    np.testing.assert_allclose(bell.to_statevector(), bell_state, atol=1e-12)

    capped = PEPS.zero_state(1, 2)
    capped.apply_one_site_gate(H, 0)
    capped.apply_gate(cx, [0, 1], max_bond=1)
    assert capped.max_bond_dimension <= 1
    assert capped.discarded_weight == pytest.approx(0.5, abs=1e-12)
    assert capped.truncation_events >= 1
    assert capped.norm_squared() == pytest.approx(0.5, abs=1e-12)
    assert capped.fidelity(bell_state) == pytest.approx(0.5, abs=1e-12)

    ghz = sf.Circuit(4).h(0).cx(0, 1).cx(1, 3).cx(3, 2)
    exact_ghz = _sf_vec(ghz)
    exact_peps = PEPS.zero_state(2, 2).apply_circuit(
        ghz, max_bond=4, cutoff=1e-14
    )
    np.testing.assert_allclose(exact_peps.to_statevector(), exact_ghz, atol=1e-9)
    assert exact_peps.discarded_weight == pytest.approx(0.0, abs=1e-12)
    low = PEPS.zero_state(2, 2).apply_circuit(ghz, max_bond=1)
    assert low.max_bond_dimension <= 1
    assert low.discarded_weight > 0.0
    assert low.truncation_events >= 1
    assert 0.0 < low.norm_squared() <= 1.0 + 1e-10
    assert 0.0 < low.fidelity(exact_ghz) < 1.0 - 1e-6


def test_mera_structure_evolution_observables_and_sampling():
    for n in (4, 8):
        mera = MERA.random(n, bond_dim=2, seed=31 + n)
        residuals = mera.check_isometries()
        assert residuals["unitarity_error"] < 1e-10
        assert residuals["isometry_error"] < 1e-10
        assert residuals["top_norm_error"] < 1e-10
        assert mera.max_bond_dimension == 2
        assert mera.num_parameters == mera.num_parameters_of() > 0
        assert mera.nbytes > 0
        assert len(mera.bond_dimensions) == n - 2

        vec = mera.to_statevector()
        assert vec.size == 2**n
        dense = mera.to_dense()
        assert dense.shape == (2,) * n
        from superfermion.tensor_networks import tensor_to_vec
        np.testing.assert_allclose(tensor_to_vec(dense), vec, atol=1e-12)
        assert mera.norm() == pytest.approx(1.0, abs=1e-10)
        assert mera.norm_squared() == pytest.approx(1.0, abs=1e-10)
        assert mera.probabilities().sum() == pytest.approx(1.0, abs=1e-10)
        assert mera.fidelity(vec) == pytest.approx(1.0, abs=1e-10)

        obs = "ZIIZ" if n == 4 else "ZIIIIIIZ"
        py = PurePythonState(vec)
        assert complex(mera.expectation(obs)) == pytest.approx(
            complex(py.expectation(obs)), abs=1e-10
        )

        counts = mera.sample(shots=150, seed=6)
        assert sum(counts.values()) == 150
        assert counts == mera.sample(shots=150, seed=6)

        rebuilt = MERA.from_arrays(
            n, mera.unitaries, mera.isometries, mera.top, bond_dim=mera.bond_dim
        )
        np.testing.assert_allclose(rebuilt.to_statevector(), vec, atol=1e-12)
        assert len(rebuilt.parameter_arrays()) == len(mera.parameter_arrays())

        clone = mera.copy()
        clone.top[...] = clone.top * 2.0
        assert np.max(np.abs(clone.to_statevector() - mera.to_statevector())) > 0.1

    with pytest.raises(ValueError):
        MERA.random(3, bond_dim=2)
    with pytest.raises(ValueError):
        MERA.random(1, bond_dim=2)
    with pytest.raises(ValueError):
        MERA.random(4, bond_dim=5)
