"""Tests for 3D Projected Entangled Pair States (PEPS3D)."""

from __future__ import annotations

import numpy as np
import pytest

import superfermion as sf
from superfermion.tensor_networks import (
    MPS,
    PEPS,
    PEPS3D,
    PurePythonState,
    evolve_circuit,
    from_sf_cat,
    from_sf_state,
    pauli_matrix,
    simulate_tn,
    tensor_to_vec,
    to_sf_state,
)


def _sf_vec(circuit):
    return np.asarray(
        sf.run(circuit, shots=1, method="statevector").statevector,
        dtype=np.complex128,
    ).reshape(-1)


def _circuit8():
    c = sf.Circuit(8)
    c.h(0)
    c.ry(0.37, 1)
    c.rx(-0.22, 3)
    c.rz(0.41, 6)
    c.cx(0, 1)
    c.cx(2, 3)
    c.cx(0, 4)
    c.cx(1, 5)
    c.cx(4, 6)
    c.ry(0.19, 7)
    return c


def test_peps3d_constructors_properties_and_validation():
    grid = [
        [[1, 0], [0, 0]],
        [[0, 0], [1, 0]],
    ]
    peps = PEPS3D.product_state(grid)
    assert (peps.Lx, peps.Ly, peps.Lz) == (2, 2, 2)
    expected = np.zeros(1 << 8, dtype=np.complex128)
    expected[0b01000001] = 1.0
    np.testing.assert_allclose(peps.to_statevector(), expected, atol=1e-13)
    dense = peps.to_dense()
    assert dense.shape == (2,) * 8
    np.testing.assert_allclose(tensor_to_vec(dense, 8), expected, atol=1e-13)
    assert peps.num_parameters == peps.num_parameters_of() > 0
    assert peps.nbytes == sum(int(t.size * 16) for t in peps.tensors)
    assert peps.max_bond_dimension == 1
    assert peps.bond_dimensions == [1] * 12

    zero = PEPS3D.zero_state(2, 2, 2)
    np.testing.assert_allclose(zero.to_statevector(), np.eye(1, 256).ravel())

    rebuilt = PEPS3D.from_grid(
        [
            [
                [peps.tensors[peps._site(x, y, z)] for z in range(2)]
                for y in range(2)
            ]
            for x in range(2)
        ]
    )
    np.testing.assert_allclose(rebuilt.to_statevector(), expected, atol=1e-13)

    random_peps = PEPS3D.random_peps(2, 2, 2, bond_dim=2, seed=11)
    assert len(random_peps.bond_dimensions) == 12
    assert random_peps.bond_dimensions == [2] * 12
    assert random_peps.max_bond_dimension == 2
    assert random_peps.num_parameters == 128
    assert random_peps.norm_squared() > 0.0
    np.testing.assert_allclose(random_peps.probabilities().sum(), 1.0, atol=1e-10)
    vec = random_peps.to_statevector()
    assert len(vec) == 256
    obs = {"ZIIIIIII": 0.4, "XXIIIIII": -0.6, "IIIZIIII": 0.25}
    np.testing.assert_allclose(
        complex(random_peps.expectation(obs)),
        complex(PurePythonState(vec).expectation(obs)),
        atol=1e-10,
    )

    clone = random_peps.copy()
    assert clone is not random_peps
    clone.apply_one_site_gate(pauli_matrix(1), 0)
    assert np.max(np.abs(clone.to_statevector() - vec)) > 0.1
    np.testing.assert_allclose(random_peps.to_statevector(), vec, atol=1e-13)
    assert clone.discarded_weight == random_peps.discarded_weight
    assert clone.truncation_events == random_peps.truncation_events

    # validation: tensor count, axis rank, physical/boundary dims, bond mismatch
    good = np.zeros((1, 1, 1, 1, 1, 1, 2), dtype=np.complex128)
    with pytest.raises(ValueError):
        PEPS3D([good] * 7, 2, 2, 2)
    with pytest.raises(ValueError):
        PEPS3D([np.zeros((1, 1, 1, 1, 1, 2))] * 8, 2, 2, 2)
    with pytest.raises(ValueError):
        PEPS3D([np.zeros((1, 1, 1, 1, 1, 1, 3))] * 8, 2, 2, 2)
    bad_boundary = [good.copy() for _ in range(8)]
    bad_boundary[0] = np.zeros((2, 1, 1, 1, 1, 1, 2), dtype=np.complex128)
    with pytest.raises(ValueError):
        PEPS3D(bad_boundary, 2, 2, 2)
    bad_bond = [good.copy() for _ in range(8)]
    bad_bond[0] = np.zeros((1, 2, 1, 1, 1, 1, 2), dtype=np.complex128)
    with pytest.raises(ValueError):
        PEPS3D(bad_bond, 2, 2, 2)
    with pytest.raises(ValueError):
        PEPS3D.zero_state(0, 1, 1)
    with pytest.raises(ValueError):
        PEPS3D.product_state([])
    with pytest.raises(ValueError):
        PEPS3D.product_state([[[0, 0]], [[0, 0], [0, 0]]])
    with pytest.raises(ValueError):
        PEPS3D.product_state([[[2]]])
    with pytest.raises(ValueError):
        PEPS3D.from_grid([[[good]], [[good], [good]]])


def test_peps3d_from_statevector_mps_and_truncation():
    rng = np.random.default_rng(32)
    n = 8
    psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    psi = psi / np.linalg.norm(psi)

    for lx, ly, lz in (
        (1, 1, 8),
        (2, 2, 2),
        (2, 4, 1),
        (4, 2, 1),
        (1, 2, 4),
        (2, 1, 4),
    ):
        p = PEPS3D.from_statevector(psi, lx, ly, lz)
        assert (p.Lx, p.Ly, p.Lz) == (lx, ly, lz)
        assert p.to_dense().shape == (2,) * n
        np.testing.assert_allclose(p.to_statevector(), psi, atol=1e-10)
        assert p.fidelity(psi) == pytest.approx(1.0, abs=1e-10)
        assert p.norm_squared() == pytest.approx(1.0, abs=1e-10)

    rng12 = np.random.default_rng(33)
    psi12 = rng12.normal(size=1 << 12) + 1j * rng12.normal(size=1 << 12)
    psi12 = psi12 / np.linalg.norm(psi12)
    for lx, ly, lz in ((2, 2, 3), (3, 2, 2), (2, 3, 2)):
        p = PEPS3D.from_statevector(psi12, lx, ly, lz)
        assert (p.Lx, p.Ly, p.Lz) == (lx, ly, lz)
        np.testing.assert_allclose(p.to_statevector(), psi12, atol=1e-9)
        assert p.fidelity(psi12) == pytest.approx(1.0, abs=1e-9)

    capped = PEPS3D.from_statevector(psi, 2, 2, 2, max_bond=1)
    assert capped.max_bond_dimension <= 1
    assert capped.discarded_weight > 0.0
    assert capped.truncation_events >= 1
    assert 0.0 < capped.norm_squared() <= 1.0 + 1e-10
    assert 0.0 < capped.fidelity(psi) < 1.0 - 1e-6

    mps = MPS.from_statevector(psi, n)
    embedded = PEPS3D.from_mps(mps)
    assert (embedded.Lx, embedded.Ly, embedded.Lz) == (1, 1, n)
    assert embedded.num_parameters == mps.num_parameters
    np.testing.assert_allclose(embedded.to_statevector(), psi, atol=1e-10)
    assert embedded.discarded_weight == mps.discarded_weight
    assert embedded.truncation_events == mps.truncation_events
    tracked = mps.copy()
    tracked.discarded_weight = 0.125
    tracked.truncation_events = 2
    embedded_tracked = PEPS3D.from_mps(tracked)
    assert embedded_tracked.discarded_weight == pytest.approx(0.125)
    assert embedded_tracked.truncation_events == 2

    with pytest.raises(ValueError):
        PEPS3D.from_statevector(psi, 2, 2, 2, n_qubits=7)
    with pytest.raises(ValueError):
        PEPS3D.from_statevector(psi, 2, 2, 3)
    with pytest.raises(ValueError):
        PEPS3D.from_statevector(psi, 0, 1, 8)


def test_peps3d_gate_evolution_routing_sampling_and_expectation():
    circuit = sf.Circuit(8)
    circuit.h(0)
    circuit.ry(0.37, 1)
    circuit.rx(-0.22, 3)
    circuit.rz(0.41, 6)
    circuit.cx(0, 1)
    circuit.cx(2, 6)
    circuit.cx(1, 3)
    circuit.cx(0, 7)  # long-range: routed via 3D SWAP chain
    circuit.cx(4, 2)  # long-range: routed via 2D SWAP chain
    circuit.ry(0.19, 5)
    exact = _sf_vec(circuit)
    exact_result = sf.run(circuit, shots=10, method="statevector")

    peps = PEPS3D.zero_state(2, 2, 2)
    returned = peps.apply_circuit(circuit)
    assert returned is peps
    np.testing.assert_allclose(peps.to_statevector(), exact, atol=1e-9)
    assert peps.fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    assert peps.discarded_weight == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(peps.probabilities(), np.abs(exact) ** 2, atol=1e-11)

    for obs in ("ZIIIIIII", "IIZIIIII", {"ZZIIIIII": 0.6, "XXIIIIII": -0.4}):
        expected = complex(exact_result.expectation(obs))
        assert complex(peps.expectation(obs)) == pytest.approx(expected, abs=1e-8)

    counts = peps.sample(shots=300, seed=13)
    assert sum(counts.values()) == 300
    assert counts == peps.sample(shots=300, seed=13)

    # manual one-site and little-endian two-site gate application
    single = PEPS3D.zero_state(1, 1, 2)
    single.apply_gate(pauli_matrix(1), 0)
    np.testing.assert_allclose(single.to_statevector(), [0, 1, 0, 0], atol=1e-14)

    H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
    U = sf.Circuit(2).cx(0, 1).to_unitary()
    via_circuit = PEPS3D.zero_state(1, 1, 2).apply_circuit(
        sf.Circuit(2).h(0).cx(0, 1)
    )
    via_matrix = PEPS3D.zero_state(1, 1, 2)
    via_matrix.apply_one_site_gate(H, 0)
    via_matrix.apply_gate(U, (0, 1))
    np.testing.assert_allclose(
        via_matrix.to_statevector(), via_circuit.to_statevector(), atol=1e-12
    )

    # truncated evolution records discarded weight and events
    ghz = sf.Circuit(8)
    ghz.h(0)
    ghz.cx(0, 1)
    ghz.cx(1, 3)
    ghz.cx(3, 7)
    exact_ghz = _sf_vec(ghz)
    low = PEPS3D.zero_state(2, 2, 2).apply_circuit(ghz, max_bond=1)
    assert low.max_bond_dimension <= 1
    assert low.discarded_weight > 0.0
    assert low.truncation_events >= 1
    assert 0.0 < low.norm_squared() <= 1.0 + 1e-10
    assert 0.0 < low.fidelity(exact_ghz) < 1.0 - 1e-6

    with pytest.raises(ValueError):
        PEPS3D.zero_state(2, 2, 2).apply_two_site_gate(U, [0, 7])
    with pytest.raises(ValueError):
        PEPS3D.zero_state(2, 2, 2).apply_two_site_gate(U, [1, 1])
    with pytest.raises(ValueError):
        PEPS3D.zero_state(2, 2, 2).apply_two_site_gate(np.eye(3), [0, 1])
    with pytest.raises(ValueError):
        PEPS3D.zero_state(2, 2, 2).apply_two_site_gate(U, [0, 1, 2])
    with pytest.raises(ValueError):
        PEPS3D.zero_state(2, 2, 2).apply_one_site_gate(np.eye(3), 0)
    with pytest.raises(NotImplementedError):
        PEPS3D.zero_state(2, 2, 2).apply_gate(np.eye(8), [0, 1, 2])


def test_peps3d_interop_python_rust_paths():
    c = _circuit8()
    exact = _sf_vec(c)
    result = sf.run(c, shots=16, method="statevector")
    obs = {"ZIIIIIII": 0.7, "IXIIIZII": -0.4}

    for ansatz in ("peps3d", "peps_3d", "3d_peps"):
        tn = from_sf_state(result, ansatz, grid_shape=(2, 2, 2))
        assert isinstance(tn, PEPS3D)
        assert (tn.Lx, tn.Ly, tn.Lz) == (2, 2, 2)
        assert tn.fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    assert from_sf_state(result.state, "peps3d", grid_shape=(2, 2, 2)).fidelity(
        exact
    ) == pytest.approx(1.0, abs=1e-9)

    default = from_sf_state(result, "peps3d")
    assert (default.Lx, default.Ly, default.Lz) == (1, 1, 8)
    assert default.fidelity(exact) == pytest.approx(1.0, abs=1e-9)

    peps3d = from_sf_state(result, "peps3d", grid_shape=(2, 2, 2))
    copied = from_sf_state(peps3d, "peps3d")
    assert copied is not peps3d
    assert copied.fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    converted = from_sf_state(peps3d, "mps")
    assert isinstance(converted, MPS)
    assert converted.fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    peps2d = from_sf_state(peps3d, "peps", grid_shape=(2, 4))
    assert isinstance(peps2d, PEPS)
    assert (peps2d.Lx, peps2d.Ly) == (2, 4)
    assert peps2d.fidelity(exact) == pytest.approx(1.0, abs=1e-9)

    handle = sf.cat(c, mode="statevector")
    pcat = from_sf_cat(handle, "peps3d", grid_shape=(2, 2, 2))
    assert isinstance(pcat, PEPS3D)
    assert pcat.fidelity(exact) == pytest.approx(1.0, abs=1e-9)

    with pytest.raises(ValueError):
        from_sf_state(result, "peps3d", grid_shape=(2, 4))
    with pytest.raises(ValueError):
        from_sf_state(result, "peps3d", grid_shape=(2, 2, 3))

    for path in ("python", "rust", "auto"):
        py_state = to_sf_state(peps3d, path=path if path != "auto" else "python")
        np.testing.assert_allclose(py_state.numpy(), exact, atol=1e-9)
        rs_state = to_sf_state(peps3d, path="rust")
        assert not isinstance(rs_state, PurePythonState)
        np.testing.assert_allclose(
            np.asarray(rs_state.numpy()).reshape(-1), exact, atol=1e-9
        )
        assert rs_state.n_qubits == 8
        if path != "auto":
            assert isinstance(py_state, PurePythonState) == (path == "python")

    for path in ("python", "rust", "auto"):
        tn = evolve_circuit(
            c, "peps3d", bond_dim=32, path=path, grid_shape=(2, 2, 2)
        )
        assert isinstance(tn, PEPS3D)
        assert (tn.Lx, tn.Ly, tn.Lz) == (2, 2, 2)
        assert tn.fidelity(exact) == pytest.approx(1.0, abs=1e-8)
        assert np.asarray(tn.to_statevector()).size == 256

        res, tn2 = simulate_tn(
            c,
            "peps3d",
            bond_dim=32,
            path=path,
            grid_shape=(2, 2, 2),
            shots=64,
            seed=7,
            return_tn=True,
        )
        assert isinstance(res, sf.results.RunResult)
        assert isinstance(tn2, PEPS3D)
        np.testing.assert_allclose(
            np.asarray(res.statevector).reshape(-1), exact, atol=1e-8
        )
        assert sum(res.counts.values()) == 64
        assert res.counts == simulate_tn(
            c,
            "peps3d",
            bond_dim=32,
            path=path,
            grid_shape=(2, 2, 2),
            shots=64,
            seed=7,
        ).counts
        np.testing.assert_allclose(
            np.asarray(res.state.numpy()).reshape(-1), exact, atol=1e-8
        )
        meta = res.metadata
        assert meta["ansatz"] == "peps3d"
        resolved = meta["path"]
        assert resolved in ("python", "rust")
        if path != "auto":
            assert resolved == path
        assert meta["n_qubits"] == 8
        assert meta["backend"] == f"sf-tn-{resolved}"
        assert meta["method"] == "tn-peps3d"
        assert meta["bond_dim"] == 32
        assert meta["grid_shape"] == (2, 2, 2)
        assert meta["num_parameters"] == tn2.num_parameters
        assert meta["max_bond_dimension"] <= 32
        assert meta["discarded_weight"] == 0.0
        assert complex(res.expectation(obs)) == pytest.approx(
            complex(result.expectation(obs)), abs=1e-8
        )
        if path == "python":
            assert isinstance(res.state, PurePythonState)

    # initial_state in a PEPS3D and Rust dense-decomposition cap
    c2 = sf.Circuit(2).cx(0, 1)
    init = PEPS3D.zero_state(1, 1, 2).apply_circuit(sf.Circuit(2).h(0))
    target = sf.Circuit(2).h(0).cx(0, 1).to_unitary() @ np.eye(4)[0]
    for path in ("python", "rust"):
        evolved = evolve_circuit(
            c2, "peps3d", path=path, grid_shape=(1, 1, 2), initial_state=init
        )
        np.testing.assert_allclose(evolved.to_statevector(), target, atol=1e-12)
    with pytest.raises(ValueError, match="too large to densify"):
        evolve_circuit(
            sf.Circuit(22).h(0), "peps3d", bond_dim=4, path="rust", grid_shape=(1, 1, 22)
        )
    with pytest.raises(ValueError):
        evolve_circuit(c, "peps3d", grid_shape=(2, 4))
    with pytest.raises(ValueError):
        evolve_circuit(c, "peps3d", grid_shape=(2, 2, 3))
