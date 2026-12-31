"""Tests for Superfermion interoperability: State/RunResult/cat/backends/paths."""

from __future__ import annotations

import numpy as np
import pytest

import superfermion as sf
from superfermion.tensor_networks import (
    MERA,
    MPO,
    MPS,
    PEPS,
    PurePythonState,
    TTN,
    apply_observable_dense,
    evolve_circuit,
    from_rust_mps,
    from_sf_cat,
    from_sf_state,
    parse_observable,
    simulate_tn,
    to_sf_state,
)


def _sf_vec(circuit, params=None):
    kwargs = {} if params is None else {"params": params}
    return np.asarray(
        sf.run(circuit, shots=1, method="statevector", **kwargs).statevector,
        dtype=np.complex128,
    ).reshape(-1)


def _ladder4():
    c = sf.Circuit(4)
    c.h(0)
    c.ry(0.41, 1)
    c.rx(-0.33, 2)
    c.rz(0.27, 3)
    c.cx(0, 1)
    c.cx(2, 3)
    c.cx(1, 2)
    c.rz(0.15, 0)
    c.ry(0.22, 3)
    return c


def _ghz3():
    c = sf.Circuit(3)
    c.h(0)
    c.cx(0, 1)
    c.cx(1, 2)
    return c


def _dense_observable_expectation(vec, obs, n):
    terms = parse_observable(obs, n)
    return np.vdot(vec, apply_observable_dense(vec, terms, n))


def test_pure_python_state_statevector_matches_rust_and_dense():
    rng = np.random.default_rng(70)
    n = 3
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi = psi / np.linalg.norm(psi)

    from superfermion._sf_core import State as RustState

    rust = RustState.from_numpy(psi.copy(), n)
    py = PurePythonState(psi, n)

    assert py.method == "statevector"
    assert py.device == "python"
    assert py.shape == (8,)
    assert py.n_qubits == n
    np.testing.assert_allclose(py.numpy(), psi, atol=1e-14)
    np.testing.assert_allclose(py.probabilities(), np.abs(psi) ** 2, atol=1e-14)
    assert py.purity() == pytest.approx(1.0)
    assert py.norm_squared() == pytest.approx(1.0)

    # numpy()/copy() do not alias internal state
    data = py.numpy()
    data[0] = 99.0
    assert abs(py.numpy()[0]) < 1.0
    clone = py.copy()
    clone_vec = clone.numpy()
    clone_vec[0] = 42.0
    assert abs(py.numpy()[0]) < 1.0

    counts = py.sample(shots=300, seed=8)
    assert sum(counts.values()) == 300
    assert counts == py.sample(shots=300, seed=8)

    for obs in ("ZII", "XZY", {"ZZI": 0.5, "IXI": -0.25}):
        expected = _dense_observable_expectation(psi, obs, n)
        assert complex(py.expectation(obs)) == pytest.approx(complex(expected), abs=1e-12)
        terms = parse_observable(obs, n)
        applied = apply_observable_dense(psi, terms, n)
        expected_var = np.vdot(psi, apply_observable_dense(applied, terms, n)) - expected**2
        assert complex(py.variance(obs)) == pytest.approx(complex(expected_var), abs=1e-12)

    # Rust native comparison for a single Pauli term and variance
    rust_terms = [([3, 0, 0], 1.0, 0.0)]
    assert complex(py.expectation("ZII")) == pytest.approx(
        complex(rust.expectation(rust_terms)), abs=1e-12
    )
    assert complex(py.variance("ZII")) == pytest.approx(
        complex(rust.variance(rust_terms)), abs=1e-12
    )

    # parity diagnostics against the native Rust State
    assert py.entropy() == pytest.approx(rust.entropy(), abs=1e-12)
    assert py.mean_z() == pytest.approx(rust.mean_z(), abs=1e-12)
    assert py.fidelity(py) == pytest.approx(rust.fidelity(rust), abs=1e-12)
    for keep in ([0], [2], [2, 0], [1, 2, 0]):
        got = py.partial_trace(keep).to_density_matrix()
        expected_rho = np.asarray(rust.partial_trace(keep).numpy()).reshape(
            2 ** len(keep), 2 ** len(keep)
        )
        np.testing.assert_allclose(got, expected_rho, atol=1e-12)
    assert py.mutual_info([0], [1, 2]) == pytest.approx(
        rust.mutual_info([0], [1, 2]), abs=1e-10
    )

    with pytest.raises(ValueError):
        py.partial_trace([0, 0])
    with pytest.raises(ValueError):
        py.partial_trace([3])
    with pytest.raises(TypeError):
        py.partial_trace(0)
    with pytest.raises(TypeError):
        py.mutual_info(0, [1])
    with pytest.raises(TypeError):
        py.fidelity(psi)
    with pytest.raises(ValueError):
        PurePythonState(psi, 2)
    with pytest.raises(ValueError):
        PurePythonState(np.zeros(8), 3)
    with pytest.raises(ValueError):
        PurePythonState(psi, 3, kind="unknown")


def test_pure_python_state_density_matrix_matches_rust_and_dense():
    rng = np.random.default_rng(71)
    n = 3
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi = psi / np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())

    from superfermion._sf_core import State as RustState

    rust = RustState.from_dm(rho.reshape(-1), n)
    py = PurePythonState(rho, n, kind="density_matrix")
    py_flat = PurePythonState(rho.reshape(-1), n, kind="dm")

    assert py.method == "density_matrix"
    assert py.shape == (8, 8)
    np.testing.assert_allclose(py.to_density_matrix(), rho, atol=1e-14)
    np.testing.assert_allclose(py_flat.to_density_matrix(), rho, atol=1e-14)
    np.testing.assert_allclose(py.numpy(), rho.reshape(-1), atol=1e-14)
    np.testing.assert_allclose(py.probabilities(), np.real(np.diag(rho)), atol=1e-14)
    assert py.purity() == pytest.approx(1.0, abs=1e-12)
    assert py.purity() == pytest.approx(rust.purity(), abs=1e-12)
    assert py.entropy() == pytest.approx(rust.entropy(), abs=1e-12)
    assert py.norm_squared() == pytest.approx(1.0, abs=1e-12)

    obs = {"ZII": 0.7, "IZI": -0.3, "XXI": 0.5}
    terms = parse_observable(obs, n)
    expected = np.vdot(psi, apply_observable_dense(psi, terms, n))
    assert complex(py.expectation(obs)) == pytest.approx(complex(expected), abs=1e-12)
    rust_terms = [([3, 0, 0], 0.7, 0.0), ([0, 3, 0], -0.3, 0.0), ([1, 1, 0], 0.5, 0.0)]
    assert complex(py.expectation(obs)) == pytest.approx(
        complex(rust.expectation(rust_terms)), abs=1e-12
    )
    assert complex(py.variance(obs)) == pytest.approx(
        complex(rust.variance(rust_terms)), abs=1e-12
    )

    keep = [2, 0]
    got = py.partial_trace(keep).to_density_matrix()
    expected_rho = np.asarray(rust.partial_trace(keep).numpy()).reshape(4, 4)
    np.testing.assert_allclose(got, expected_rho, atol=1e-12)
    assert py.mutual_info([0], [1, 2]) == pytest.approx(
        rust.mutual_info([0], [1, 2]), abs=1e-10
    )
    assert py.fidelity(py) == pytest.approx(rust.fidelity(rust), abs=1e-12)

    with pytest.raises(NotImplementedError):
        py.mean_z()
    with pytest.raises(ValueError):
        py.fidelity(PurePythonState(psi, n))

    # mixed state: reset-like dephased Bell state
    rho_mixed = np.diag([0.5, 0.0, 0.0, 0.5]).astype(np.complex128)
    mixed = PurePythonState(rho_mixed, 2, kind="density_matrix")
    assert mixed.purity() == pytest.approx(0.5, abs=1e-12)
    assert mixed.entropy() == pytest.approx(np.log(2.0), abs=1e-12)
    assert mixed.expectation("ZZ") == pytest.approx(1.0, abs=1e-12)
    assert mixed.mutual_info([0], [1]) == pytest.approx(np.log(2.0), abs=1e-12)
    assert mixed.partial_trace([]).to_density_matrix()[0, 0] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        PurePythonState(np.zeros((4, 4)), 2, kind="density_matrix")


def test_from_sf_state_statevector_mps_density_matrix_backends():
    n = 4
    c = _ladder4()
    r_sv = sf.run(c, shots=32, method="statevector")
    exact = np.asarray(r_sv.statevector, dtype=np.complex128).reshape(-1)
    rho = np.outer(exact, exact.conj())

    for ansatz in ("mps", "ttn"):
        tn = from_sf_state(r_sv, ansatz)
        assert tn.fidelity(exact) == pytest.approx(1.0, abs=1e-9)
        tn_state = from_sf_state(r_sv.state, ansatz)
        assert tn_state.fidelity(exact) == pytest.approx(1.0, abs=1e-9)

    peps_default = from_sf_state(r_sv, "peps")
    assert (peps_default.Lx, peps_default.Ly) == (1, n)
    assert peps_default.fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    peps_2d = from_sf_state(r_sv, "peps", grid_shape=(2, 2))
    assert (peps_2d.Lx, peps_2d.Ly) == (2, 2)
    assert peps_2d.fidelity(exact) == pytest.approx(1.0, abs=1e-9)

    mpo_outer = from_sf_state(r_sv, "mpo")
    np.testing.assert_allclose(mpo_outer.to_dense_matrix(), rho, atol=1e-10)
    with pytest.raises(NotImplementedError):
        from_sf_state(r_sv, "mera")
    with pytest.raises(ValueError):
        from_sf_state(r_sv, "no_such_ansatz")
    with pytest.raises(TypeError):
        from_sf_state(object(), "mps")

    # mps backend (densified and native)
    r_mps = sf.run(c, shots=32, method="mps")
    assert from_sf_state(r_mps, "mps").fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    assert from_sf_state(r_mps, "ttn").fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    assert from_sf_state(
        r_mps, "peps", grid_shape=(1, n)
    ).fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    r_mps_nodens = sf.run(c, shots=32, method="mps", densify=False)
    assert from_sf_state(r_mps_nodens, "mps").fidelity(exact) == pytest.approx(1.0, abs=1e-9)

    # density matrix backend: metadata rho is bit-reversed, native state is little-endian
    r_dm = sf.run(c, shots=32, method="density_matrix")
    mpo = from_sf_state(r_dm, "mpo")
    np.testing.assert_allclose(mpo.to_dense_matrix(), rho, atol=1e-10)
    mps_pure = from_sf_state(r_dm, "mps")
    assert mps_pure.fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    assert from_sf_state(r_dm.state, "mps").fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    mpo_state = from_sf_state(r_dm.state, "mpo")
    np.testing.assert_allclose(mpo_state.to_dense_matrix(), rho, atol=1e-10)
    ttn_pure = from_sf_state(r_dm, "ttn")
    assert ttn_pure.fidelity(exact) == pytest.approx(1.0, abs=1e-9)

    # mixed density matrix: MPO allowed, pure-state extraction refused
    rho_mixed = np.diag([0.5, 0.0, 0.0, 0.5]).astype(np.complex128)
    mixed_mpo = from_sf_state(rho_mixed, "mpo")
    np.testing.assert_allclose(mixed_mpo.to_dense_matrix(), rho_mixed, atol=1e-13)
    with pytest.raises(ValueError):
        from_sf_state(rho_mixed, "mps")

    # raw numpy / PurePythonState / existing TN inputs
    assert from_sf_state(exact, "mps").fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    assert from_sf_state(exact, "ttn").fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    assert from_sf_state(PurePythonState(exact, n), "mps").fidelity(exact) == pytest.approx(
        1.0, abs=1e-9
    )
    base = MPS.from_statevector(exact, n)
    copied = from_sf_state(base, "mps")
    assert copied is not base
    assert copied.fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    assert from_sf_state(base, "ttn").fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    mpo_copy = from_sf_state(mpo, "mpo")
    assert mpo_copy is not mpo
    np.testing.assert_allclose(
        mpo_copy.to_dense_matrix(), mpo.to_dense_matrix(), atol=1e-12
    )
    converted = from_sf_state(mpo, "mps")
    assert converted.fidelity(exact) == pytest.approx(1.0, abs=1e-9)


def test_from_sf_state_stabilizer_and_rust_mps_handle():
    c_cliff = _ghz3()
    exact = _sf_vec(c_cliff)
    r_stab = sf.run(c_cliff, shots=16, method="stabilizer")
    from_state = from_sf_state(r_stab.state, "mps", circuit=c_cliff)
    assert from_state.fidelity(exact) == pytest.approx(1.0, abs=1e-10)
    from_result = from_sf_state(r_stab, "mps", circuit=c_cliff)
    assert from_result.fidelity(exact) == pytest.approx(1.0, abs=1e-10)
    from_ttn = from_sf_state(r_stab.state, "ttn", circuit=c_cliff)
    assert from_ttn.fidelity(exact) == pytest.approx(1.0, abs=1e-10)
    with pytest.raises(ValueError):
        from_sf_state(r_stab.state, "mps")
    with pytest.raises(ValueError):
        from_sf_cat(sf.cat(c_cliff, mode="stabilizer"), "mps")

    # Rust evolve_mps handle, including non-adjacent gate routing (perm SWAPs)
    c_nn = sf.Circuit(3)
    c_nn.h(0)
    c_nn.ry(0.31, 1)
    c_nn.cx(0, 2)
    c_nn.rz(-0.22, 2)
    exact_nn = _sf_vec(c_nn)
    handle = c_nn.to_ir().evolve_mps(16)
    mps_from_handle = from_rust_mps(handle)
    assert mps_from_handle.fidelity(exact_nn) == pytest.approx(1.0, abs=1e-10)
    via_state = from_sf_state(handle, "mps")
    assert via_state.fidelity(exact_nn) == pytest.approx(1.0, abs=1e-10)
    via_ttn = from_sf_state(handle, "ttn")
    assert via_ttn.fidelity(exact_nn) == pytest.approx(1.0, abs=1e-10)


def test_from_sf_cat_all_modes_and_symbolic_parameters():
    c = _ghz3()
    exact = _sf_vec(c)
    for mode, kwargs in [
        ("statevector", {}),
        ("dm", {}),
        ("density_matrix", {}),
        ("mps", {"bond_dim": 16}),
    ]:
        handle = sf.cat(c, mode=mode, **kwargs)
        tn = from_sf_cat(handle, "mps")
        assert tn.fidelity(exact) == pytest.approx(1.0, abs=1e-10)
        if mode in ("dm", "density_matrix"):
            mpo = from_sf_cat(handle, "mpo")
            np.testing.assert_allclose(
                mpo.to_dense_matrix(), np.outer(exact, exact.conj()), atol=1e-10
            )
        else:
            ttn = from_sf_cat(handle, "ttn")
            assert ttn.fidelity(exact) == pytest.approx(1.0, abs=1e-10)

    for mode in ("stabilizer", "clifford"):
        handle = sf.cat(c, mode=mode)
        tn = from_sf_cat(handle, "mps", circuit=c)
        assert tn.fidelity(exact) == pytest.approx(1.0, abs=1e-10)
        ttn = from_sf_cat(handle, "ttn", circuit=c)
        assert ttn.fidelity(exact) == pytest.approx(1.0, abs=1e-10)

    theta = sf.param("theta")
    csym = sf.Circuit(2).ry(theta, 0).cx(0, 1)
    values = {"theta": 0.63}
    exact_sym = _sf_vec(csym, values)
    for mode, kwargs in [("statevector", {}), ("mps", {"bond_dim": 8})]:
        handle = sf.cat(csym, mode=mode, **kwargs)
        assert list(handle.parameter_names) == ["theta"]
        with pytest.raises(ValueError):
            from_sf_cat(handle, "mps")
        mps = from_sf_cat(handle, "mps", params=values)
        assert mps.fidelity(exact_sym) == pytest.approx(1.0, abs=1e-10)
        ttn = from_sf_cat(handle, "ttn", params=values)
        assert ttn.fidelity(exact_sym) == pytest.approx(1.0, abs=1e-10)
        peps = from_sf_cat(handle, "peps", params=values, grid_shape=(1, 2))
        assert peps.fidelity(exact_sym) == pytest.approx(1.0, abs=1e-10)

    with pytest.raises(TypeError):
        from_sf_cat(object(), "mps")


def test_to_sf_state_python_and_rust_paths():
    n = 4
    c = _ladder4()
    exact = _sf_vec(c)
    tns = [
        MPS.zero_state(n).apply_circuit(c),
        TTN.zero_state(n).apply_circuit(c),
        PEPS.zero_state(2, 2).apply_circuit(
            sf.Circuit(4).h(0).ry(0.3, 1).cx(0, 1).cx(2, 3).cx(1, 3)
        ),
    ]
    exact_peps = _sf_vec(sf.Circuit(4).h(0).ry(0.3, 1).cx(0, 1).cx(2, 3).cx(1, 3))
    mera = MERA.random(4, bond_dim=2, seed=13)
    tns.append(mera)
    vectors = [exact, exact, exact_peps, mera.to_statevector()]

    for tn, vec in zip(tns, vectors):
        py = to_sf_state(tn, path="python")
        assert isinstance(py, PurePythonState)
        assert py.method == "statevector"
        np.testing.assert_allclose(py.numpy(), vec, atol=1e-9)
        rs = to_sf_state(tn, path="rust")
        assert not isinstance(rs, PurePythonState)
        assert rs.method == "statevector"
        assert rs.n_qubits == n
        np.testing.assert_allclose(np.asarray(rs.numpy()).reshape(-1), vec, atol=1e-9)
        auto = to_sf_state(tn, path="auto")
        np.testing.assert_allclose(np.asarray(auto.numpy()).reshape(-1), vec, atol=1e-9)

        # native Rust state diagnostics match PurePythonState parity methods
        assert rs.entropy() == pytest.approx(py.entropy(), abs=1e-10)
        assert rs.mean_z() == pytest.approx(py.mean_z(), abs=1e-10)
        assert rs.mutual_info([0], [1, 2, 3]) == pytest.approx(
            py.mutual_info([0], [1, 2, 3]), abs=1e-9
        )
        keep = [2, 0]
        np.testing.assert_allclose(
            np.asarray(rs.partial_trace(keep).numpy()).reshape(4, 4),
            py.partial_trace(keep).to_density_matrix(),
            atol=1e-10,
        )
        obs = {"ZIII": 0.6, "IXIZ": -0.3}
        assert complex(rs.expectation([([3, 0, 0, 0], 1.0, 0.0)])) == pytest.approx(
            complex(py.expectation("ZIII")), abs=1e-9
        )
        assert complex(py.expectation(obs)) == pytest.approx(
            complex(_dense_observable_expectation(vec, obs, n)), abs=1e-8
        )

    r_dm = sf.run(c, shots=8, method="density_matrix")
    mpo = from_sf_state(r_dm, "mpo")
    rho = np.outer(exact, exact.conj())
    py_dm = to_sf_state(mpo, path="python")
    rs_dm = to_sf_state(mpo, path="rust")
    assert py_dm.method == "density_matrix"
    assert rs_dm.method == "density_matrix"
    np.testing.assert_allclose(py_dm.to_density_matrix(), rho, atol=1e-9)
    np.testing.assert_allclose(
        np.asarray(rs_dm.numpy()).reshape(16, 16), rho, atol=1e-9
    )
    assert rs_dm.entropy() == pytest.approx(py_dm.entropy(), abs=1e-10)
    assert rs_dm.purity() == pytest.approx(py_dm.purity(), abs=1e-10)

    with pytest.raises(ValueError):
        to_sf_state(tns[0], path="nope")


def test_evolve_circuit_and_simulate_tn_both_paths():
    n = 4
    c = _ladder4()
    exact = _sf_vec(c)
    exact_result = sf.run(c, shots=64, method="statevector")
    obs = {"ZIII": 0.7, "IXIY": -0.4, "ZZZZ": 0.3}

    for ansatz in ("mps", "ttn", "peps"):
        for path in ("python", "rust", "auto"):
            tn = evolve_circuit(c, ansatz, bond_dim=32, path=path)
            assert isinstance(tn, {"mps": MPS, "ttn": TTN, "peps": PEPS}[ansatz])
            assert tn.fidelity(exact) == pytest.approx(1.0, abs=1e-8)
            assert np.asarray(tn.to_statevector()).size == 16

            res, tn2 = simulate_tn(
                c,
                ansatz,
                bond_dim=32,
                path=path,
                shots=128,
                seed=7,
                return_tn=True,
            )
            assert isinstance(res, sf.results.RunResult)
            assert tn2 is not None
            np.testing.assert_allclose(
                np.asarray(res.statevector).reshape(-1), exact, atol=1e-8
            )
            assert sum(res.counts.values()) == 128
            assert res.counts == simulate_tn(
                c, ansatz, bond_dim=32, path=path, shots=128, seed=7
            ).counts
            np.testing.assert_allclose(
                np.asarray(res.state.numpy()).reshape(-1), exact, atol=1e-8
            )
            meta = res.metadata
            assert meta["ansatz"] == ansatz
            resolved = meta["path"]
            assert resolved in ("python", "rust")
            if path != "auto":
                assert resolved == path
            assert meta["n_qubits"] == n
            assert meta["backend"] == f"sf-tn-{resolved}"
            assert meta["method"] == f"tn-{ansatz}"
            assert meta["bond_dim"] == 32
            assert meta["num_parameters"] == tn.num_parameters
            assert meta["max_bond_dimension"] <= 32
            assert meta["discarded_weight"] == 0.0
            for key in set(res.probabilities) | set(exact_result.probabilities):
                assert res.probabilities.get(key, 0.0) == pytest.approx(
                    exact_result.probabilities.get(key, 0.0), abs=1e-8
                )

            assert complex(res.expectation(obs)) == pytest.approx(
                complex(exact_result.expectation(obs)), abs=1e-8
            )
            assert complex(res.variance(obs)) == pytest.approx(
                complex(exact_result.variance(obs)), abs=1e-8
            )
            assert res.mutual_info([0], [1, 2, 3]) == pytest.approx(
                exact_result.mutual_info([0], [1, 2, 3]), abs=1e-7
            )
            if path == "python":
                assert isinstance(res.state, PurePythonState)

    # symbolic parameters
    theta = sf.param("theta")
    csym = sf.Circuit(3).ry(theta, 0).cx(0, 1).cx(1, 2)
    values = {"theta": 0.47}
    exact_sym = _sf_vec(csym, values)
    res_sym = simulate_tn(
        csym, "mps", bond_dim=16, path="python", params=values, shots=32, seed=3
    )
    np.testing.assert_allclose(np.asarray(res_sym.statevector), exact_sym, atol=1e-10)
    assert res_sym.metadata["parameter_values"]["theta"] == pytest.approx(0.47)
    with pytest.raises(ValueError):
        simulate_tn(csym, "mps", path="python")

    # 2D PEPS on both python and rust paths
    c2d = sf.Circuit(4).h(0).ry(0.3, 1).cx(0, 1).cx(2, 3).cx(1, 3)
    exact2d = _sf_vec(c2d)
    peps2d = evolve_circuit(c2d, "peps", bond_dim=4, path="python", grid_shape=(2, 2))
    assert (peps2d.Lx, peps2d.Ly) == (2, 2)
    assert peps2d.fidelity(exact2d) == pytest.approx(1.0, abs=1e-9)
    peps2d_rust = evolve_circuit(c2d, "peps", bond_dim=4, path="rust", grid_shape=(2, 2))
    assert (peps2d_rust.Lx, peps2d_rust.Ly) == (2, 2)
    assert peps2d_rust.fidelity(exact2d) == pytest.approx(1.0, abs=1e-9)
    peps2d_rust_auto = evolve_circuit(c2d, "peps", bond_dim=4, path="auto", grid_shape=(2, 2))
    assert (peps2d_rust_auto.Lx, peps2d_rust_auto.Ly) == (2, 2)
    assert peps2d_rust_auto.fidelity(exact2d) == pytest.approx(1.0, abs=1e-9)

    # Rust path with bond_dim=None uses the exact Schmidt rank cap
    full_rust = evolve_circuit(c, "mps", bond_dim=None, path="rust")
    assert full_rust.fidelity(exact) == pytest.approx(1.0, abs=1e-8)

    # initial_state on both python and rust paths
    c1 = sf.Circuit(2).h(0)
    c2 = sf.Circuit(2).cx(0, 1)
    init = MPS.zero_state(2).apply_circuit(c1)
    target_init = sf.Circuit(2).h(0).cx(0, 1).to_unitary() @ np.eye(4)[0]
    evolved = evolve_circuit(c2, "mps", path="python", initial_state=init)
    np.testing.assert_allclose(evolved.to_statevector(), target_init, atol=1e-12)
    evolved_rust = evolve_circuit(c2, "mps", path="rust", initial_state=init)
    np.testing.assert_allclose(evolved_rust.to_statevector(), target_init, atol=1e-12)
    init_vec = init.to_statevector()
    for path in ("python", "rust"):
        evolved_vec = evolve_circuit(c2, "mps", path=path, initial_state=init_vec)
        np.testing.assert_allclose(evolved_vec.to_statevector(), target_init, atol=1e-12)
    init_handle = to_sf_state(init, path="rust")
    evolved_handle = evolve_circuit(c2, "mps", path="rust", initial_state=init_handle)
    np.testing.assert_allclose(evolved_handle.to_statevector(), target_init, atol=1e-12)
    for ansatz in ("ttn", "peps"):
        tn_init = evolve_circuit(c2, ansatz, path="rust", initial_state=init)
        assert tn_init.fidelity(target_init) == pytest.approx(1.0, abs=1e-12)
    dm_handle = PurePythonState(np.eye(4) / 4, 2, kind="density_matrix")
    mpo_init = MPO.from_density_matrix(np.eye(4) / 4, 2)
    for bad in (dm_handle, mpo_init):
        for path in ("python", "rust"):
            with pytest.raises(ValueError):
                evolve_circuit(c2, "mps", path=path, initial_state=bad)
    init_11 = np.zeros(1 << 11, dtype=np.complex128)
    init_11[0] = 1.0
    with pytest.raises(ValueError):
        evolve_circuit(
            sf.Circuit(11).h(0), "mps", bond_dim=8, path="rust", initial_state=init_11
        )

    with pytest.raises(NotImplementedError):
        evolve_circuit(c, "mera")
    with pytest.raises(NotImplementedError):
        evolve_circuit(c, "mpo")
    with pytest.raises(NotImplementedError):
        simulate_tn(c, "mera")
    with pytest.raises(ValueError):
        evolve_circuit(c, "mps", path="invalid")
    with pytest.raises(ValueError):
        evolve_circuit(c, "bad_ansatz")
