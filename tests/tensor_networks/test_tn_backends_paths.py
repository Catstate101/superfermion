"""Cross-backend / cross-path compatibility matrix for tensor networks."""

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
    evolve_circuit,
    from_sf_cat,
    from_sf_state,
    simulate_tn,
    to_sf_state,
)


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


def _exact(circuit):
    return np.asarray(
        sf.run(circuit, shots=1, method="statevector").statevector,
        dtype=np.complex128,
    ).reshape(-1)


def test_all_superfermion_backends_feed_tensor_networks():
    n = 4
    c = _ladder4()
    exact = _exact(c)
    rho = np.outer(exact, exact.conj())

    r_sv = sf.run(c, shots=64, method="statevector")
    r_mps = sf.run(c, shots=64, method="mps")
    r_mps_raw = sf.run(c, shots=64, method="mps", densify=False)
    r_dm = sf.run(c, shots=64, method="density_matrix")

    # statevector backend -> every pure ansatz that admits a dense vector
    for ansatz in ("mps", "ttn"):
        tn = from_sf_state(r_sv, ansatz)
        assert tn.fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    for grid in ((1, n), (n, 1), (2, 2)):
        peps = from_sf_state(r_sv, "peps", grid_shape=grid)
        assert peps.fidelity(exact) == pytest.approx(1.0, abs=1e-9)
        assert (peps.Lx, peps.Ly) == grid

    # mps backend
    assert from_sf_state(r_mps, "mps").fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    assert from_sf_state(r_mps_raw, "mps").fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    assert from_sf_state(r_mps, "ttn").fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    for grid in ((1, n), (2, 2)):
        assert from_sf_state(
            r_mps, "peps", grid_shape=grid
        ).fidelity(exact) == pytest.approx(1.0, abs=1e-9)

    # density_matrix backend
    mpo = from_sf_state(r_dm, "mpo")
    np.testing.assert_allclose(mpo.to_dense_matrix(), rho, atol=1e-10)
    dm_mps = from_sf_state(r_dm, "mps")
    assert dm_mps.fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    # Density matrices determine the state only up to a global phase; after
    # aligning it, amplitudes must agree at machine precision.
    dm_vec = dm_mps.to_statevector()
    overlap = np.vdot(exact, dm_vec)
    aligned = dm_vec * (np.conj(overlap) / abs(overlap))
    np.testing.assert_allclose(aligned, exact, atol=1e-9)
    assert from_sf_state(r_dm, "ttn").fidelity(exact) == pytest.approx(1.0, abs=1e-9)
    for grid in ((1, n), (2, 2)):
        assert from_sf_state(
            r_dm, "peps", grid_shape=grid
        ).fidelity(exact) == pytest.approx(1.0, abs=1e-9)

    # cat lanes
    for mode, kwargs in (
        ("statevector", {}),
        ("dm", {}),
        ("density_matrix", {}),
        ("mps", {"bond_dim": 32}),
    ):
        handle = sf.cat(c, mode=mode, **kwargs)
        for ansatz in ("mps", "ttn"):
            tn = from_sf_cat(handle, ansatz)
            assert tn.fidelity(exact) == pytest.approx(1.0, abs=1e-9)
        peps = from_sf_cat(handle, "peps", grid_shape=(1, n))
        assert peps.fidelity(exact) == pytest.approx(1.0, abs=1e-9)

    # stabilizer backend and cat stabilizer/clifford lanes
    c_cliff = _ghz3()
    exact_cliff = _exact(c_cliff)
    r_stab = sf.run(c_cliff, shots=16, method="stabilizer")
    assert from_sf_state(
        r_stab.state, "mps", circuit=c_cliff
    ).fidelity(exact_cliff) == pytest.approx(1.0, abs=1e-10)
    assert from_sf_state(
        r_stab, "mps", circuit=c_cliff
    ).fidelity(exact_cliff) == pytest.approx(1.0, abs=1e-10)
    for mode in ("stabilizer", "clifford"):
        handle = sf.cat(c_cliff, mode=mode)
        td = from_sf_cat(handle, "mps", circuit=c_cliff)
        assert td.fidelity(exact_cliff) == pytest.approx(1.0, abs=1e-10)
        tt = from_sf_cat(handle, "ttn", circuit=c_cliff)
        assert tt.fidelity(exact_cliff) == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("ansatz", ["mps", "ttn", "peps"])
@pytest.mark.parametrize("path", ["python", "rust", "auto"])
def test_circuit_evolution_matches_sf_statevector(ansatz, path):
    c = _ladder4()
    exact = _exact(c)
    tn = evolve_circuit(c, ansatz, bond_dim=32, path=path)
    assert tn.fidelity(exact) == pytest.approx(1.0, abs=1e-8)

    result = simulate_tn(c, ansatz, bond_dim=32, path=path, shots=64, seed=5)
    ref = sf.run(c, shots=64, method="statevector")
    np.testing.assert_allclose(np.asarray(result.statevector), exact, atol=1e-8)
    assert result.metadata["ansatz"] == ansatz
    resolved = result.metadata["path"]
    assert resolved in ("python", "rust")
    if path != "auto":
        assert resolved == path
    assert result.metadata["backend"] == f"sf-tn-{resolved}"
    assert sum(result.counts.values()) == 64
    for obs in ("ZIII", {"ZZII": 0.5, "IXIY": -0.5}):
        assert complex(result.expectation(obs)) == pytest.approx(
            complex(ref.expectation(obs)), abs=1e-8
        )
        assert complex(result.variance(obs)) == pytest.approx(
            complex(ref.variance(obs)), abs=1e-8
        )
    assert result.mutual_info([0], [1, 2, 3]) == pytest.approx(
        ref.mutual_info([0], [1, 2, 3]), abs=1e-7
    )


def test_to_sf_state_roundtrip_across_python_and_rust_paths():
    c = _ladder4()
    exact = _exact(c)
    tns = {
        "mps": MPS.zero_state(4).apply_circuit(c),
        "ttn": TTN.zero_state(4).apply_circuit(c),
        "peps": PEPS.zero_state(1, 4).apply_circuit(c),
    }
    for name, tn in tns.items():
        py = to_sf_state(tn, path="python")
        rs = to_sf_state(tn, path="rust")
        assert isinstance(py, PurePythonState)
        np.testing.assert_allclose(py.numpy(), exact, atol=1e-9)
        np.testing.assert_allclose(np.asarray(rs.numpy()), exact, atol=1e-9)
        np.testing.assert_allclose(
            py.probabilities(), np.asarray(rs.probabilities()), atol=1e-10
        )
        assert py.entropy() == pytest.approx(rs.entropy(), abs=1e-10)
        assert py.mean_z() == pytest.approx(rs.mean_z(), abs=1e-10)
        assert py.mutual_info([0], [1, 2, 3]) == pytest.approx(
            rs.mutual_info([0], [1, 2, 3]), abs=1e-9
        )
        np.testing.assert_allclose(
            py.partial_trace([3, 0]).to_density_matrix(),
            np.asarray(rs.partial_trace([3, 0]).numpy()).reshape(4, 4),
            atol=1e-10,
        )

    # MPO conversion yields density-matrix handles on both paths
    mpo = MPO.from_density_matrix(np.outer(exact, exact.conj()), 4)
    for path in ("python", "rust"):
        state = to_sf_state(mpo, path=path)
        assert state.method == "density_matrix"
        flat = np.asarray(state.numpy())
        np.testing.assert_allclose(
            flat.reshape(16, 16), np.outer(exact, exact.conj()), atol=1e-9
        )
        assert state.purity() == pytest.approx(1.0, abs=1e-9)
        assert state.entropy() == pytest.approx(0.0, abs=1e-9)


def test_resource_accounting_and_ansatz_limits():
    rng = np.random.default_rng(90)
    n = 4
    psi = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi = psi / np.linalg.norm(psi)

    mps = MPS.from_statevector(psi, n)
    ttn = TTN.from_statevector(psi, n)
    peps = PEPS.from_statevector(psi, 1, n)
    mera = MERA.random(4, bond_dim=2, seed=3)
    dense_dim = 2**n

    # MPS param count equals sum of (Dl * 2 * Dr)
    assert mps.num_parameters == sum(2 * t.shape[0] * t.shape[2] for t in mps.tensors)
    assert mps.bond_dimensions == [2, 4, 2]
    assert mps.num_parameters == 40
    assert mps.max_bond_dimension <= 2 ** (n // 2)
    assert ttn.num_parameters < dense_dim**2
    assert peps.num_parameters == sum(t.size for t in peps.tensors)
    assert mera.num_parameters == sum(a.size for a in mera.parameter_arrays())
    for tn in (mps, ttn, peps, mera):
        assert tn.nbytes >= 0
        assert np.asarray(tn.to_statevector()).size == dense_dim

    # Exact MPS with max_bond=1 is a product state; truncation recorded
    truncated = MPS.from_statevector(psi, n, max_bond=1)
    assert truncated.max_bond_dimension == 1
    assert truncated.discarded_weight > 0.0
    assert truncated.truncation_events >= 1
    result = simulate_tn(
        sf.Circuit(4).h(0).cx(0, 1).cx(1, 2).cx(2, 3),
        "mps",
        bond_dim=1,
        path="python",
    )
    assert result.metadata["bond_dim"] == 1
    assert result.metadata["truncation_events"] >= 1
    assert result.metadata["discarded_weight"] > 0.0
    assert sum(result.probabilities.values()) == pytest.approx(1.0, abs=1e-9)
