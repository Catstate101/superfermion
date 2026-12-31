"""Regression tests for the tensor-network audit fixes (P1/P2/P3)."""

from __future__ import annotations

import types

import numpy as np
import pytest

import superfermion as sf
from superfermion.tensor_networks import (
    MERA,
    MPO,
    MPS,
    PEPS,
    PEPS3D,
    TTN,
    PurePythonState,
    TensorNetwork,
    from_sf_state,
    iter_circuit_gates,
    parse_observable,
    pauli_matrix,
    sample_counts_from_probabilities,
    simulate_tn,
    svd_truncate,
    to_sf_state,
)
from superfermion.tensor_networks import core as core_mod
from superfermion.tensor_networks.interop import _metadata_param_values

_SWAP4 = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
    dtype=np.complex128,
)
_I2 = np.eye(2, dtype=np.complex128)
_I4 = np.eye(4, dtype=np.complex128)


def _record(name, qubits, matrix, params=()):
    return types.SimpleNamespace(
        name=name,
        qubits=list(qubits),
        params=list(params),
        matrix=np.asarray(matrix, dtype=np.complex128),
    )


def _fake_circuit(*records):
    return types.SimpleNamespace(_gates=list(records))


def _bell_pair_product():
    psi = np.zeros(64, dtype=np.complex128)
    for b0 in (0, 1):
        for b1 in (0, 1):
            for b2 in (0, 1):
                psi[3 * b0 + 12 * b1 + 48 * b2] = 1.0 / np.sqrt(8.0)
    return psi


def test_qubit_index_validation_across_gate_apis():
    mps = MPS.zero_state(3)
    ttn = TTN.zero_state(3)
    peps = PEPS.zero_state(2, 2)
    peps3 = PEPS3D.zero_state(2, 2, 1)

    for net in (mps, ttn):
        with pytest.raises(ValueError):
            net.copy().apply_one_site_gate(_I2, -1)
        with pytest.raises(ValueError):
            net.copy().apply_one_site_gate(_I2, 3)
        with pytest.raises(ValueError):
            net.copy().apply_one_site_gate(_I2, True)
        with pytest.raises(ValueError):
            net.copy().apply_two_site_gate(_I4, [-1, 0])
        with pytest.raises(ValueError):
            net.copy().apply_two_site_gate(_I4, [0, 3])
        with pytest.raises(ValueError):
            net.copy().apply_two_site_gate(_I4, [0, 0])
        with pytest.raises(ValueError):
            net.copy().apply_gate(_I2, True)
        with pytest.raises(ValueError):
            net.copy().apply_gate(_I4, [0, 3])

    for net in (peps, peps3):
        with pytest.raises(ValueError):
            net.copy().apply_one_site_gate(_I2, -1)
        with pytest.raises(ValueError):
            net.copy().apply_one_site_gate(_I2, 4)
        with pytest.raises(ValueError):
            net.copy().apply_one_site_gate(_I2, True)
        with pytest.raises(ValueError):
            net.copy().apply_two_site_gate(_I4, [-1, 0])
        with pytest.raises(ValueError):
            net.copy().apply_two_site_gate(_I4, [0, 4])
        with pytest.raises(ValueError):
            net.copy().apply_two_site_gate(_I4, [0, 0])
        with pytest.raises(ValueError):
            net.copy().apply_gate(_I2, True)

    # Repeated-qubit two-site gates in circuits must raise (not be skipped)
    repeated = _fake_circuit(_record("custom", [0, 0], _I4))
    with pytest.raises(ValueError):
        (peps.copy()).apply_circuit(repeated)
    with pytest.raises(ValueError):
        (peps3.copy()).apply_circuit(repeated)

    # Out-of-range circuit gate qubits are validated before indexing
    out_of_range = _fake_circuit(_record("custom", [2], _I2))
    for net in (MPS.zero_state(2), TTN.zero_state(2), PEPS.zero_state(1, 2), PEPS3D.zero_state(1, 1, 2)):
        with pytest.raises(ValueError):
            net.copy().apply_circuit(out_of_range)


def test_mps_routing_swaps_are_exact_under_user_bond_cap():
    psi = _bell_pair_product()
    base = MPS.from_statevector(psi, 6)
    assert base.max_bond_dimension <= 2

    adjacent = MPS.from_statevector(psi, 6)
    adjacent.apply_two_site_gate(_I4, [0, 1], max_bond=2)
    assert adjacent.discarded_weight == pytest.approx(0.0, abs=1e-12)
    assert adjacent.truncation_events == 0
    assert adjacent.fidelity(psi) == pytest.approx(1.0, abs=1e-10)

    remote = MPS.from_statevector(psi, 6)
    remote.apply_two_site_gate(_I4, [0, 4], max_bond=2)
    assert remote.discarded_weight == pytest.approx(0.0, abs=1e-12)
    assert remote.truncation_events == 0
    assert remote.fidelity(psi) == pytest.approx(1.0, abs=1e-10)

    circuit_net = MPS.from_statevector(psi, 6)
    circuit = _fake_circuit(_record("custom", [0, 4], _I4))
    circuit_net.apply_circuit(circuit, max_bond=2)
    assert circuit_net.discarded_weight == pytest.approx(0.0, abs=1e-12)
    assert circuit_net.truncation_events == 0
    assert circuit_net.fidelity(psi) == pytest.approx(1.0, abs=1e-10)


def test_peps_routing_swaps_are_exact_under_user_bond_cap():
    rng = np.random.default_rng(11)
    vec = rng.normal(size=16) + 1j * rng.normal(size=16)
    vec /= np.linalg.norm(vec)
    circuit = lambda: _fake_circuit(_record("custom", [0, 3], _I4))

    def reference(peps_obj, path, cap):
        ref = peps_obj.copy()
        for i in range(len(path) - 2):
            ref.apply_two_site_gate(
                _SWAP4, [path[i], path[i + 1]], max_bond=None, cutoff=0.0
            )
        ref.apply_two_site_gate(_I4, [path[-2], path[-1]], max_bond=cap, cutoff=0.0)
        for i in range(len(path) - 3, -1, -1):
            ref.apply_two_site_gate(
                _SWAP4, [path[i], path[i + 1]], max_bond=None, cutoff=0.0
            )
        return ref

    for factory in (PEPS, PEPS3D):
        if factory is PEPS:
            base = PEPS.from_statevector(vec, 2, 2, n_qubits=4, max_bond=4)
        else:
            base = PEPS3D.from_statevector(vec, 2, 2, 1, n_qubits=4, max_bond=4)
        assert base.fidelity(vec) == pytest.approx(1.0, abs=1e-10)

        exact_net = base.copy()
        exact_net.apply_circuit(circuit(), max_bond=4)
        assert exact_net.fidelity(vec) == pytest.approx(1.0, abs=1e-10)
        assert exact_net.discarded_weight == pytest.approx(0.0, abs=1e-12)
        assert exact_net.truncation_events == 0

        path = base._grid_path(0, 3)
        got = base.copy()
        got.apply_circuit(circuit(), max_bond=2)
        expected = reference(base, path, 2)
        assert got.discarded_weight == pytest.approx(expected.discarded_weight, abs=1e-9)
        assert got.truncation_events == expected.truncation_events
        assert got.fidelity(vec) == pytest.approx(expected.fidelity(vec), abs=1e-9)
        # Only the final physical gate truncation is counted (1 event), not
        # the routing SWAPs.
        assert got.truncation_events == 1


def test_cumulative_cutoff_semantics_and_validation():
    _, s, _, dropped = svd_truncate(np.diag([1.0, 0.09, 0.08]), cutoff=0.01)
    assert s.size == 2
    assert dropped == pytest.approx(0.08**2, abs=1e-12)

    for kwargs in (
        {"max_bond": 0},
        {"max_bond": -1},
        {"max_bond": True},
        {"cutoff": -0.01},
        {"cutoff": float("nan")},
        {"cutoff": True},
    ):
        with pytest.raises(ValueError):
            svd_truncate(np.eye(2), **kwargs)

    s_vals = np.array([1.0, 0.09, 0.08])
    s_vals = s_vals / np.linalg.norm(s_vals)
    r = np.sqrt(0.5)
    bell_basis = [
        np.array([1.0, 0.0, 0.0, 1.0]) * r,
        np.array([1.0, 0.0, 0.0, -1.0]) * r,
        np.array([0.0, 1.0, 1.0, 0.0]) * r,
    ]
    # |psi> = sum_k s_k |Bell_k>_L |Bell_k>_R so outer cuts have Schmidt
    # [1/sqrt(2), 1/sqrt(2)] and only the middle cut sees [s0, s1, s2].
    psi = np.zeros(16, dtype=np.complex128)
    for k in range(3):
        psi += s_vals[k] * np.kron(bell_basis[k], bell_basis[k])
    assert MPS.from_statevector(psi, 4).bond_dimensions == [2, 3, 2]
    mps = MPS.from_statevector(psi, 4, cutoff=0.01)
    assert mps.bond_dimensions == [2, 2, 2]
    assert mps.truncation_events == 1
    assert mps.discarded_weight == pytest.approx(s_vals[2] ** 2, abs=1e-6)
    assert mps.fidelity(psi) == pytest.approx(1.0 - s_vals[2] ** 2, abs=1e-10)

    for bad in (0, -1, True):
        with pytest.raises(ValueError):
            MPS.from_statevector(psi, 4, max_bond=bad)
    for bad_cut in (-0.1, float("inf"), True):
        with pytest.raises(ValueError):
            MPS.from_statevector(psi, 4, cutoff=bad_cut)


def test_to_sf_state_python_path_preserves_raw_norm_and_trace():
    mps = MPS.from_statevector(np.array([1.0, 1.0]), 1)
    py_raw = to_sf_state(mps, path="python", normalize=False)
    assert np.linalg.norm(np.asarray(py_raw.numpy())) == pytest.approx(np.sqrt(2.0))
    assert np.linalg.norm(np.asarray(py_raw.copy().numpy())) == pytest.approx(np.sqrt(2.0))
    py_norm = to_sf_state(mps, path="python", normalize=True)
    assert np.linalg.norm(np.asarray(py_norm.numpy())) == pytest.approx(1.0)

    rho = np.diag([2.0, 0.0]).astype(np.complex128)
    mpo = MPO.from_dense_matrix(rho, 1)
    py_dm = to_sf_state(mpo, path="python", normalize=False)
    assert np.trace(py_dm.to_density_matrix()) == pytest.approx(2.0)
    assert np.trace(py_dm.copy().to_density_matrix()) == pytest.approx(2.0)
    py_dm_norm = to_sf_state(mpo, path="python", normalize=True)
    assert np.trace(py_dm_norm.to_density_matrix()) == pytest.approx(1.0)

    raw_state = PurePythonState([2.0, 0.0], 1, normalize=False)
    assert np.linalg.norm(raw_state.numpy()) == pytest.approx(2.0)
    assert raw_state.norm_squared() == pytest.approx(4.0)
    assert np.linalg.norm(PurePythonState([2.0, 0.0], 1).numpy()) == pytest.approx(1.0)
    raw_dm = PurePythonState(np.diag([2.0, 0.0]), 1, kind="density_matrix", normalize=False)
    assert np.trace(raw_dm.to_density_matrix()) == pytest.approx(2.0)
    assert np.trace(raw_dm.copy().to_density_matrix()) == pytest.approx(2.0)

    # Rust path preserves the same raw scaling when available
    rust_raw = to_sf_state(mps, path="rust", normalize=False)
    assert np.linalg.norm(np.asarray(rust_raw.numpy())) == pytest.approx(np.sqrt(2.0))
    rust_norm = to_sf_state(mps, path="rust", normalize=True)
    assert np.linalg.norm(np.asarray(rust_norm.numpy())) == pytest.approx(1.0)


def test_mpo_from_pauli_terms_return_terms_and_counters():
    obs = {"XZI": 0.5, "YIY": -0.25}
    result = MPO.from_pauli_terms(obs, 3, return_terms=True)
    assert isinstance(result, tuple) and len(result) == 2
    mpo, terms = result
    assert isinstance(mpo, MPO)
    assert isinstance(terms, list)
    parsed = {tuple(c): complex(v) for c, v in parse_observable(obs, 3)}
    got_terms = {tuple(c): complex(v) for c, v in terms}
    assert got_terms.keys() == parsed.keys()
    for key in parsed:
        assert got_terms[key] == pytest.approx(parsed[key])
    ref = MPO.from_pauli_terms(obs, 3)
    assert isinstance(ref, MPO)
    np.testing.assert_allclose(
        mpo.to_dense_matrix(), ref.to_dense_matrix(), atol=1e-12
    )

    base = MPO.identity(2)
    base.discarded_weight = 0.125
    base.truncation_events = 3
    copy = base.copy()
    assert copy.discarded_weight == 0.125
    assert copy.truncation_events == 3
    assert copy.tensors[0] is not base.tensors[0]
    zero = MPO.product_operators([np.zeros((2, 2)), np.zeros((2, 2))])
    added = base.add(zero)
    assert added.discarded_weight == pytest.approx(0.125)
    assert added.truncation_events == 3
    scaled = base.scale(2.0)
    assert scaled.discarded_weight == pytest.approx(0.125)
    assert scaled.truncation_events == 3
    multiplied = base.multiply(MPO.identity(2))
    assert multiplied.discarded_weight == pytest.approx(0.125)
    assert multiplied.truncation_events == 3

    ghz = MPS.ghz_state(2)
    constrained = MPS([t.copy() for t in ghz.tensors], max_bond=1)
    constrained.discarded_weight = 0.25
    constrained.truncation_events = 2
    out = MPO.identity(2).apply(constrained)
    assert out.bond_dimensions == [1]
    assert out.max_bond == 1
    assert out.discarded_weight == pytest.approx(0.75, abs=1e-9)
    assert out.truncation_events == 3


def test_ttn_random_tree_n1_and_compress_bookkeeping():
    for n in range(1, 9):
        ttn = TTN.random_tree(n, bond_dim=2, seed=n + 3)
        assert ttn.n_qubits == n
        assert ttn.norm_squared() == pytest.approx(1.0, abs=1e-10)
        ttn._validate_edges()
    one = TTN.random_tree(1, bond_dim=2, seed=3)
    assert one.tensors[one.root].shape == (1, 2)
    assert one.num_parameters == 2
    assert one.bond_dimensions == []

    ttn = TTN.random_tree(4, bond_dim=2, seed=5)
    ttn.discarded_weight = 0.5
    ttn.truncation_events = 7
    stored = ttn.max_bond
    ttn.compress()
    assert ttn.max_bond == stored
    assert ttn.discarded_weight == pytest.approx(0.5)
    assert ttn.truncation_events == 7
    ttn.compress(max_bond=1)
    assert ttn.max_bond == 1
    assert ttn.discarded_weight >= 0.5
    assert ttn.truncation_events >= 7


def test_ttn_and_mps_from_statevector_empty_and_mp_error_quality():
    with pytest.raises(ValueError):
        TTN.from_statevector([], None)
    with pytest.raises(ValueError):
        TTN.from_statevector([], n_qubits=0)
    with pytest.raises(ValueError):
        TTN.from_statevector(np.ones(3), None)
    with pytest.raises(ValueError):
        MPS.from_statevector([], None)
    with pytest.raises(ValueError):
        MPS.from_statevector(np.ones(3), None)

    with pytest.raises(ValueError):
        MPO.identity(0)
    with pytest.raises(ValueError):
        MPO.identity(True)
    with pytest.raises(ValueError):
        MPO.from_dense_matrix([[1.0]])
    with pytest.raises(ValueError):
        MPO.from_dense_matrix(np.eye(2), n_qubits=0)
    with pytest.raises(ValueError):
        MPO.from_pauli_terms("ZI", 0)


def test_mps_n1_attributes_and_validation():
    vec = np.array([0.6, 0.8], dtype=np.complex128)
    mps = MPS.from_statevector(vec, 1, max_bond=1, cutoff=0.5)
    assert mps.n_qubits == 1
    assert mps.max_bond == 1
    assert mps.cutoff == 0.5
    assert mps.bond_dimensions == []
    np.testing.assert_allclose(mps.to_statevector(), vec, atol=1e-14)
    with pytest.raises(ValueError):
        MPS.from_statevector(np.ones(3), 1)
    with pytest.raises(ValueError):
        MPS.from_statevector(vec, 0)


def test_from_sf_state_kind_disambiguation_and_copy():
    bell = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    square = bell.reshape(2, 2)
    with pytest.raises(ValueError) as excinfo:
        from_sf_state(square, "mps")
    assert "kind='statevector'" in str(excinfo.value)
    converted = from_sf_state(square, "mps", kind="statevector")
    assert converted.n_qubits == 2
    assert converted.fidelity(bell) == pytest.approx(1.0, abs=1e-10)
    with pytest.raises(ValueError):
        from_sf_state(bell, "mps", kind="bogus")
    dm = np.diag([0.7, 0.3]).astype(np.complex128)
    mpo = from_sf_state(dm.reshape(4), "mpo", kind="density_matrix")
    np.testing.assert_allclose(mpo.to_dense_matrix(), dm, atol=1e-12)
    mpo2 = from_sf_state(mpo, "mpo")
    assert mpo2 is not mpo
    np.testing.assert_allclose(
        mpo2.to_dense_matrix(), mpo.to_dense_matrix(), atol=1e-12
    )


def test_simulate_tn_seed_none_is_random_on_both_paths():
    circuit = sf.Circuit(4).h(0).h(1).h(2).h(3)
    for path in ("python", "rust"):
        first = simulate_tn(circuit, "mps", bond_dim=32, path=path, shots=400)
        second = simulate_tn(circuit, "mps", bond_dim=32, path=path, shots=400)
        assert sum(first.counts.values()) == 400
        assert first.counts != second.counts


def test_iter_circuit_gates_errors_and_complex_metadata():
    with pytest.raises(TypeError):
        list(iter_circuit_gates(types.SimpleNamespace(_gates=[]), {"theta": 1.0}))

    class _BadBind:
        _gates = []

        def bind(self, params):
            raise RuntimeError("boom")

    with pytest.raises(ValueError) as excinfo:
        list(iter_circuit_gates(_BadBind(), {"theta": 1.0}))
    assert "failed to bind" in str(excinfo.value)

    complex_rec = _record("rz", [0], None, params=[1 + 2j])
    with pytest.raises(ValueError):
        list(iter_circuit_gates(_fake_circuit(complex_rec)))

    meta = _metadata_param_values(
        {"theta": 0.5, "z": 1 + 2j, "tiny": 0.25 + 1e-16j}
    )
    assert meta["theta"] == 0.5 and isinstance(meta["theta"], float)
    assert meta["z"] == 1 + 2j
    assert meta["tiny"] == pytest.approx(0.25)


def test_sample_counts_validation():
    probs = np.array([0.25, 0.25, 0.5])
    with pytest.raises(ValueError):
        sample_counts_from_probabilities(probs, 10, 1)
    with pytest.raises(ValueError):
        sample_counts_from_probabilities(np.array([0.5, 0.5]), -1, 1)
    with pytest.raises(ValueError):
        sample_counts_from_probabilities(np.array([0.5, 0.5]), 10, 0)
    with pytest.raises(ValueError):
        sample_counts_from_probabilities(np.array([0.5, 0.5]), True, 1)
    assert sample_counts_from_probabilities(np.array([0.5, 0.5]), 0, 1) == {}
    counts = sample_counts_from_probabilities(
        np.array([0.25, 0.25, 0.25, 0.25]), 20, 2, seed=4
    )
    assert sum(counts.values()) == 20
    assert all(len(key) == 2 for key in counts)
    count_float = sample_counts_from_probabilities(
        np.array([0.5, 0.5]), 2.0, 1, seed=1
    )
    assert sum(count_float.values()) == 2


def test_tensor_network_edge_cases(monkeypatch):
    empty = TensorNetwork()
    assert complex(empty.contract()) == pytest.approx(1.0)
    assert complex(empty.contract(output_inds=[])) == pytest.approx(1.0)
    with pytest.raises(KeyError):
        empty.contract(output_inds=["x"])
    with pytest.raises(ValueError):
        empty.contract(output_inds=["x", "x"])
    with pytest.raises(TypeError):
        empty.add_tensor("t", np.ones((2, 2)), "ab")

    trace = TensorNetwork()
    trace.add_tensor("t", np.ones((2, 3)), ("y", "y"))
    assert trace.bond_indices == []
    with pytest.raises(ValueError):
        trace.index_dim("y")
    with pytest.raises(ValueError):
        trace.check_dimensions()

    shared = TensorNetwork()
    shared.add_tensor("a", np.zeros((2, 2)), ("i", "j"))
    shared.add_tensor("b", np.zeros((2, 2)), ("j", "k"))
    shared.add_tensor("c", np.zeros((2, 2)), ("j", "k"))
    assert shared.open_indices == ["i"]
    assert shared.bond_indices == ["k"]

    mat = TensorNetwork()
    A = np.array([[1, 2], [3, 4]], dtype=np.complex128)
    B = np.array([[5, 6], [7, 8]], dtype=np.complex128)
    mat.add_tensor("a", A, ("i", "j"))
    mat.add_tensor("b", B, ("j", "k"))
    monkeypatch.setattr(core_mod, "_opt_einsum_mod", None)
    np.testing.assert_allclose(mat.contract(optimize="auto"), A @ B, atol=1e-12)
    np.testing.assert_allclose(mat.contract(optimize="auto-hq"), A @ B, atol=1e-12)
    np.testing.assert_allclose(mat.contract(optimize="greedy"), A @ B, atol=1e-12)
    np.testing.assert_allclose(mat.contract(optimize="optimal"), A @ B, atol=1e-12)
    with pytest.raises(ValueError):
        mat.contract(optimize="bogus-strategy")


def test_pauli_matrix_observable_and_random_normalization():
    with pytest.raises(ValueError):
        pauli_matrix("A")
    with pytest.raises(ValueError):
        pauli_matrix(7)
    with pytest.raises(ValueError):
        pauli_matrix(True)

    terms = parse_observable(("X", "Z"), None)
    assert [tuple(codes) for codes, _ in terms] == [(1,), (3,)]
    assert parse_observable({}, 2) == []

    peps = PEPS.random_peps(2, 2, 2, seed=7)
    assert peps.norm_squared() == pytest.approx(1.0, abs=1e-10)
    assert peps.norm() == pytest.approx(1.0, abs=1e-10)
    peps3 = PEPS3D.random_peps(2, 1, 1, 2, seed=7)
    assert peps3.norm_squared() == pytest.approx(1.0, abs=1e-10)
    assert peps3.norm() == pytest.approx(1.0, abs=1e-10)


def test_mera_n2_bond_dim_validation():
    mera2 = MERA.random(2, seed=5)
    assert mera2.n_qubits == 2
    assert mera2.bond_dim == 2
    vec = mera2.to_statevector()
    assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError):
        MERA.random(2, bond_dim=3)
    with pytest.raises(ValueError):
        MERA.random(2, bond_dim=1)
    with pytest.raises(ValueError):
        MERA.from_arrays(
            2,
            mera2.unitaries,
            mera2.isometries,
            mera2.top,
            bond_dim=3,
        )
    with pytest.raises(ValueError):
        MERA.random(4, bond_dim=5)
    mera4 = MERA.random(4, bond_dim=2, seed=7)
    assert np.linalg.norm(mera4.to_statevector()) == pytest.approx(1.0, abs=1e-10)
