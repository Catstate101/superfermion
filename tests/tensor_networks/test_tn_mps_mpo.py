"""Tests for Matrix Product States (MPS) and Matrix Product Operators (MPO)."""

from __future__ import annotations

import numpy as np
import pytest

import superfermion as sf
from superfermion.tensor_networks import (
    MPO,
    MPS,
    apply_observable_dense,
    pauli_matrix,
    parse_observable,
    svd_truncate,
    vec_to_tensor,
)
from superfermion.tensor_networks._common import TRUNCATION_WEIGHT_TOL


def _sf_vec(circuit, params=None):
    if params is None:
        return np.asarray(
            sf.run(circuit, shots=1, method="statevector").statevector,
            dtype=np.complex128,
        ).reshape(-1)
    return np.asarray(
        sf.run(circuit, shots=1, method="statevector", params=params).statevector,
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


def _bell4():
    c = sf.Circuit(4)
    c.h(0)
    c.cx(0, 1)
    c.ry(0.3, 2)
    c.cx(2, 3)
    return c


def test_mps_constructors_and_ghz_state():
    mps = MPS.product_state(["0", "1", 0, 1])
    vec = mps.to_statevector()
    expected = np.zeros(16, dtype=np.complex128)
    expected[0b1010] = 1.0
    np.testing.assert_allclose(vec, expected, atol=1e-14)
    assert mps.num_parameters == 8
    assert mps.max_bond_dimension == 1
    assert mps.bond_dimensions == [1, 1, 1]

    zero = MPS.zero_state(3)
    np.testing.assert_allclose(zero.to_statevector(), [1, 0, 0, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(zero.to_dense(), vec_to_tensor(zero.to_statevector(), 3))

    for n in (1, 2, 4):
        ghz = MPS.ghz_state(n)
        v = ghz.to_statevector()
        target = np.zeros(2**n, dtype=np.complex128)
        target[0] = target[-1] = 1.0 / np.sqrt(2.0)
        np.testing.assert_allclose(v, target, atol=1e-14)
        assert ghz.norm() == pytest.approx(1.0, abs=1e-13)
        assert ghz.fidelity(target) == pytest.approx(1.0, abs=1e-12)
    assert MPS.ghz_state(4).max_bond_dimension == 2

    with pytest.raises(ValueError):
        MPS.product_state(["2"])
    with pytest.raises(ValueError):
        MPS.product_state([np.ones(3)])
    with pytest.raises(ValueError):
        MPS([])
    with pytest.raises(ValueError):
        MPS([np.ones((2, 2, 1))])  # wrong boundary bond


def test_mps_from_statevector_exact_and_truncated():
    rng = np.random.default_rng(10)
    n = 4
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    psi = psi / np.linalg.norm(psi)

    mps = MPS.from_statevector(psi, n)
    assert mps.n_qubits == n and mps.num_sites == n
    assert mps.bond_dimensions == [2, 4, 2]
    assert mps.max_bond_dimension == 4
    assert mps.num_parameters == 40
    assert mps.num_parameters_of() == 40
    assert mps.nbytes == sum(int(t.nbytes) for t in mps.tensors)
    np.testing.assert_allclose(mps.to_statevector(), psi, atol=1e-12)
    assert mps.norm_squared() == pytest.approx(1.0, abs=1e-12)
    assert mps.discarded_weight == 0.0 and mps.truncation_events == 0

    truncated = MPS.from_statevector(psi, n, max_bond=2, cutoff=1e-14)
    assert truncated.max_bond_dimension <= 2
    assert truncated.discarded_weight > 0.0
    assert truncated.truncation_events >= 1
    fid = truncated.fidelity(psi)
    assert 0.5 < fid < 1.0 - 1e-6

    product = MPS.from_statevector(
        np.kron([1, 0], [0, 1]).astype(np.complex128), 2, cutoff=1e-12
    )
    assert product.max_bond_dimension == 1
    np.testing.assert_allclose(product.to_density_matrix(), np.outer(np.kron([1, 0], [0, 1]), np.kron([1, 0], [0, 1])))

    with pytest.raises(ValueError):
        MPS.from_statevector(np.ones(5), 2)


def test_mps_from_statevector_fast_path_matches_svd_reference():
    def reference(psi, n, max_bond=None, cutoff=0.0, prune_tol=1e-12):
        T = vec_to_tensor(psi, n)
        tensors, discarded, events = [], 0.0, 0
        C = T.reshape((1,) + (2,) * n)
        rest = 1 << (n - 1)
        for k in range(n - 1):
            Dl = C.shape[0]
            U, S, Vh, dropped = svd_truncate(
                C.reshape(Dl * 2, rest),
                max_bond=max_bond,
                cutoff=cutoff,
                prune_tol=prune_tol,
            )
            Dr = U.shape[1]
            if dropped > TRUNCATION_WEIGHT_TOL:
                events += 1
                discarded += dropped
            tensors.append(U.reshape(Dl, 2, Dr))
            C = (S[:, None] * Vh).reshape((Dr,) + (2,) * (n - k - 1))
            rest >>= 1
        tensors.append(C.reshape(C.shape[0], 2, 1))
        return MPS(
            tensors,
            max_bond=max_bond,
            cutoff=cutoff,
            discarded_weight=discarded,
            truncation_events=events,
        )

    rng = np.random.default_rng(42)
    for n in (2, 3, 5, 6):
        psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
        psi = psi / np.linalg.norm(psi)
        for kwargs in (
            {},
            {"max_bond": 1},
            {"max_bond": 3},
            {"cutoff": 1e-10},
            {"max_bond": 2, "cutoff": 1e-6, "prune_tol": 0.0},
        ):
            fast = MPS.from_statevector(psi, n, **kwargs)
            ref = reference(psi, n, **kwargs)
            assert fast.bond_dimensions == ref.bond_dimensions
            assert fast.num_parameters == ref.num_parameters
            assert fast.discarded_weight == pytest.approx(ref.discarded_weight, abs=1e-13)
            assert fast.truncation_events == ref.truncation_events
            assert fast._lc_prefix == n - 1 and fast._rc_start == n
            np.testing.assert_allclose(
                fast.to_statevector(), ref.to_statevector(), atol=1e-11
            )
            assert all(t.dtype == np.complex128 for t in fast.tensors)

    one = MPS.from_statevector([1 / np.sqrt(2), 1j / np.sqrt(2)], 1)
    np.testing.assert_allclose(one.to_statevector(), [1 / np.sqrt(2), 1j / np.sqrt(2)])
    assert MPS.from_statevector(np.ones(4) / 2.0).n_qubits == 2
    with pytest.raises(ValueError):
        MPS.from_statevector(np.array([]))
    with pytest.raises(ValueError):
        MPS.from_statevector(np.ones(5))


def test_mps_gates_circuit_and_manual_matches_superfermion():
    n = 4
    circuit = _ladder4()
    exact = _sf_vec(circuit)

    evolved = MPS.zero_state(n)
    returned = evolved.apply_circuit(circuit)
    assert returned is evolved
    np.testing.assert_allclose(evolved.to_statevector(), exact, atol=1e-10)
    assert evolved.fidelity(exact) == pytest.approx(1.0, abs=1e-10)
    np.testing.assert_allclose(evolved.probabilities(), np.abs(exact) ** 2, atol=1e-12)

    mps = MPS.zero_state(2)
    mps.apply_one_site_gate(pauli_matrix(1), 1)  # X on qubit 1
    np.testing.assert_allclose(
        mps.to_statevector(), [0, 0, 1, 0], atol=1e-14
    )

    # raw little-endian gate matrix agrees with apply_circuit
    U = sf.Circuit(2).cx(0, 1).to_unitary()
    H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
    a = MPS.zero_state(2).apply_circuit(sf.Circuit(2).h(0).cx(0, 1))
    b = MPS.zero_state(2)
    b.apply_one_site_gate(H, 0)
    b.apply_gate(U, (0, 1))
    np.testing.assert_allclose(a.to_statevector(), b.to_statevector(), atol=1e-12)

    # truncation during circuit evolution is recorded
    ghz4 = sf.Circuit(4).h(0)
    for q in range(1, 4):
        ghz4.cx(0, q)
    low = MPS.zero_state(4).apply_circuit(ghz4, max_bond=1)
    assert low.max_bond_dimension <= 1
    assert low.discarded_weight > 0.0
    assert 0.0 < low.norm_squared() <= 1.0 + 1e-10


def test_mps_expectation_probabilities_sampling_and_copy():
    n = 4
    circuit = _ladder4()
    exact_result = sf.run(circuit, shots=20, method="statevector")
    exact = np.asarray(exact_result.statevector, dtype=np.complex128).reshape(-1)
    mps = MPS.zero_state(n).apply_circuit(circuit)

    for obs in ("ZIII", "IIZI", {"ZZII": 0.7, "IXIY": -0.4, "ZZZZ": 0.3},
                [("ZIII", 0.5), ("XXII", -0.25)]):
        expected = complex(exact_result.expectation(obs))
        assert complex(mps.expectation(obs)) == pytest.approx(expected, abs=1e-9)

    data = mps.sample(shots=500, seed=123)
    assert sum(data.values()) == 500
    assert data == mps.sample(shots=500, seed=123)
    assert set(data).issubset({format(i, "04b") for i in range(16)})
    for key in data:
        assert data[key] >= 0
    assert mps.sample(shots=0, seed=123) == {}

    # vectorized sampler matches exact measurement probabilities
    n_shots = 8192
    many = mps.sample(shots=n_shots, seed=7)
    assert sum(many.values()) == n_shots
    empirical = np.zeros(16)
    for key, count in many.items():
        empirical[int(key, 2)] = count / n_shots
    tv = 0.5 * np.sum(np.abs(empirical - mps.probabilities()))
    assert tv < 0.06

    clone = mps.copy()
    clone.apply_one_site_gate(pauli_matrix(1), 0)
    assert np.max(np.abs(clone.to_statevector() - mps.to_statevector())) > 0.1
    np.testing.assert_allclose(mps.to_statevector(), exact, atol=1e-10)


def test_mps_canonicalization_entanglement_overlap_and_density():
    circuit = sf.Circuit(3).h(0).cx(0, 1).ry(0.4, 2)
    vec = _sf_vec(circuit)
    mps = MPS.zero_state(3).apply_circuit(circuit)

    canonical = mps.copy().canonicalize(center=0)
    np.testing.assert_allclose(canonical.to_statevector(), vec, atol=1e-11)
    envs = canonical.right_environments()
    assert len(envs) >= 1

    sv = canonical.schmidt_values(1)
    assert np.sum(sv**2) == pytest.approx(1.0, abs=1e-10)
    np.testing.assert_allclose(sv[:2], [1 / np.sqrt(2), 1 / np.sqrt(2)], atol=1e-10)
    assert canonical.entanglement_entropy(1) == pytest.approx(np.log(2.0), abs=1e-10)

    bell = MPS.zero_state(2).apply_circuit(sf.Circuit(2).h(0).cx(0, 1))
    reference = np.array([1, 0, 0, 1], dtype=np.complex128) / np.sqrt(2)
    assert bell.overlap(bell) == pytest.approx(1.0, abs=1e-12)
    assert bell.fidelity(reference) == pytest.approx(1.0, abs=1e-12)
    assert bell.fidelity(MPS.zero_state(2)) == pytest.approx(0.5, abs=1e-12)
    rho = bell.to_density_matrix()
    np.testing.assert_allclose(rho, np.outer(reference, reference.conj()), atol=1e-12)
    assert np.trace(rho) == pytest.approx(1.0, abs=1e-12)

    low = bell.copy().compress(max_bond=1)
    assert low.max_bond_dimension <= 1
    assert low.discarded_weight >= 0.0
    assert 0.0 < low.norm_squared() <= 1.0 + 1e-12


def test_mpo_constructors_and_dense_roundtrip():
    identity = MPO.identity(3)
    np.testing.assert_allclose(identity.to_dense_matrix(), np.eye(8), atol=1e-14)
    assert identity.n_qubits == 3
    assert identity.trace() == pytest.approx(8.0, abs=1e-12)

    X = pauli_matrix(1)
    Z = pauli_matrix(3)
    H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
    product = MPO.product_operators([X, Z, H])
    dense = product.to_dense_matrix()
    np.testing.assert_allclose(dense, np.kron(np.kron(H, Z), X), atol=1e-13)
    assert product.trace() == pytest.approx(
        np.trace(np.kron(np.kron(H, Z), X)), abs=1e-12
    )

    rng = np.random.default_rng(11)
    n = 3
    mat = rng.normal(size=(2**n, 2**n)) + 1j * rng.normal(size=(2**n, 2**n))
    mat = mat / np.linalg.norm(mat)
    mpo = MPO.from_dense_matrix(mat, n)
    assert mpo.n_qubits == n
    assert mpo.num_parameters == sum(int(t.size) for t in mpo.tensors)
    assert mpo.nbytes == sum(int(t.nbytes) for t in mpo.tensors)
    np.testing.assert_allclose(mpo.to_dense_matrix(), mat, atol=1e-10)
    assert mpo.num_parameters_of() == mpo.num_parameters

    ell = 3
    V = np.zeros((4, ell), dtype=np.complex128)
    V[:, 0] = [0.5, 0.5, 0.5, 0.5]
    V[:, 1] = [0.5, -0.5, 0.5, -0.5]
    V[:, 2] = [0.5, 0.5, -0.5, -0.5]
    rho = V @ V.conj().T
    mpo_rho = MPO.from_density_matrix(rho, 2)
    np.testing.assert_allclose(mpo_rho.to_dense_matrix(), rho, atol=1e-10)

    truncated = MPO.from_dense_matrix(mat, n, max_bond=2)
    assert truncated.max_bond_dimension <= 2
    assert truncated.discarded_weight >= 0.0
    assert not np.allclose(truncated.to_dense_matrix(), mat, atol=1e-3)

    with pytest.raises(ValueError):
        MPO.from_dense_matrix(np.ones((3, 3)), 2)


def test_mpo_pauli_apply_algebra_and_expectation():
    n = 4
    circuit = _bell4()
    exact_result = sf.run(circuit, shots=10, method="statevector")
    exact = np.asarray(exact_result.statevector, dtype=np.complex128).reshape(-1)
    mps = MPS.zero_state(n).apply_circuit(circuit)

    obs = {"ZIII": 0.8, "IZII": -0.3, "ZZZZ": 0.5, "XXXX": 0.2}
    mpo = MPO.from_pauli_terms(obs, n)
    dense = mpo.to_dense_matrix()
    assert dense.shape == (16, 16)
    # Hermitian observable
    np.testing.assert_allclose(dense.conj().T, dense, atol=1e-12)
    # MPO applied to MPS equals dense operator applied to vector
    applied = mpo.apply(mps)
    np.testing.assert_allclose(applied.to_statevector(), dense @ exact, atol=1e-9)
    assert complex(mpo.expectation(mps)) == pytest.approx(
        np.vdot(exact, dense @ exact), abs=1e-9
    )
    assert complex(mps.expectation_mpo(mpo)) == pytest.approx(
        np.vdot(exact, dense @ exact), abs=1e-9
    )
    assert complex(exact_result.expectation(obs)) == pytest.approx(
        np.vdot(exact, dense @ exact), abs=1e-9
    )

    zz = MPO.from_pauli_terms("ZZZZ", n)
    assert complex(zz.expectation(mps)) == pytest.approx(1.0, abs=1e-9)

    id_mpo = MPO.identity(n)
    assert complex(id_mpo.expectation(mps)) == pytest.approx(1.0, abs=1e-9)

    rng = np.random.default_rng(12)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    B = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    A /= np.linalg.norm(A)
    B /= np.linalg.norm(B)
    mpo_a = MPO.from_dense_matrix(A, 2)
    mpo_b = MPO.from_dense_matrix(B, 2)
    np.testing.assert_allclose(mpo_a.add(mpo_b).to_dense_matrix(), A + B, atol=1e-10)
    np.testing.assert_allclose(mpo_a.scale(2.5 - 0.5j).to_dense_matrix(), (2.5 - 0.5j) * A, atol=1e-10)
    np.testing.assert_allclose(mpo_a.multiply(mpo_b).to_dense_matrix(), A @ B, atol=1e-9)
    assert complex(mpo_a.trace()) == pytest.approx(np.trace(A), abs=1e-10)

    copy_a = mpo_a.copy()
    np.testing.assert_allclose(copy_a.to_dense_matrix(), A, atol=1e-12)
    assert copy_a is not mpo_a

    comp = mpo_a.compress(max_bond=2)
    assert comp.max_bond_dimension <= 2
    assert np.linalg.norm(comp.to_dense_matrix() - A) < np.linalg.norm(A)


def test_mps_lazy_routing_gauge_and_pruned_decomposition():
    # long-range gates route lazily and exactly without a bond cap
    c = sf.Circuit(5)
    c.h(0)
    c.ry(0.4, 1)
    c.cx(0, 4)
    c.rz(0.21, 2)
    c.cx(1, 3)
    c.cx(4, 0)
    c.ry(-0.3, 3)
    exact = _sf_vec(c)
    mps = MPS.zero_state(5)
    assert mps.apply_circuit(c) is mps
    np.testing.assert_allclose(mps.to_statevector(), exact, atol=1e-9)
    assert mps.discarded_weight == 0.0
    assert mps.fidelity(exact) == pytest.approx(1.0, abs=1e-9)

    # direct non-adjacent apply_gate routes and restores wire order
    H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
    U = sf.Circuit(2).cx(0, 1).to_unitary()
    ref = _sf_vec(sf.Circuit(3).h(0).cx(0, 2))
    direct = MPS.zero_state(3)
    direct.apply_one_site_gate(H, 0)
    direct.apply_gate(U, [0, 2])
    np.testing.assert_allclose(direct.to_statevector(), ref, atol=1e-10)
    assert direct.discarded_weight == 0.0

    # capped long-range GHZ still truncates and records discarded weight
    ghz = sf.Circuit(6)
    ghz.h(0)
    for q in range(1, 6):
        ghz.cx(0, q)
    exact_ghz = _sf_vec(ghz)
    low = MPS.zero_state(6).apply_circuit(ghz, max_bond=1)
    assert low.max_bond_dimension <= 1
    assert low.discarded_weight > 0.0
    assert 0.0 < low.norm_squared() <= 1.0 + 1e-10
    assert 0.0 < low.fidelity(exact_ghz) < 1.0 - 1e-6

    # canonicalisation path (cutoff > 0) preserves exact state
    c4 = _ladder4()
    exact4 = _sf_vec(c4)
    gauge = MPS.zero_state(4).apply_circuit(c4, max_bond=4, cutoff=1e-14)
    np.testing.assert_allclose(gauge.to_statevector(), exact4, atol=1e-9)
    assert gauge.discarded_weight == pytest.approx(0.0, abs=1e-10)
    assert gauge.max_bond_dimension <= 4

    # default decomposition prunes numerical-zero slots -> minimal ranks;
    # explicit prune_tol=0 preserves the historical raw cap-sized slots
    psi = _sf_vec(_ladder4())
    compact = MPS.from_statevector(psi, 4)
    assert compact.bond_dimensions == [2, 2, 2]
    assert compact.num_parameters == 24
    assert compact.discarded_weight == 0.0
    assert compact.truncation_events == 0  # zero-weight pruning is not truncation
    assert compact.fidelity(psi) == pytest.approx(1.0, abs=1e-10)
    raw = MPS.from_statevector(psi, 4, prune_tol=0.0)
    assert raw.bond_dimensions == [2, 4, 2]
    assert raw.num_parameters == 40
    assert raw.discarded_weight == 0.0 and raw.truncation_events == 0


def test_mpo_pauli_ttsvd_minimal_bonds_and_two_sweep_compress():
    n = 4
    terms = {}
    for i in range(n - 1):
        for pauli in ("X", "Y", "Z"):
            label = ["I"] * n
            label[i] = pauli
            label[i + 1] = pauli
            terms["".join(label)] = 0.25

    mpo = MPO.from_pauli_terms(terms, n)
    assert mpo.bond_dimensions == [4, 5, 4]
    assert mpo.max_bond_dimension == 5
    assert mpo.num_parameters == 192
    dense = mpo.to_dense_matrix()
    parsed = parse_observable(terms, n)
    expected = np.zeros((16, 16), dtype=np.complex128)
    for col in range(16):
        basis_vec = np.zeros(16, dtype=np.complex128)
        basis_vec[col] = 1.0
        expected[:, col] = apply_observable_dense(basis_vec, parsed, n)
    np.testing.assert_allclose(dense, expected, atol=1e-12)
    np.testing.assert_allclose(dense.conj().T, dense, atol=1e-12)

    # duplicate Pauli terms are merged before TT-SVD
    dup = MPO.from_pauli_terms([("XZZI", 1.0), ("XZZI", 2.0)], 4)
    single = MPO.from_pauli_terms({"XZZI": 3.0}, 4)
    assert dup.bond_dimensions == [1, 1, 1]
    assert dup.num_parameters == 16
    np.testing.assert_allclose(
        dup.to_dense_matrix(), single.to_dense_matrix(), atol=1e-12
    )

    # zero observable -> bond-1 zero MPO; n=1 local sum works
    zero = MPO.from_pauli_terms({"III": 0.0}, 3)
    assert zero.bond_dimensions == [1, 1]
    assert zero.num_parameters == 12
    np.testing.assert_allclose(
        zero.to_dense_matrix(), np.zeros((8, 8)), atol=1e-14
    )
    local = MPO.from_pauli_terms({"Z": 2.0, "X": 3.0}, 1)
    np.testing.assert_allclose(
        local.to_dense_matrix(),
        2.0 * pauli_matrix("Z") + 3.0 * pauli_matrix("X"),
        atol=1e-12,
    )

    # optional truncation kwargs
    truncated = MPO.from_pauli_terms(terms, n, max_bond=2)
    assert truncated.bond_dimensions == [2, 2, 2]
    assert truncated.discarded_weight > 0.0
    assert truncated.truncation_events >= 1
    assert not np.allclose(truncated.to_dense_matrix(), dense, atol=1e-3)

    # two-sweep compression: exact no-op on minimal MPO, truncates under cap
    copy = mpo.copy()
    returned = copy.compress()
    assert returned is copy
    assert copy.bond_dimensions == [4, 5, 4]
    assert copy.num_parameters == 192
    assert copy.discarded_weight == 0.0
    assert copy.truncation_events == 0
    np.testing.assert_allclose(copy.to_dense_matrix(), dense, atol=1e-12)
    compressed = mpo.copy().compress(max_bond=2)
    assert compressed.max_bond_dimension <= 2
    assert compressed.discarded_weight > 0.0
    assert compressed.truncation_events >= 1
    assert np.linalg.norm(compressed.to_dense_matrix()) < np.linalg.norm(dense)

    # minimal linear-size bonds continue at larger n
    n8 = 8
    terms8 = {}
    for i in range(n8 - 1):
        for pauli in ("X", "Y", "Z"):
            label = ["I"] * n8
            label[i] = pauli
            label[i + 1] = pauli
            terms8["".join(label)] = 0.25
    mpo8 = MPO.from_pauli_terms(terms8, n8)
    assert mpo8.bond_dimensions == [4, 5, 5, 5, 5, 5, 4]
    assert mpo8.max_bond_dimension == 5
    assert mpo8.num_parameters == 592


def _heisenberg_terms(n, coupling=0.25):
    terms = {}
    for i in range(n - 1):
        for pauli in ("X", "Y", "Z"):
            label = ["I"] * n
            label[i] = pauli
            label[i + 1] = pauli
            terms["".join(label)] = coupling
    return terms


@pytest.mark.parametrize("n", [2, 3, 4, 8])
def test_mpo_heisenberg_specialized_builder(n):
    generic = MPO.from_pauli_terms(_heisenberg_terms(n), n)
    spec = MPO.heisenberg(n)
    assert spec.bond_dimensions == generic.bond_dimensions
    assert spec.num_parameters == generic.num_parameters
    assert spec.max_bond_dimension == {2: 3, 3: 4}.get(n, 5)
    assert all(t.dtype == np.float64 for t in spec.tensors)
    assert spec.nbytes == 8 * spec.num_parameters
    np.testing.assert_allclose(
        spec.to_dense_matrix(), generic.to_dense_matrix(), atol=1e-12
    )
    assert complex(spec.expectation(MPS.zero_state(n))) == pytest.approx(
        0.25 * (n - 1), abs=1e-12
    )

    # compression is an exact no-op that preserves real float64 storage
    comp = spec.copy().compress()
    assert comp.bond_dimensions == spec.bond_dimensions
    assert all(t.dtype == np.float64 for t in comp.tensors)
    assert comp.discarded_weight == 0.0
    np.testing.assert_allclose(
        comp.to_dense_matrix(), spec.to_dense_matrix(), atol=1e-12
    )


def test_mpo_heisenberg_coupling_and_validation():
    for coupling in (-0.5, 1.25):
        for n in (2, 3, 4):
            spec = MPO.heisenberg(n, coupling=coupling)
            generic = MPO.from_pauli_terms(
                _heisenberg_terms(n, coupling), n
            )
            np.testing.assert_allclose(
                spec.to_dense_matrix(), generic.to_dense_matrix(), atol=1e-12
            )
    with pytest.raises(ValueError):
        MPO.heisenberg(1)
    with pytest.raises(ValueError):
        MPO.heisenberg(0)
    with pytest.raises(ValueError):
        MPO.heisenberg(4, coupling=float("nan"))
    with pytest.raises(ValueError):
        MPO.heisenberg(4, coupling=1j)
