"""Tests for tensor-network conventions, helpers and the generic TensorNetwork."""

from __future__ import annotations

import numpy as np
import pytest

import superfermion as sf
from superfermion.tensor_networks import (
    PAULI_CODES,
    PAULI_LETTERS,
    TensorNetwork,
    apply_observable_dense,
    apply_pauli_term_dense,
    apply_two_qubit_axes,
    bits_from_counts_key,
    counts_key_from_bits,
    expectation_dense_terms,
    is_unitary,
    isometry_residual,
    iter_circuit_gates,
    pauli_matrix,
    parse_observable,
    real_if_close,
    sample_counts_from_probabilities,
    svd_truncate,
    tensor_to_vec,
    terms_to_labels,
    vec_to_tensor,
)


def _dense_pauli(codes, n):
    op = np.array([[1.0 + 0.0j]])
    for c in reversed(codes):
        op = np.kron(op, pauli_matrix(int(c)))
    return op


def test_vec_tensor_roundtrip_and_axis_q_is_qubit_q():
    rng = np.random.default_rng(1)
    n = 4
    vec = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    vec = vec / np.linalg.norm(vec)
    tensor = vec_to_tensor(vec, n)
    assert tensor.shape == (2,) * n
    for q in range(n):
        basis = np.zeros(2**n, dtype=np.complex128)
        basis[1 << q] = 1.0
        t = vec_to_tensor(basis, n)
        idx = [0] * n
        idx[q] = 1
        assert t[tuple(idx)] == pytest.approx(1.0)
        assert int(np.sum(np.abs(t) ** 2)) == 1
    np.testing.assert_allclose(tensor_to_vec(tensor), vec, atol=1e-14)
    with pytest.raises(ValueError):
        vec_to_tensor(np.zeros(3), 2)
    with pytest.raises(ValueError):
        tensor_to_vec(np.zeros((2, 2, 1)), 3)


def test_counts_keys_match_superfermion_convention():
    assert counts_key_from_bits([1, 0, 0]) == "001"
    assert counts_key_from_bits([0, 1, 0]) == "010"
    assert counts_key_from_bits([0, 1, 1]) == "110"
    for bits in ([1, 0, 0], [0, 1, 0], [1, 1, 0, 1]):
        assert bits_from_counts_key(counts_key_from_bits(bits)) == tuple(bits)
    # compare with an X(0) circuit result: key '01' means q0=1, q1=0
    result = sf.run(sf.Circuit(2).x(0), shots=4, method="statevector")
    assert result.counts == {"01": 4}


def test_pauli_matrices_and_observable_parsing():
    assert tuple(PAULI_LETTERS) == ("I", "X", "Y", "Z")
    assert PAULI_CODES["I"] == 0 and PAULI_CODES["Z"] == 3
    for letter, code in PAULI_CODES.items():
        assert pauli_matrix(letter).shape == (2, 2)
        assert np.allclose(pauli_matrix(code), pauli_matrix(letter))

    terms = parse_observable("XZI", 3)
    assert len(terms) == 1
    codes, coeff = terms[0]
    assert tuple(codes) == (1, 3, 0)
    assert complex(coeff) == pytest.approx(1.0)

    terms = parse_observable({"ZZ": 0.5, "XI": -1j}, 2)
    parsed = {tuple(codes): complex(coeff) for codes, coeff in terms}
    assert parsed[(3, 3)] == pytest.approx(0.5)
    assert parsed[(1, 0)] == pytest.approx(-1j)

    terms = parse_observable([("ZZ", 2.0), ("XI", 0.5)], 2)
    parsed = {tuple(codes): complex(coeff) for codes, coeff in terms}
    assert parsed[(3, 3)] == pytest.approx(2.0)
    assert parsed[(1, 0)] == pytest.approx(0.5)

    labels = terms_to_labels(parse_observable("XZI", 3))
    assert labels[0][0] == "XZI"
    assert complex(labels[0][1]) == pytest.approx(1.0)


def test_dense_pauli_apply_and_expectation_agree_with_matrices():
    rng = np.random.default_rng(2)
    n = 3
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    psi = psi / np.linalg.norm(psi)

    for spelling in ("XZI", "YYY", "III"):
        terms = parse_observable(spelling, n)
        codes = terms[0][0]
        got = apply_pauli_term_dense(psi, codes, n)
        expected = _dense_pauli(codes, n) @ psi
        np.testing.assert_allclose(got, expected, atol=1e-13)
        exp = expectation_dense_terms(psi, terms, n)
        assert exp == pytest.approx(np.vdot(psi, expected))

    obs = {"XZI": 0.7, "IYZ": -0.4, "ZZZ": 0.25}
    terms = parse_observable(obs, n)
    applied = apply_observable_dense(psi, terms, n)
    manual = np.zeros_like(psi)
    for codes, coeff in terms:
        manual += coeff * apply_pauli_term_dense(psi, codes, n)
    np.testing.assert_allclose(applied, manual, atol=1e-13)

    # GHZ correlators: odd-n <ZZZ> = 0, <XXX> = 1
    ghz = np.zeros(8, dtype=np.complex128)
    ghz[0] = ghz[7] = 1.0 / np.sqrt(2.0)
    assert expectation_dense_terms(ghz, parse_observable("ZZZ", 3), 3) == pytest.approx(0.0)
    assert expectation_dense_terms(ghz, parse_observable("XXX", 3), 3) == pytest.approx(1.0)
    assert real_if_close(1.0 + 1e-14j) == pytest.approx(1.0)


def test_apply_two_qubit_axes_matches_little_endian_matrix_convention():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    U, _ = np.linalg.qr(A)

    tensor = rng.normal(size=(2, 2, 2)) + 1j * rng.normal(size=(2, 2, 2))
    out = apply_two_qubit_axes(tensor, U, 0, 2)
    assert out.shape == tensor.shape
    # Basis check: U[row=out_a + 2*out_b, col=in_a + 2*in_b]
    for in_a in (0, 1):
        for in_b in (0, 1):
            basis = np.zeros((2, 2, 2), dtype=np.complex128)
            basis[in_a, 1, in_b] = 1.0
            got = apply_two_qubit_axes(basis, U, 0, 2)
            for out_a in (0, 1):
                for out_b in (0, 1):
                    expected = U[out_a + 2 * out_b, in_a + 2 * in_b]
                    assert got[out_a, 1, out_b] == pytest.approx(expected, abs=1e-13)

    swap = np.array(
        [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
        dtype=np.complex128,
    )
    swapped = apply_two_qubit_axes(tensor, swap, 0, 2)
    np.testing.assert_allclose(swapped, np.transpose(tensor, (2, 1, 0)), atol=1e-14)


def test_svd_truncation_and_gate_properties():
    rng = np.random.default_rng(4)
    U, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    Vh, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    s = np.array([3.0, 2.0, 1.0, 0.5])
    matrix = (U * s) @ Vh
    u, sv, vh, dropped = svd_truncate(matrix, max_bond=2)
    assert u.shape == (4, 2) and sv.shape == (2,) and vh.shape == (2, 4)
    np.testing.assert_allclose(sv, [3.0, 2.0], atol=1e-12)
    assert dropped == pytest.approx(1.0**2 + 0.5**2, abs=1e-12)
    np.testing.assert_allclose((u * sv) @ vh, (U[:, :2] * s[:2]) @ Vh[:2, :], atol=1e-12)
    residual = matrix - (u * sv) @ vh
    assert np.linalg.norm(residual) ** 2 == pytest.approx(dropped, abs=1e-10)

    u_cut, sv_cut, vh_cut, dropped_cut = svd_truncate(matrix, cutoff=0.05)
    assert dropped_cut >= 0.0 and u_cut.shape[0] == 4
    assert u_cut.shape[1] == sv_cut.shape[0] == vh_cut.shape[0]

    assert is_unitary(pauli_matrix("X"))
    assert not is_unitary(np.array([[1.0, 1.0], [0.0, 1.0]]))
    isometry = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    isometry = np.linalg.qr(isometry)[0][:, :2]
    # columns of isometry (4 x 2) are orthonormal: summing over the two fine
    # axes leaves the identity on the coarse axis
    t = isometry.reshape(2, 2, 2)
    assert isometry_residual(t, (0, 1), (2,)) == pytest.approx(0.0, abs=1e-12)
    assert isometry_residual(t, (2, 0), (1,)) > 0.1  # wrong split must fail
    assert isometry_residual(pauli_matrix("X"), (0,), (1,)) == pytest.approx(0.0, abs=1e-12)
    assert isometry_residual(np.array([[1.0, 1.0], [0.0, 0.0]]), (0,), (1,)) > 0.1


def test_probability_sampling_and_circuit_gate_iteration():
    probs = np.array([0.25, 0.25, 0.25, 0.25])
    counts = sample_counts_from_probabilities(probs, 200, 2, seed=7)
    assert sum(counts.values()) == 200
    assert set(counts).issubset({"00", "01", "10", "11"})
    assert counts == sample_counts_from_probabilities(probs, 200, 2, seed=7)
    zero_probs = np.array([0.0, 1.0, 0.0, 0.0])
    assert sample_counts_from_probabilities(zero_probs, 50, 2, seed=1) == {"01": 50}

    circuit = sf.Circuit(2).h(0).cx(0, 1)
    gates = list(iter_circuit_gates(circuit))
    assert len(gates) == 2
    for gate in gates:
        assert len(gate) == 3
        name, qubits, unitary = gate
        assert isinstance(name, str)
        assert unitary.shape == (2 ** len(qubits), 2 ** len(qubits))


def test_generic_tensor_network_contraction_and_bookkeeping():
    rng = np.random.default_rng(5)
    psi = rng.normal(size=4) + 1j * rng.normal(size=4)
    psi = psi / np.linalg.norm(psi)
    phi = rng.normal(size=4) + 1j * rng.normal(size=4)
    phi = phi / np.linalg.norm(phi)

    net = TensorNetwork()
    a = net.add_tensor("bra", psi.conj().reshape(2, 2), ("s0", "s1"))
    b = net.add_tensor("ket", phi.reshape(2, 2), ("s0", "s1"))
    assert a != b
    assert net.num_tensors == 2
    assert net.open_indices == []
    assert set(net.bond_indices) == {"s0", "s1"}
    assert net.index_dim("s0") == 2
    net.check_dimensions()
    assert net.contract() == pytest.approx(np.vdot(psi, phi))
    assert net.to_dense() == pytest.approx(np.vdot(psi, phi))
    assert net.contraction_info()[0] >= 0.0
    assert net.num_parameters == psi.size + phi.size
    assert net.num_parameters_of() == net.num_parameters
    assert net.nbytes == 2 * psi.size * 16

    # matrix-vector contraction, output ordering
    mat = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))
    vec = rng.normal(size=4) + 1j * rng.normal(size=4)
    net2 = TensorNetwork()
    net2.add_tensor("M", mat, ("out", "in"))
    net2.add_tensor("v", vec, ("in",))
    assert net2.open_indices == ["out"]
    np.testing.assert_allclose(net2.contract(), mat @ vec, atol=1e-13)
    assert net2.contract(output_inds=["out"]).shape == (3,)
    with pytest.raises(KeyError):
        net2.contract(output_inds=["missing"])
    with pytest.raises(ValueError):
        net2.contract(output_inds=[])

    net3 = net.copy()
    net3.remove_tensor("bra")
    assert net3.num_tensors == 1 and net.num_tensors == 2
    assert net3.open_indices == ["s0", "s1"]

    auto = TensorNetwork()
    name = auto.add_tensor_auto(np.eye(2), ("x", "y"))
    assert name in auto.tensors
    with pytest.raises(ValueError):
        auto.add_tensor("bad", np.ones((2, 2)), ("x",))
    auto.add_tensor("bad2", np.ones((3, 3)), ("x", "y"))
    with pytest.raises(ValueError):
        auto.check_dimensions()
    empty = TensorNetwork()
    assert float(np.real(empty.contract())) == pytest.approx(1.0)


def test_tensor_network_docstring_example_runs():
    import doctest
    import inspect

    parser = doctest.DocTestParser()
    doc = inspect.getdoc(TensorNetwork) or ""
    test = parser.get_doctest(
        doc, {"np": np, "TensorNetwork": TensorNetwork}, "TensorNetwork", None, 0
    )
    runner = doctest.DocTestRunner(verbose=False)
    result = runner.run(test)
    assert result.attempted >= 4, "TensorNetwork docstring should keep a runnable example"
    assert result.failed == 0


def test_tensor_network_numpy_fallback_without_opt_einsum(monkeypatch):
    import superfermion.tensor_networks.core as core_mod

    monkeypatch.setattr(core_mod, "_opt_einsum_mod", None)
    rng = np.random.default_rng(11)
    a = rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3))
    b = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))
    c = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    net = core_mod.TensorNetwork()
    net.add_tensor("a", a, ("i", "j"))
    net.add_tensor("b", b, ("j", "k"))
    net.add_tensor("c", c, ("k", "l"))
    # Default optimize="auto" is opt_einsum-only; the numpy fallback must map it.
    np.testing.assert_allclose(
        net.contract(output_inds=["i", "l"]), a @ b @ c, atol=1e-12
    )
    net2 = core_mod.TensorNetwork()
    net2.add_tensor("a", a, ("i", "j"))
    net2.add_tensor("b", b, ("j", "k"))
    np.testing.assert_allclose(
        net2.contract(output_inds=["i", "k"]), a @ b, atol=1e-12
    )
