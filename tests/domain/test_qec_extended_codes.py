"""Extended QEC codes: [[4,2,2]], [[5,1,3]] and bivariate bicycle qLDPC."""

import hashlib

import numpy as np
import pytest

pytestmark = pytest.mark.domain

qec = pytest.importorskip("superfermion.qec", reason="qec module unavailable")

FourQubitCode = qec.FourQubitCode
FiveQubitCode = qec.FiveQubitCode
BivariateBicycleCode = qec.BivariateBicycleCode
QECManager = qec.QECManager


# ── GF(2) / Pauli helpers ────────────────────────────────────────────────────

def _mask(support):
    out = 0
    for q in support:
        out ^= 1 << int(q)
    return out


def _rank(masks):
    basis = {}
    for mask in masks:
        x = int(mask)
        while x:
            pivot = x.bit_length() - 1
            if pivot in basis:
                x ^= basis[pivot]
            else:
                basis[pivot] = x
                break
    return len(basis)


def _commutes(mask_a, mask_b):
    return ((int(mask_a) & int(mask_b)).bit_count() & 1) == 0


def _pauli_bits(label):
    x = 0
    z = 0
    for q, char in enumerate(label):
        if char in "XY":
            x |= 1 << q
        if char in "ZY":
            z |= 1 << q
    return x, z


def _pauli_commutes(a, b):
    ax, az = _pauli_bits(a)
    bx, bz = _pauli_bits(b)
    return (((ax & bz).bit_count() + (az & bx).bit_count()) & 1) == 0


def _pauli_vector(label):
    x, z = _pauli_bits(label)
    n = len(label)
    return x | (z << n)


# ── Four-qubit code ──────────────────────────────────────────────────────────

def test_four_qubit_code_structure_and_circuit():
    code = FourQubitCode()
    assert (code.n_data, code.k, code.distance) == (4, 2, 2)
    x_checks, z_checks = code.stabilizers()
    assert x_checks == [[0, 1, 2, 3]]
    assert z_checks == [[0, 1, 2, 3]]

    x_logicals, z_logicals = code.logical_operators()
    assert len(x_logicals) == len(z_logicals) == 2
    for support in x_logicals + z_logicals:
        assert support
        assert len(set(support)) == len(support)
        assert all(0 <= q < code.n_data for q in support)
        assert len(support) >= 2  # distance-2 code has no weight-1 logical
    assert min(len(s) for s in x_logicals + z_logicals) == 2

    hx = [_mask(r) for r in x_checks]
    hz = [_mask(r) for r in z_checks]
    xl = [_mask(r) for r in x_logicals]
    zl = [_mask(r) for r in z_logicals]
    assert all(_commutes(a, b) for a in hx for b in hz)
    assert all(_commutes(a, b) for a in zl for b in hx)
    assert all(_commutes(a, b) for a in xl for b in hz)
    for i in range(code.k):
        for j in range(code.k):
            expected = 1 if i == j else 0
            assert ((xl[i] & zl[j]).bit_count() & 1) == expected
    assert _rank(hx + xl) == _rank(hx) + code.k
    assert _rank(hz + zl) == _rank(hz) + code.k

    circuit = code.build()
    assert circuit.n_qubits == 6
    assert circuit.gate_count == 12

    import superfermion as sf

    result = sf.run(circuit, method="stabilizer", shots=8, seed=1)
    assert len(result.counts) >= 1
    assert sum(result.counts.values()) == 8


# ── Five-qubit perfect code ──────────────────────────────────────────────────

def test_five_qubit_code_pauli_algebra_and_circuit():
    code = FiveQubitCode()
    assert (code.n_data, code.k, code.distance) == (5, 1, 3)
    generators = code.pauli_stabilizers()
    assert generators == ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
    assert all(len(g) == 5 for g in generators)
    logical_x, logical_z = code.logical_operators()
    assert logical_x == ["XXXXX"] and logical_z == ["ZZZZZ"]

    for a in generators:
        for b in generators:
            assert _pauli_commutes(a, b)
        assert _pauli_commutes(a, logical_x[0])
        assert _pauli_commutes(a, logical_z[0])
    assert not _pauli_commutes(logical_x[0], logical_z[0])

    # Four independent generators, and the logicals are outside their span.
    stab_vectors = [_pauli_vector(g) for g in generators]
    assert _rank(stab_vectors) == 4
    assert _rank(stab_vectors + [_pauli_vector(logical_x[0])]) == 5
    assert _rank(stab_vectors + [_pauli_vector(logical_z[0])]) == 5

    circuit = code.build()
    assert circuit.n_qubits == 9
    assert circuit.gate_count == 28

    import superfermion as sf

    result = sf.run(circuit, method="stabilizer", shots=16, seed=2)
    assert len(result.counts) >= 1
    assert sum(result.counts.values()) == 16


# ── Bivariate bicycle codes ──────────────────────────────────────────────────

# Reference SHA-256 digests of the H_X / H_Z matrices produced by
# deltakit_explorer.codes.BivariateBicycleCode (deltakit 0.10.2) for the
# identical parameters and row/column ordering.
_DELTAKIT_MATRIX_SHA256 = {
    "[[72,12,6]]": (
        72,
        12,
        6,
        30,
        "7ab0973bfd02e399d69728d26e67dbfa0e95bbc6ad2c5cf8bf309d667244a5a8",
        "267f345c09710ec0cfad1e49e0786b2636ab052fbfb660e5a76ae9919ba22614",
    ),
    "[[90,8,10]]": (
        90,
        8,
        10,
        41,
        "ff57bf512c40823c6ae89aa0062f3e74ceb337eff24a66b9dd824ed304184b59",
        "72cbb4962f1444480e1b417356f7703ea6fd0e016e20b461f2a335476422d6e9",
    ),
    "[[108,8,10]]": (
        108,
        8,
        10,
        50,
        "6ed504c815418f90551f83ee7a5023b5aa61aaf710404afde4f35d9f1dd91d6a",
        "b3b366f06e93c6c39a9eecc01f98dba6b8bef6c19b108f228eb7b1395b8b3ea0",
    ),
    "[[144,12,12]]": (
        144,
        12,
        12,
        66,
        "195d5586a406f0194b89649b6a2499ec2b481edb81c91293daf1745d8b806641",
        "72dc3b9cefec7d45c99325c8f8d0787174e3cea207a41cd5b740a8b05f263918",
    ),
    "[[288,12,18]]": (
        288,
        12,
        18,
        138,
        "c06e721ec6ea114b60e0e6f7187324f6e150e229b8d008888e8a4cc3f4a324a2",
        "599e3888110b72dd10de5d22583c12fb3832de67b63052c378e0c828b5968d23",
    ),
}


def _sha256(matrix):
    return hashlib.sha256(
        np.ascontiguousarray(matrix, dtype=np.uint8).tobytes()
    ).hexdigest()


@pytest.mark.parametrize("name", list(_DELTAKIT_MATRIX_SHA256))
def test_bb_preset_matrices_match_deltakit_reference(name):
    expected_n, expected_k, expected_d, expected_rank, hx_sha, hz_sha = (
        _DELTAKIT_MATRIX_SHA256[name]
    )
    code = BivariateBicycleCode.from_preset(name)
    assert code.n == code.n_data == expected_n
    assert code.k == expected_k
    assert code.distance == expected_d
    assert code._rank_x == code._rank_z == expected_rank

    hx, hz = code.parity_check_matrices()
    blocks = code.l * code.m
    assert hx.shape == (blocks, expected_n)
    assert hz.shape == (blocks, expected_n)
    assert hx.dtype == np.uint8 and hz.dtype == np.uint8
    assert (hx.sum(axis=1) == 6).all()
    assert (hz.sum(axis=1) == 6).all()
    assert not ((hx.astype(np.int64) @ hz.T.astype(np.int64)) % 2).any()
    assert _sha256(hx) == hx_sha
    assert _sha256(hz) == hz_sha


@pytest.mark.parametrize("name", list(_DELTAKIT_MATRIX_SHA256))
def test_bb_logical_operators_form_symplectic_basis(name):
    code = BivariateBicycleCode.from_preset(name)
    x_checks, z_checks = code.stabilizers()
    x_logicals, z_logicals = code.logical_operators()
    assert len(x_logicals) == len(z_logicals) == code.k

    n = code.n_data
    hx = [_mask(r) for r in x_checks]
    hz = [_mask(r) for r in z_checks]
    xl = [_mask(r) for r in x_logicals]
    zl = [_mask(r) for r in z_logicals]

    for support in x_logicals + z_logicals:
        assert support
        assert len(set(support)) == len(support)
        assert all(0 <= q < n for q in support)
    assert all(_commutes(a, b) for a in hx for b in hz)
    assert all(_commutes(z, check) for z in zl for check in hx)
    assert all(_commutes(x, check) for x in xl for check in hz)

    for i in range(code.k):
        for j in range(code.k):
            expected = 1 if i == j else 0
            assert ((xl[i] & zl[j]).bit_count() & 1) == expected
    assert _rank(hx + xl) == _rank(hx) + code.k
    assert _rank(hz + zl) == _rank(hz) + code.k

    if code.distance is not None:
        weights = [len(v) for v in x_logicals + z_logicals]
        assert min(weights) >= code.distance


@pytest.mark.parametrize("name", list(_DELTAKIT_MATRIX_SHA256))
def test_bb_logical_weights_hit_distance_and_are_local_optima(name):
    code = BivariateBicycleCode.from_preset(name)
    x_checks, z_checks = code.stabilizers()
    x_logicals, z_logicals = code.logical_operators()
    weights = [len(v) for v in x_logicals + z_logicals]
    # No reduced logical ever drops below the literature distance label.
    assert min(weights) >= code.distance
    assert all(w >= code.distance for w in weights)

    hx = list(dict.fromkeys(_mask(r) for r in x_checks))
    hz = list(dict.fromkeys(_mask(r) for r in z_checks))
    # The reduction terminates at a single/pair stabilizer-move local optimum.
    for supports, rows in ((x_logicals, hx), (z_logicals, hz)):
        pairs = [
            rows[i] ^ rows[j]
            for i in range(len(rows))
            for j in range(i + 1, len(rows))
        ]
        for support in supports:
            mask = _mask(support)
            weight = mask.bit_count()
            assert all((mask ^ row).bit_count() >= weight for row in rows)
            assert all((mask ^ pair).bit_count() >= weight for pair in pairs)


def test_bb_aliases_presets_and_custom_parameters():
    assert BivariateBicycleCode.preset_names() == list(
        BivariateBicycleCode.PRESETS
    )
    ref = BivariateBicycleCode.from_preset("[[144,12,12]]")
    ref_hx, ref_hz = ref.parity_check_matrices()
    for alias in ("gross", "gross_code", "144", "GROSS"):
        code = BivariateBicycleCode.from_preset(alias)
        hx, hz = code.parity_check_matrices()
        assert np.array_equal(hx, ref_hx)
        assert np.array_equal(hz, ref_hz)
        assert code.distance == 12
    with pytest.raises(ValueError, match="Unknown bivariate bicycle preset"):
        BivariateBicycleCode.from_preset("not-a-code")

    # Custom valid parameters (smallest k > 0 found by enumeration).
    custom = BivariateBicycleCode(3, 5, (1, 1, 4), (0, 1, 2))
    assert custom.n == 30
    assert custom.k == 8
    assert custom.distance is None
    hx, hz = custom.parity_check_matrices()
    assert not ((hx.astype(np.int64) @ hz.T.astype(np.int64)) % 2).any()
    x_logicals, z_logicals = custom.logical_operators()
    assert len(x_logicals) == len(z_logicals) == custom.k
    xl = [_mask(r) for r in x_logicals]
    zl = [_mask(r) for r in z_logicals]
    for i in range(custom.k):
        for j in range(custom.k):
            expected = 1 if i == j else 0
            assert ((xl[i] & zl[j]).bit_count() & 1) == expected


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"l": 0}, "integer l >= 1"),
        ({"m": -2}, "integer m >= 1"),
        ({"l": True}, "integer l >= 1"),
        ({"m": 2.5}, "integer m >= 1"),
        ({"a_powers": (1, 2)}, "exactly 3"),
        ({"b_powers": (1, 2, 3, 4)}, "exactly 3"),
        ({"a_powers": (1.0, 1, 2)}, "must be integers"),
        ({"a_powers": (-1, 1, 2)}, "non-negative"),
        ({"a_powers": (6, 1, 2)}, "0 <= power < l=6"),
        ({"b_powers": (3, 1, 6)}, "0 <= power < l=6"),
        ({"b_powers": (6, 1, 2)}, "0 <= power < m=6"),
        ({"a_powers": (3, 6, 2)}, "0 <= power < m=6"),
        ({"a_powers": (3, 2, 2)}, "y powers in a_powers must be distinct"),
        ({"b_powers": (3, 2, 2)}, "x powers in b_powers must be distinct"),
        (
            {"a_powers": (0, 1, 2), "b_powers": (0, 1, 2)},
            "at most one",
        ),
    ],
)
def test_bb_validation_rejects_bad_parameters(kwargs, match):
    with pytest.raises(ValueError, match=match):
        BivariateBicycleCode(**kwargs)


def test_bb_parity_check_matrices_are_defensive_copies():
    code = BivariateBicycleCode.from_preset("72")
    hx, hz = code.parity_check_matrices()
    hx_before, hz_before = hx.copy(), hz.copy()
    hx[:] = 1
    hz[:] = 0
    hx2, hz2 = code.parity_check_matrices()
    assert np.array_equal(hx2, hx_before)
    assert np.array_equal(hz2, hz_before)


def test_manager_registry_includes_extended_codes():
    manager = QECManager()
    assert isinstance(manager.get_code("four_qubit"), FourQubitCode)
    assert isinstance(manager.get_code("five_qubit"), FiveQubitCode)
    custom = manager.get_code(
        "bivariate_bicycle",
        l=3,
        m=5,
        a_powers=(1, 1, 4),
        b_powers=(0, 1, 2),
    )
    assert isinstance(custom, BivariateBicycleCode)
    assert (custom.n_data, custom.k) == (30, 8)

    result = manager.run_logical_lifecycle(
        "four_qubit",
        error_type="X",
        error_qubit=0,
        decoder="mwpm",
        simulate=True,
    )
    assert result["success"] is True
    assert result["circuit_simulated"] is True
    assert result["syndrome_match"] is True
    assert result["n_data_qubits"] == 4

    result = manager.run_logical_lifecycle(
        "five_qubit", error_type="X", error_qubit=0, decoder="mwpm"
    )
    assert result["success"] is True
    assert result["code_type"] == "non-css"
    assert result["syndrome_x"] == [] and result["syndrome_z"] == []
    assert len(result["syndrome_pauli"]) == len(result["syndrome_detected"]) == 4
    assert result["correction_x"] == [[0, "X"]]
    assert result["correction_z"] == []
    assert result["residual_weight"] == 0


@pytest.mark.parametrize("error_type", ["X", "Y", "Z"])
def test_five_qubit_manager_lifecycle_corrects_every_single_qubit_pauli(
    error_type,
):
    manager = QECManager()
    seen = set()
    for q in range(5):
        result = manager.run_logical_lifecycle(
            "five_qubit", error_type=error_type, error_qubit=q, simulate=True
        )
        assert result["success"] is True
        assert result["error_corrected"] is True
        assert result["syndrome_cleared"] is True
        assert result["residual_weight"] == 0
        assert result["circuit_simulated"] is True
        assert result["syndrome_match"] is True
        assert result["measured_syndrome"] == result["syndrome_pauli"]
        assert len(result["measured_syndrome"]) == 4
        assert any(result["syndrome_pauli"])
        seen.add(tuple(result["syndrome_pauli"]))
    # Distinct qubits give distinct nonzero syndromes on the perfect code.
    assert len(seen) == 5


def test_five_qubit_prepare_logical_zero_and_lifecycle_validation():
    import superfermion as sf

    code = FiveQubitCode()
    prep = code.prepare_logical_zero()
    assert prep.n_qubits == 5
    assert prep.gate_count == 22
    n_data = code.n_data
    generators = code.pauli_stabilizers()
    circuit = sf.Circuit(n_data + len(generators), len(generators))
    for gate in prep.to_gate_list():
        name = gate["name"].upper()
        qubits = gate["qubits"]
        if name == "H":
            circuit.h(qubits[0])
        elif name == "SDG":
            circuit.sdg(qubits[0])
        elif name == "CNOT":
            circuit.cnot(qubits[0], qubits[1])
        else:  # pragma: no cover - guard against table edits
            raise AssertionError(name)
    for idx, generator in enumerate(generators):
        anc = n_data + idx
        circuit.h(anc)
        for q, pauli in enumerate(generator):
            if pauli == "X":
                circuit.cnot(anc, q)
            elif pauli == "Z":
                circuit.cz(anc, q)
            elif pauli == "Y":
                circuit.cy(anc, q)
        circuit.h(anc)
        circuit.measure(anc, idx)
    res = sf.run(circuit, method="stabilizer", shots=1, seed=0)
    key = next(iter(res.counts))
    measured = [
        int(key[circuit.n_qubits - 1 - (n_data + idx)])
        for idx in range(len(generators))
    ]
    # The clean logical |0_L> state is a +1 eigenstate of every generator.
    assert measured == [0, 0, 0, 0]

    manager = QECManager()
    with pytest.raises(ValueError, match="error_type must be"):
        manager.run_logical_lifecycle("five_qubit", error_type="W", error_qubit=0)
    with pytest.raises(ValueError, match="error_qubit"):
        manager.run_logical_lifecycle("five_qubit", error_type="X", error_qubit=5)
