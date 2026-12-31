"""Weighted matching extras: weighted Union-Find, batch metadata, DEM weights."""

import random

import numpy as np
import pytest

pytestmark = pytest.mark.domain

qec = pytest.importorskip("superfermion.qec", reason="qec module unavailable")

MWPMDecoder = qec.MWPMDecoder
UnionFindDecoder = qec.UnionFindDecoder
CSSDecoder = qec.CSSDecoder
ToricCode2D = qec.ToricCode2D
DetectorErrorModelDecoder = qec.DetectorErrorModelDecoder


def _check_matrix(checks, n_data):
    H = np.zeros((len(checks), n_data), dtype=np.uint8)
    for row_index, support in enumerate(checks):
        for q in support:
            H[row_index, int(q)] ^= 1
    return H


def _correction_mask(correction):
    mask = 0
    for q, _pauli in correction:
        mask ^= 1 << int(q)
    return mask


def _cost_of_mask(mask, weights):
    return float(
        sum(float(weights[q]) for q in range(len(weights)) if (mask >> q) & 1)
    )


def test_weighted_union_find_matches_bruteforce_all_repetition_syndromes():
    n = 6
    rng = np.random.default_rng(7)
    weights = rng.uniform(0.2, 1.8, size=n)
    syndrome_map = [[k, k + 1] for k in range(n - 1)]
    cols = [0] * n
    for check_index, row in enumerate(syndrome_map):
        for q in row:
            cols[q] ^= 1 << check_index

    best = {}
    for mask in range(1 << n):
        syn = 0
        cost = 0.0
        for q in range(n):
            if (mask >> q) & 1:
                syn ^= cols[q]
                cost += float(weights[q])
        if syn not in best or cost < best[syn] - 1e-12:
            best[syn] = cost

    for decoder_cls, expected_engine in (
        (UnionFindDecoder, "native-graph-uf"),
        (MWPMDecoder, "native-graph-mwpm"),
    ):
        decoder = decoder_cls(n, syndrome_map, weights=weights)
        for syn_mask, optimal_cost in best.items():
            syndrome = [(syn_mask >> a) & 1 for a in range(n - 1)]
            correction, info = decoder.decode_with_info(syndrome)
            corr_mask = _correction_mask(correction)
            out_syn = 0
            for q in range(n):
                if (corr_mask >> q) & 1:
                    out_syn ^= cols[q]
            assert out_syn == syn_mask
            assert info["weighted"] is True
            assert info["syndrome_valid"] is True
            assert info["fallback_used"] is False
            assert info["engine"] == expected_engine
            assert _cost_of_mask(corr_mask, weights) == pytest.approx(
                optimal_cost, rel=1e-9, abs=1e-9
            )


def test_weighted_union_find_batch_matches_single_shot_and_marks_weighted():
    n = 7
    rng = np.random.default_rng(11)
    weights = rng.uniform(0.1, 2.5, size=n)
    decoder = UnionFindDecoder.for_repetition(n, weights=weights)
    assert decoder.weights is not None
    assert np.allclose(decoder.weights, weights)

    syndrome_map = [[k, k + 1] for k in range(n - 1)]
    H = _check_matrix(syndrome_map, n)
    shots = 40
    errors = rng.integers(0, 2, size=(shots, n), dtype=np.uint8)
    syndromes = (errors @ H.T) % 2

    dense = decoder.decode_batch_dense(syndromes)
    dense_info = dict(decoder.last_info)
    assert dense.shape == (shots, n)
    assert dense_info["weighted"] is True
    assert dense_info["engine"] == "native-graph-batch-dense"

    singles = np.zeros_like(dense)
    for shot in range(shots):
        correction, info = decoder.decode_with_info(syndromes[shot])
        assert info["weighted"] is True
        for q, _pauli in correction:
            singles[shot, int(q)] ^= 1
    assert np.array_equal(dense, singles)

    batch_corrections = decoder.decode_batch(syndromes)
    assert decoder.last_info["weighted"] is True
    rebuilt = np.zeros_like(dense)
    for shot, correction in enumerate(batch_corrections):
        for q, _pauli in correction:
            rebuilt[shot, int(q)] ^= 1
    assert np.array_equal(dense, rebuilt)


def test_weighted_erasure_batches_match_single_shot():
    code = ToricCode2D(3)
    _x_checks, z_checks = code.stabilizers()
    n = code.n_data
    H = _check_matrix(z_checks, n)
    rng = np.random.default_rng(17)
    weights = rng.uniform(0.2, 2.0, size=n)
    decoder = UnionFindDecoder(n, z_checks, weights=weights)

    shots = 16
    errors = rng.integers(0, 2, size=(shots, n), dtype=np.uint8)
    syndromes = (errors @ H.T) % 2

    per_shot = [
        sorted(rng.choice(n, size=2, replace=False).tolist())
        for _ in range(shots)
    ]
    dense = decoder.decode_batch_dense(syndromes, erasures=per_shot)
    info = dict(decoder.last_info)
    assert info["weighted"] is True
    assert info.get("per_shot_erasures") is True
    single = np.zeros_like(dense)
    for shot in range(shots):
        correction, shot_info = decoder.decode_with_info(
            syndromes[shot], erasures=per_shot[shot]
        )
        assert shot_info["weighted"] is True
        for q, _pauli in correction:
            single[shot, int(q)] ^= 1
    assert np.array_equal(dense, single)

    fixed = [0, 1, 2]
    dense_fixed = decoder.decode_batch_dense(syndromes, erasures=fixed)
    assert decoder.last_info["weighted"] is True
    single_fixed = np.zeros_like(dense_fixed)
    for shot in range(shots):
        correction, shot_info = decoder.decode_with_info(
            syndromes[shot], erasures=fixed
        )
        assert shot_info["weighted"] is True
        for q, _pauli in correction:
            single_fixed[shot, int(q)] ^= 1
    assert np.array_equal(dense_fixed, single_fixed)


def test_weighted_css_batch_metadata_and_corrections():
    code = ToricCode2D(3)
    x_checks, z_checks = code.stabilizers()
    n = code.n_data
    Hx = _check_matrix(x_checks, n)
    Hz = _check_matrix(z_checks, n)
    rng = np.random.default_rng(19)
    weights = rng.uniform(0.2, 2.0, size=n)
    decoder = CSSDecoder(x_checks, z_checks, weights_x=weights, weights_z=weights)

    shots = 12
    e_x = rng.integers(0, 2, size=(shots, n), dtype=np.uint8)
    e_z = rng.integers(0, 2, size=(shots, n), dtype=np.uint8)
    syn_z = (e_x @ Hz.T) % 2
    syn_x = (e_z @ Hx.T) % 2

    dense = decoder.decode_batch_dense(syn_x, syn_z)
    info = dict(decoder.last_info)
    assert info["weighted"] is True
    assert dense.shape == (shots, n)
    code_for_pauli = {"X": 1, "Z": 2, "Y": 3}
    for shot in range(shots):
        correction, shot_info = decoder.decode_with_info(
            syn_x[shot], syn_z[shot]
        )
        assert shot_info["weighted"] is True
        row = np.zeros(n, dtype=np.uint8)
        for q, pauli in correction:
            row[int(q)] = code_for_pauli[pauli]
        assert np.array_equal(row, dense[shot])


def _stim_dems():
    stim = pytest.importorskip("stim")
    dems = []
    for distance in (3, 5):
        circuit = stim.Circuit.generated(
            "surface_code:rotated_memory_z",
            distance=distance,
            rounds=distance,
            after_clifford_depolarization=0.004,
            before_round_data_depolarization=0.004,
            before_measure_flip_probability=0.004,
            after_reset_flip_probability=0.004,
        )
        dems.append(
            (
                f"rotated_memory_z_d{distance}",
                circuit.detector_error_model(decompose_errors=True),
            )
        )
    for seed in (101, 202):
        rng = random.Random(seed)
        n_detectors = 12
        seen = set()
        lines = []
        while len(lines) < 24:
            u = rng.randrange(n_detectors)
            v = rng.randrange(n_detectors)
            if u == v:
                continue
            key = (u, v)
            if key in seen:
                continue
            seen.add(key)
            p = rng.uniform(0.001, 0.15)
            obs = rng.randrange(4)
            dets = f"D{u}" if rng.random() < 0.3 else f"D{u} D{v}"
            obs_part = f" L{obs}" if obs else ""
            lines.append(f"error({p}) {dets}{obs_part}")
        dems.append((f"synthetic_{seed}", stim.DetectorErrorModel("\n".join(lines))))
    return dems


def test_dem_decode_weight_and_prediction_match_pymatching():
    pymatching = pytest.importorskip("pymatching")
    dems = _stim_dems()
    for label, dem in dems:
        decoder = DetectorErrorModelDecoder(dem)
        matcher = pymatching.Matching.from_detector_error_model(dem)
        sampler = dem.compile_sampler(seed=777)
        dets = sampler.sample(shots=150)[0]
        for row in dets.astype(np.uint8):
            pm_pred, pm_weight = matcher.decode(row, return_weight=True)
            sf_pred, info = decoder.decode_with_info(row)
            assert info["syndrome_valid"] is True, label
            assert info["weight"] == pytest.approx(
                float(pm_weight), rel=1e-9, abs=1e-9
            ), label
            assert np.array_equal(
                pm_pred.astype(bool), sf_pred.astype(bool)
            ), label
