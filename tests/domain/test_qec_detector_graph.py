"""Circuit-level detector-graph decoder tests (T-A3)."""

import math

import numpy as np
import pytest

pytestmark = pytest.mark.domain

qec = pytest.importorskip("superfermion.qec", reason="qec module unavailable")

DetectorErrorModelDecoder = qec.DetectorErrorModelDecoder
_core = pytest.importorskip(
    "superfermion._sf_core", reason="native extension unavailable"
)
if not hasattr(_core, "DetectorGraphDecoder"):
    pytest.skip(
        "extension was built without DetectorGraphDecoder",
        allow_module_level=True,
    )
RustDetectorGraph = _core.DetectorGraphDecoder


def _expand_mask(mask, n_obs):
    return [((int(mask) >> obs) & 1) for obs in range(n_obs)]


def test_binding_getters_decode_and_dense_batch():
    dec = RustDetectorGraph(
        2,
        2,
        [0, 1, 0],
        [1, 2, 2],
        [1.0, 2.0, 0.5],
        [0b01, 0b10, 0b11],
    )
    assert dec.n_detectors == 2
    assert dec.n_observables == 2
    assert dec.n_edges == 3

    assert dec.decode([0, 0]) == 0
    assert dec.decode([1, 0]) == 0b11
    assert dec.decode([0, 1]) == 0b10
    assert dec.decode([1, 1]) == 0b01
    assert dec.decode([0]) is None
    assert dec.decode([2, 0]) is None

    syndromes = [[0, 0], [1, 0], [0, 1], [1, 1]]
    assert dec.decode_batch(syndromes) == [0, 3, 2, 1]

    arr = np.array(syndromes, dtype=np.uint8)
    out, failed = dec.decode_batch_dense_observables(arr)
    assert failed == []
    assert out.shape == (4, 2)
    assert out.dtype == np.uint8
    expected = [(_expand_mask(m, 2)) for m in (0, 3, 2, 1)]
    assert out.tolist() == expected


def test_binding_weighted_shortest_path_and_observables():
    # Direct boundary edge costs 1.0 (obs 1); detour 0->2->1->boundary costs
    # 0.6 and XORs obs 2^4^8 = 14.
    detour = RustDetectorGraph(
        3,
        4,
        [0, 0, 2, 1],
        [3, 2, 1, 3],
        [1.0, 0.2, 0.2, 0.2],
        [1, 2, 4, 8],
    )
    assert detour.decode([1, 0, 0]) == 14
    assert detour.decode([0, 0, 0]) == 0

    direct = RustDetectorGraph(
        3,
        4,
        [0, 0, 2, 1],
        [3, 2, 1, 3],
        [1.0, 2.0, 0.2, 0.2],
        [1, 2, 4, 8],
    )
    assert direct.decode([1, 0, 0]) == 1


def test_binding_matching_choice_and_failed_shots():
    # Pairing 0-1 (cost 0.4) beats two boundary edges (cost 2.0).
    pair_graph = RustDetectorGraph(
        2,
        1,
        [0, 0, 1],
        [1, 2, 2],
        [0.4, 1.0, 1.0],
        [1, 1, 1],
    )
    assert pair_graph.decode([1, 1]) == 1
    assert pair_graph.decode([1, 0]) == 1
    assert pair_graph.decode([0, 1]) == 1

    # Detector 1 is isolated: syndromes touching it cannot be matched.
    broken = RustDetectorGraph(2, 1, [0], [2], [1.0], [1])
    assert broken.decode([0, 0]) == 0
    assert broken.decode([1, 0]) == 1
    assert broken.decode([0, 1]) is None
    assert broken.decode([1, 1]) is None
    assert broken.decode_batch([[0, 0], [0, 1], [1, 0], [1, 1]]) == [
        0,
        None,
        1,
        None,
    ]
    arr = np.array(
        [[0, 0], [0, 1], [1, 0], [1, 1], [0, 0]], dtype=np.uint8
    )
    out, failed = broken.decode_batch_dense_observables(arr)
    assert failed == [1, 3]
    assert out.shape == (5, 1)
    assert out.reshape(-1).tolist() == [0, 0, 1, 0, 0]
    with pytest.raises(ValueError, match="columns"):
        broken.decode_batch_dense_observables(
            np.zeros((2, 3), dtype=np.uint8)
        )


def test_binding_dense_batch_matches_individual_rayon_path():
    dec = RustDetectorGraph(
        3,
        3,
        [0, 1, 0, 2, 1],
        [1, 2, 3, 3, 3],
        [0.7, 0.5, 1.3, 0.9, 1.7],
        [0b001, 0b010, 0b100, 0b101, 0b111],
    )
    rng = np.random.default_rng(20261225)
    syndromes = rng.integers(0, 2, size=(64, 3), dtype=np.uint8)
    # 64 shots exercises the Rayon parallel path (threshold is 32).
    out, failed = dec.decode_batch_dense_observables(syndromes)
    assert failed == []
    assert out.shape == (64, 3)
    singles = dec.decode_batch([row.tolist() for row in syndromes])
    expected = [
        _expand_mask(mask, 3) if mask is not None else [0, 0, 0]
        for mask in singles
    ]
    assert out.tolist() == expected

    # Fortran-ordered input takes the non-contiguous fallback branch.
    fortran = np.asfortranarray(syndromes)
    assert not fortran.flags["C_CONTIGUOUS"]
    out_f, failed_f = dec.decode_batch_dense_observables(fortran)
    assert failed_f == []
    assert out_f.tolist() == expected


def test_binding_rejects_invalid_graphs():
    with pytest.raises(ValueError):
        RustDetectorGraph(1, 65, [0], [1], [1.0], [0])
    with pytest.raises(ValueError):
        RustDetectorGraph(2, 1, [0, 1], [2], [1.0, 1.0], [0, 0])
    with pytest.raises(ValueError):
        RustDetectorGraph(2, 1, [0], [1], [1.0], [0, 0])
    with pytest.raises(ValueError):
        RustDetectorGraph(1, 1, [1], [1], [1.0], [0])
    with pytest.raises(ValueError):
        RustDetectorGraph(1, 1, [0], [2], [1.0], [0])
    with pytest.raises(ValueError):
        RustDetectorGraph(1, 1, [0], [0], [1.0], [0])
    with pytest.raises(ValueError):
        RustDetectorGraph(1, 1, [0], [1], [-1.0], [0])
    with pytest.raises(ValueError):
        RustDetectorGraph(1, 1, [0], [1], [float("nan")], [0])
    with pytest.raises(ValueError):
        RustDetectorGraph(1, 1, [0], [1], [float("inf")], [0])
    with pytest.raises(ValueError):
        RustDetectorGraph(1, 2, [0], [1], [1.0], [4])

    empty = RustDetectorGraph(0, 2, [], [], [], [])
    assert empty.n_detectors == 0
    assert empty.n_observables == 2
    assert empty.n_edges == 0
    assert empty.decode([]) == 0
    assert empty.decode_batch([[], []]) == [0, 0]
    out, failed = empty.decode_batch_dense_observables(
        np.zeros((3, 0), dtype=np.uint8)
    )
    assert failed == []
    assert out.shape == (3, 2)
    assert out.tolist() == [[0, 0], [0, 0], [0, 0]]


def test_dem_merge_weight_formula_and_zero_detector_skip():
    stim = pytest.importorskip("stim")
    text = """
    error(0.1) D0 D1 L0
    error(0.1) D0 D1 L0
    error(0.3) D0
    error(0.3) D1
    error(0.05) L0
    """
    dec = DetectorErrorModelDecoder(text)
    assert dec.n_detectors == 2
    assert dec.n_observables == 1
    assert dec.num_edges == 3
    assert dec.stats == {
        "n_detectors": 2,
        "n_observables": 1,
        "error_instructions": 5,
        "components": 5,
        "zero_detector_components": 1,
        "merged_groups": 3,
        "edges": 3,
        "engine": "detector-graph-mwpm",
        "auto_undecomposed": False,
    }
    # Merged pair probability 0.18 -> weight 1.516 < 2*0.847 (boundaries).
    pred, info = dec.decode_with_info([1, 1])
    assert pred.tolist() == [1]
    assert info["decoder"] == "detector_graph"
    assert info["backend"] == "rust"
    assert info["engine"] == "detector-graph-mwpm"
    assert info["syndrome_valid"] is True
    assert info["fallback_used"] is False
    assert info["n_detectors"] == 2
    assert info["n_observables"] == 1
    assert info["n_defects"] == 2
    assert info["weight"] == pytest.approx(math.log(0.82 / 0.18), rel=1e-6)
    assert info["prediction_mask"] == 1
    assert dec.last_info == info
    assert dec.decode([1, 0]).tolist() == [0]
    assert dec.decode([0, 1]).tolist() == [0]
    assert dec.decode([0, 0]).tolist() == [0]
    # A single defect matched to the boundary costs ln((1-0.3)/0.3); an empty
    # syndrome has zero matching weight.
    _, single_info = dec.decode_with_info([1, 0])
    assert single_info["weight"] == pytest.approx(math.log(0.7 / 0.3), rel=1e-6)
    _, empty_info = dec.decode_with_info([0, 0])
    assert empty_info["weight"] == 0.0

    # A single unmerged 0.1 pair (weight 2.197) loses to boundaries (1.695).
    lighter = DetectorErrorModelDecoder(
        stim.DetectorErrorModel(
            "error(0.1) D0 D1 L0\nerror(0.3) D0\nerror(0.3) D1"
        )
    )
    assert lighter.stats["merged_groups"] == 3
    assert lighter.decode([1, 1]).tolist() == [0]


def test_dem_component_xor_observables_and_separators():
    pytest.importorskip("stim")
    # D0 toggled twice in one component cancels; only D1 remains.
    dec = DetectorErrorModelDecoder("error(0.02) D0 D0 D1 L1")
    assert dec.n_detectors == 2
    assert dec.n_observables == 2
    assert dec.num_edges == 1
    assert dec.stats["components"] == 1
    assert dec.decode([0, 1]).tolist() == [0, 1]
    assert dec.decode([0, 0]).tolist() == [0, 0]
    pred, info = dec.decode_with_info([1, 0])
    assert pred is None
    assert info["syndrome_valid"] is False
    assert info["fallback_used"] is False

    # Separators split one error instruction into independent components.
    dec2 = DetectorErrorModelDecoder(
        "error(0.01) D0 D1 ^ D2 L0\n"
        "error(0.02) D0 L0 ^ D3 L1"
    )
    assert dec2.n_detectors == 4
    assert dec2.n_observables == 2
    assert dec2.num_edges == 4
    assert dec2.stats["components"] == 4
    assert dec2.stats["zero_detector_components"] == 0
    assert dec2.decode([1, 0, 0, 0]).tolist() == [1, 0]
    assert dec2.decode([1, 1, 0, 0]).tolist() == [0, 0]
    assert dec2.decode([0, 0, 1, 1]).tolist() == [1, 1]
    assert dec2.decode([1, 0, 0, 1]).tolist() == [1, 1]


def test_dem_errors_zero_probability_and_validation():
    pytest.importorskip("stim")
    # Hyperedge instructions (3+ detectors in one component) now use the
    # pure-Python hypergraph BP+OSD engine instead of being rejected.
    dec_hyper = DetectorErrorModelDecoder("error(0.01) D0 D1 D2 L0")
    assert dec_hyper.n_detectors == 3
    assert dec_hyper.n_observables == 1
    assert dec_hyper.num_edges == 0
    assert dec_hyper.stats == {
        "n_detectors": 3,
        "n_observables": 1,
        "error_instructions": 1,
        "mechanisms": 1,
        "hyperedge_mechanisms": 1,
        "zero_detector_mechanisms": 0,
        "engine": "hypergraph-bposd",
        "auto_undecomposed": False,
    }
    pred, info = dec_hyper.decode_with_info([1, 1, 1])
    assert pred.tolist() == [1]
    assert info["decoder"] == "detector_graph"
    assert info["backend"] == "python"
    assert info["engine"] == "hypergraph-bposd"
    assert info["syndrome_valid"] is True
    assert info["weight"] == 1
    assert info["prediction_mask"] == 1
    assert dec_hyper.decode([0, 0, 0]).tolist() == [0]
    with pytest.raises(ValueError, match="no valid hypergraph correction"):
        dec_hyper.decode([1, 1, 0])
    with pytest.raises(ValueError, match="64 observables"):
        DetectorErrorModelDecoder("error(0.01) D0 L64")
    with pytest.raises(ValueError, match="probability"):
        DetectorErrorModelDecoder("error(1.0) D0")
    with pytest.raises(TypeError):
        DetectorErrorModelDecoder(12345)

    # p == 0 instructions are counted but skipped before building components.
    dec0 = DetectorErrorModelDecoder(
        "error(0.0) D0 L0\nerror(0.7) D0 L0"
    )
    assert dec0.stats["error_instructions"] == 2
    assert dec0.stats["components"] == 1
    assert dec0.stats["edges"] == 1
    assert dec0.decode([1]).tolist() == [1]

    # A pure logical error with zero detectors yields a graphless decoder.
    dec_z = DetectorErrorModelDecoder("error(0.1) L0")
    assert dec_z.n_detectors == 0
    assert dec_z.n_observables == 1
    assert dec_z.num_edges == 0
    assert dec_z.stats["zero_detector_components"] == 1
    assert dec_z.decode([]).tolist() == [0]
    out_z = dec_z.decode_batch_dense(np.zeros((3, 0), dtype=np.uint8))
    assert out_z.shape == (3, 1)
    assert out_z.tolist() == [[0], [0], [0]]

    dec = DetectorErrorModelDecoder("error(0.1) D0 L0")
    with pytest.raises(ValueError, match="length 1"):
        dec.decode([0, 1])
    with pytest.raises(ValueError, match="0 or 1"):
        dec.decode([2])
    with pytest.raises(ValueError, match="1 columns"):
        dec.decode_batch_dense(np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="0 or 1"):
        dec.decode_batch_dense(np.array([[2]], dtype=np.uint8))
    with pytest.raises(ValueError, match="1-D or 2-D"):
        dec.decode_batch_dense(np.zeros((1, 1, 1), dtype=np.uint8))


def test_dem_failure_handling_and_batch_api():
    pytest.importorskip("stim")
    dec = DetectorErrorModelDecoder("error(0.1) D0 D1\nerror(0.2) D2 L0")
    rows = np.array(
        [[1, 0, 0], [1, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.uint8
    )
    pred, info = dec.decode_with_info(rows[0])
    assert pred is None
    assert info["syndrome_valid"] is False
    assert info["fallback_used"] is False
    assert info["engine"] == "detector-graph-mwpm"
    assert info["n_defects"] == 1
    assert "prediction_mask" not in info
    with pytest.raises(ValueError, match="no perfect matching"):
        dec.decode(rows[0])

    out = dec.decode_batch_dense(rows, raise_on_failure=False)
    assert out.shape == (4, 1)
    assert out.astype(int).ravel().tolist() == [0, 0, 1, 1]
    assert dec.last_info["engine"] == "detector-graph-batch-dense"
    assert dec.last_info["batch_size"] == 4
    assert dec.last_info["native_decoded"] == 3
    assert dec.last_info["failed_shots"] == [0]
    assert dec.last_info["syndrome_valid"] is False
    assert dec.last_info["fallback_used"] is False

    with pytest.raises(ValueError, match="no perfect matching"):
        dec.decode_batch_dense(rows)
    assert dec.last_info["failed_shots"] == [0]
    assert dec.last_info["native_decoded"] == 3
    with pytest.raises(ValueError, match="no perfect matching"):
        dec.decode_batch(rows)

    ok = dec.decode_batch(rows[1:])
    assert [row.tolist() for row in ok] == [[0], [1], [1]]
    out_ok = dec.decode_batch_dense(rows[1:])
    assert out_ok.astype(int).ravel().tolist() == [0, 1, 1]
    assert dec.last_info["failed_shots"] == []
    assert dec.last_info["syndrome_valid"] is True
    assert dec.last_info["native_decoded"] == 3

    single_row = dec.decode_batch_dense(rows[2])
    assert single_row.shape == (1, 1)
    assert single_row.astype(int).ravel().tolist() == [1]

    empty = dec.decode_batch_dense(np.zeros((0, 3), dtype=np.uint8))
    assert empty.shape == (0, 1)
    assert dec.last_info["batch_size"] == 0
    assert dec.last_info["failed_shots"] == []
    empty_1d = dec.decode_batch_dense(np.array([], dtype=np.uint8))
    assert empty_1d.shape == (0, 1)


def test_dem_rayon_batch_matches_single_shots():
    pytest.importorskip("stim")
    dec = DetectorErrorModelDecoder(
        "error(0.1) D0 D1 L0\nerror(0.2) D0\nerror(0.3) D1"
    )
    patterns = [[0, 0], [1, 0], [0, 1], [1, 1]]
    syn = np.array([patterns[i % 4] for i in range(40)], dtype=np.uint8)
    # 40 shots exercises the Rayon parallel batch path (threshold is 32).
    dense = dec.decode_batch_dense(syn)
    assert dense.shape == (40, 1)
    assert dec.last_info["native_decoded"] == 40
    assert dec.last_info["failed_shots"] == []
    singles = [int(dec.decode(syn[i])[0]) for i in range(40)]
    assert dense.reshape(-1).tolist() == singles

    fortran = np.asfortranarray(syn)
    assert not fortran.flags["C_CONTIGUOUS"]
    dense_f = dec.decode_batch_dense(fortran)
    assert dense_f.reshape(-1).tolist() == singles


def test_dem_circuit_conversion_and_pymatching_agreement():
    stim = pytest.importorskip("stim")
    pymatching = pytest.importorskip("pymatching")
    noise = {
        "after_clifford_depolarization": 0.001,
        "before_round_data_depolarization": 0.001,
        "before_measure_flip_probability": 0.001,
        "after_reset_flip_probability": 0.001,
    }
    for distance, expected_edges in ((3, 78), (5, 502)):
        circuit = stim.Circuit.generated(
            "surface_code:rotated_memory_z",
            distance=distance,
            rounds=distance,
            **noise,
        )
        dem = circuit.detector_error_model(decompose_errors=True)
        dec_circuit = DetectorErrorModelDecoder(circuit)
        dec_dem = DetectorErrorModelDecoder(dem)
        assert dec_circuit.stats == dec_dem.stats
        assert dec_circuit.n_detectors == dem.num_detectors
        assert dec_circuit.n_observables == dem.num_observables
        assert dec_circuit.num_edges == expected_edges

        pm = pymatching.Matching.from_detector_error_model(dem)
        assert dec_circuit.n_detectors == pm.num_detectors
        assert dec_circuit.n_observables == pm.num_fault_ids
        assert dec_circuit.num_edges == pm.num_edges

        dets, obs = circuit.compile_detector_sampler(
            seed=20261225
        ).sample(shots=500, separate_observables=True)
        dets_u8 = dets.astype(np.uint8)
        pred = dec_circuit.decode_batch_dense(dets_u8)
        assert pred.shape == (500, dem.num_observables)
        assert pred.dtype == np.uint8
        info = dec_circuit.last_info
        assert info["engine"] == "detector-graph-batch-dense"
        assert info["batch_size"] == 500
        assert info["native_decoded"] == 500
        assert info["failed_shots"] == []
        assert info["syndrome_valid"] is True
        assert info["fallback_used"] is False

        pm_pred = pm.decode_batch(dets)
        assert np.array_equal(pred.astype(bool), pm_pred.astype(bool))
        assert np.array_equal(
            pred.astype(bool),
            dec_dem.decode_batch_dense(dets_u8).astype(bool),
        )
        obs_bool = obs.astype(bool)
        ours_err = int(np.any(pred.astype(bool) != obs_bool, axis=1).sum())
        pm_err = int(np.any(pm_pred.astype(bool) != obs_bool, axis=1).sum())
        assert ours_err == pm_err

        sample = [0, 1, 7, 42, 199, 499]
        singles = dec_circuit.decode_batch(dets_u8[sample])
        for idx, single in zip(sample, singles):
            assert np.array_equal(single, pred[idx])
            one, sinfo = dec_circuit.decode_with_info(dets_u8[idx])
            assert np.array_equal(one, pred[idx])
            assert sinfo["syndrome_valid"] is True
            assert sinfo["engine"] == "detector-graph-mwpm"
            assert np.array_equal(dec_circuit.decode(dets_u8[idx]), pred[idx])

    # decompose_errors=False keeps hyperedges (e.g. Y-error components) and
    # routes to the hypergraph BP+OSD engine instead of being rejected.
    undecomposed = DetectorErrorModelDecoder(circuit, decompose_errors=False)
    assert undecomposed.n_detectors == dem.num_detectors
    assert undecomposed.n_observables == dem.num_observables
    assert undecomposed.num_edges == 0
    assert undecomposed.stats["engine"] == "hypergraph-bposd"
    assert undecomposed.stats["hyperedge_mechanisms"] > 0
    undecomp_pred = undecomposed.decode_batch_dense(dets_u8[:40])
    assert undecomp_pred.shape == (40, dem.num_observables)
    assert undecomp_pred.dtype == np.uint8
    assert undecomposed.last_info["engine"] == "hypergraph-bposd-batch"
    assert undecomposed.last_info["failed_shots"] == []
    undecomp_err = int(
        np.any(
            undecomp_pred.astype(bool) != obs_bool[:40], axis=1
        ).sum()
    )
    # Low-noise d=5 sample: the undecomposed hypergraph decoder still
    # recovers the logical value almost always.
    assert undecomp_err <= 5
