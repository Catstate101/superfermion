"""Regression tests for the defects confirmed by the 0.1.32 benchmark audit.

Covers:
- BP+OSD default ``osd_order=1`` (single-error corrections)
- DetectorErrorModelDecoder hypergraph BP+OSD (color code d3 accuracy, d5 build)
- HoneycombCode default [[10, 2, 3]] and QECManager bp_osd single-error recovery
- NeuralDecoder surface Z-check syndrome width (6 for d=3, 20 for d=5)
- Dynamic stabilizer trajectories + Python Clifford fallback for ECR/SXDG
"""

import warnings

import numpy as np
import pytest

import superfermion as sf
from superfermion.circuit import Circuit

pytestmark = pytest.mark.domain

qec = pytest.importorskip("superfermion.qec", reason="qec module unavailable")

DetectorErrorModelDecoder = qec.DetectorErrorModelDecoder
BPOSD_Decoder = qec.BPOSD_Decoder
NeuralDecoder = qec.NeuralDecoder
QECManager = qec.QECManager
HoneycombCode = qec.HoneycombCode

# Steane/Hamming parity check: rank 3, 7 columns.
_STEANE_H = np.array(
    [
        [1, 0, 1, 0, 1, 0, 1],
        [0, 1, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 1, 1, 1],
    ],
    dtype=np.int32,
)


def _rank2(rows):
    """GF(2) rank of a list of qubit-support iterables."""
    mat = []
    for support in rows:
        r = 0
        for q in support:
            r ^= 1 << int(q)
        mat.append(r)
    basis = []
    for r in mat:
        for b in basis:
            r = min(r, r ^ b)
        if r:
            basis.append(r)
            basis.sort(reverse=True)
    return len(basis)


def _color_circuit(distance, p):
    stim = pytest.importorskip("stim")
    return stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=distance,
        rounds=distance,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


class TestHypergraphDEM:
    def test_hyperedge_mechanism_uses_hypergraph_engine(self):
        pytest.importorskip("stim")
        dec = DetectorErrorModelDecoder("error(0.01) D0 D1 D2 L0")
        assert dec.n_detectors == 3
        assert dec.n_observables == 1
        assert dec.num_edges == 0
        assert dec.stats == {
            "n_detectors": 3,
            "n_observables": 1,
            "error_instructions": 1,
            "mechanisms": 1,
            "hyperedge_mechanisms": 1,
            "zero_detector_mechanisms": 0,
            "engine": "hypergraph-bposd",
            "auto_undecomposed": False,
        }
        pred, info = dec.decode_with_info([1, 1, 1])
        assert pred.tolist() == [1]
        assert info["backend"] == "python"
        assert info["engine"] == "hypergraph-bposd"
        assert info["syndrome_valid"] is True
        assert info["weight"] == 1
        assert dec.decode([0, 0, 0]).tolist() == [0]
        with pytest.raises(ValueError, match="no valid hypergraph correction"):
            dec.decode([1, 1, 0])

        rows = np.array([[0, 0, 0], [1, 1, 1], [1, 1, 0]], dtype=np.uint8)
        out = dec.decode_batch_dense(rows, raise_on_failure=False)
        assert out.tolist() == [[0], [1], [0]]
        assert dec.last_info["engine"] == "hypergraph-bposd-batch"
        assert dec.last_info["failed_shots"] == [2]

    def test_color_d3_hypergraph_accuracy_and_d5_build(self):
        circ3 = _color_circuit(3, 0.005)
        graph = DetectorErrorModelDecoder(circ3, decompose_errors=True)
        hyper = DetectorErrorModelDecoder(circ3, decompose_errors=False)
        assert "components" in graph.stats
        assert graph.stats["edges"] > 0
        assert graph.num_edges > 0
        assert hyper.stats["engine"] == "hypergraph-bposd"
        assert hyper.n_detectors == 9
        assert hyper.n_observables == 1
        assert hyper.stats["hyperedge_mechanisms"] > 0
        assert hyper.stats["auto_undecomposed"] is False

        dets, obs = circ3.compile_detector_sampler(seed=42).sample(
            shots=200, separate_observables=True
        )
        dets_u8 = dets.astype(np.uint8)
        g_pred = graph.decode_batch_dense(dets_u8)
        h_pred = hyper.decode_batch_dense(dets_u8)
        assert hyper.last_info["engine"] == "hypergraph-bposd-batch"
        assert hyper.last_info["failed_shots"] == []
        obs_bool = obs.astype(bool)
        g_err = int(np.any(g_pred.astype(bool) != obs_bool, axis=1).sum())
        h_err = int(np.any(h_pred.astype(bool) != obs_bool, axis=1).sum())
        assert h_err < g_err, f"hypergraph {h_err} did not beat graphlike {g_err}"
        assert h_err <= 14

        # Color d=5 has undecomposable hyperedges: default conversion falls
        # back to the undecomposed DEM + hypergraph BP+OSD instead of raising.
        circ5 = _color_circuit(5, 0.005)
        dec5 = DetectorErrorModelDecoder(circ5)
        assert dec5.stats["engine"] == "hypergraph-bposd"
        assert dec5.stats["auto_undecomposed"] is True
        assert dec5.n_detectors == 45
        assert dec5.n_observables == 1
        assert dec5.stats["hyperedge_mechanisms"] > 500
        dets5, obs5 = circ5.compile_detector_sampler(seed=42).sample(
            shots=8, separate_observables=True
        )
        pred5 = dec5.decode_batch_dense(dets5.astype(np.uint8))
        assert pred5.shape == (8, 1)
        assert dec5.last_info["engine"] == "hypergraph-bposd-batch"
        assert dec5.last_info["failed_shots"] == []
        err5 = int(
            np.any(pred5.astype(bool) != obs5.astype(bool), axis=1).sum()
        )
        assert err5 <= 2


class TestBPOSDDefault:
    def test_default_osd_order_is_one_and_corrects_single_errors(self):
        dec_default = BPOSD_Decoder(h_matrix=_STEANE_H, error_rate=0.05)
        dec_one = BPOSD_Decoder(h_matrix=_STEANE_H, error_rate=0.05, osd_order=1)
        assert dec_default._osd_order == 1
        for q in range(_STEANE_H.shape[1]):
            err = np.zeros(_STEANE_H.shape[1], dtype=np.int32)
            err[q] = 1
            syn = (_STEANE_H @ err) % 2
            correction = dec_default.decode(syn)
            assert len(correction) == 1
            assert correction[0][0] == q
            assert correction[0][1] == "X"
            assert sorted(dec_default.decode(syn)) == sorted(dec_one.decode(syn))

    def test_qecmanager_bp_osd_recovers_single_errors(self):
        mgr = QECManager()
        from superfermion.qec.manager import _n_data_of

        for code_name in (
            "shor",
            "bacon_shor",
            "surface_2d",
            "rotated_surface",
            "honeycomb",
        ):
            code = mgr.get_code(code_name)
            x_checks, z_checks = code.stabilizers()
            n_data = _n_data_of(code, x_checks, z_checks)
            for q in range(n_data):
                res = mgr.run_logical_lifecycle(
                    code_name, error_type="X", error_qubit=q, decoder="bp_osd"
                )
                assert res["success"] is True, (
                    code_name,
                    q,
                    res["phase"],
                    res["correction_x"],
                )

        # Repetition bit-flip code corrects X by design; Y flips both sectors
        # and is uncorrectable there.
        assert mgr.run_logical_lifecycle(
            "repetition", error_type="X", error_qubit=0, decoder="bp_osd"
        )["success"] is True
        assert mgr.run_logical_lifecycle(
            "repetition", error_type="Y", error_qubit=0, decoder="bp_osd"
        )["success"] is False


class TestHoneycombCode:
    def test_default_code_is_10_2_3_and_correctable(self):
        code = HoneycombCode()
        x_checks, z_checks = code.stabilizers()
        assert len(x_checks) == 5
        assert len(z_checks) == 5
        assert all(len(c) == 4 for c in x_checks + z_checks)
        assert all(
            len(set(xs) & set(zs)) % 2 == 0
            for xs in x_checks
            for zs in z_checks
        )
        n = 10
        assert _rank2(x_checks) == 4
        assert _rank2(z_checks) == 4
        assert n - _rank2(x_checks) - _rank2(z_checks) == 2
        assert code.build().n_qubits == 20

        # d=3: every single-qubit Pauli error is detected and corrected by
        # all three pure decoders through the manager.
        mgr = QECManager()
        for decoder in ("mwpm", "union_find", "bp_osd"):
            for err_type in ("X", "Y", "Z"):
                for q in range(n):
                    res = mgr.run_logical_lifecycle(
                        "honeycomb",
                        error_type=err_type,
                        error_qubit=q,
                        decoder=decoder,
                    )
                    assert res["success"] is True, (decoder, err_type, q)


class TestNeuralDecoderShape:
    def test_surface_syndrome_width_matches_z_checks(self):
        s3 = NeuralDecoder._shape_for_model("surface_d3")
        s5 = NeuralDecoder._shape_for_model("surface_d5")
        assert s3 is not None and s5 is not None
        assert s3[0] == 9 and s3[3] == 6 and len(s3[2]) == 6
        assert s5[0] == 25 and s5[3] == 20 and len(s5[2]) == 20
        assert NeuralDecoder._shape_for_model("repetition_d3")[3] == 2

    def test_loaded_surface_d3_decodes_its_syndrome_width(self):
        smap = NeuralDecoder._surface_check_map(3)
        assert smap is not None and len(smap) == 6
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            decoder = NeuralDecoder.load_pretrained("surface_d3")
        assert decoder.n_qubits == 9
        assert decoder.n_checks == 6
        assert len(decoder._syndrome_map or []) == 6
        # Syndrome of an X error on qubit 0: check row [0, 1] fires.
        correction, info = decoder.decode_with_info([1, 0, 0, 0, 0, 0])
        assert info["syndrome_valid"] is True
        assert len(correction) >= 1
        assert all(pauli == "X" for _q, pauli in correction)


class TestStabilizerPaths:
    def test_dynamic_stabilizer_feedback_deterministic(self):
        c = Circuit(1, 1)
        c.h(0)
        c.measure(0, 0)
        c.c_if(0, 1).x(0)
        c.measure(0, 0)
        res = sf.run(c, device="cpu", method="stabilizer", shots=200, seed=7)
        assert res.metadata["backend"] == "python-stabilizer"
        assert res.metadata.get("dynamic") is True
        assert res.counts == {"0": 200}

    def test_static_sxdg_clifford_fallback(self):
        # SXDG * SX = I in the sequence applied, then H*H = I -> always "0".
        c = Circuit(1).h(0).sxdg(0).sx(0).h(0)
        res = sf.run(c, device="cpu", method="stabilizer", shots=500, seed=7)
        assert res.metadata["backend"] == "python-stabilizer"
        assert res.metadata.get("sample_path") == "python-stabilizer-tableau"
        assert res.counts == {"0": 500}

    def test_static_ecr_clifford_fallback_distribution(self):
        c = Circuit(2).h(0).ecr(0, 1)
        res = sf.run(c, device="cpu", method="stabilizer", shots=4000, seed=5)
        assert res.metadata["backend"] == "python-stabilizer"
        assert res.metadata.get("sample_path") == "python-stabilizer-tableau"
        assert sum(res.counts.values()) == 4000
        assert set(res.counts) == {"00", "01", "10", "11"}
        for count in res.counts.values():
            # Uniform over four outcomes; +/- 0.05 is ~7 sigma at 4000 shots.
            assert abs(count / 4000 - 0.25) < 0.05

    def test_static_ecr_shots_zero_probabilities(self):
        c = Circuit(2).h(0).ecr(0, 1)
        sv = dict(sf.run(c, device="cpu", method="statevector", shots=0).probabilities)
        st = dict(sf.run(c, device="cpu", method="stabilizer", shots=0).probabilities)
        assert set(sv) == set(st)
        assert max(abs(sv[k] - st[k]) for k in sv) < 1e-9

    @pytest.mark.parametrize(
        "circuit",
        [
            Circuit(1).t(0),
            Circuit(1).rx(0.5, 0),
            Circuit(2).t(0).ecr(0, 1),
            Circuit(1).h(0).measure(0, 0).t(0),
        ],
    )
    def test_non_clifford_gates_still_rejected(self, circuit):
        with pytest.raises(RuntimeError, match="non-Clifford"):
            sf.run(circuit, device="cpu", method="stabilizer", shots=10, seed=1)

    @pytest.mark.parametrize(
        "name,n_qubits,builder",
        [
            ("iswap", 2, lambda c: c.h(0).iswap(0, 1)),
            ("rx_pi2", 1, lambda c: c.h(0).rx(np.pi / 2, 0)),
            ("ry_pi2", 1, lambda c: c.h(0).ry(np.pi / 2, 0)),
            ("rz_pi2", 1, lambda c: c.h(0).rz(np.pi / 2, 0)),
            ("p_pi2", 1, lambda c: c.h(0).p(np.pi / 2, 0)),
            ("r1_pi2", 1, lambda c: c.h(0).r1(np.pi / 2, 0)),
            ("rzz_pi2", 2, lambda c: c.h(0).h(1).rzz(np.pi / 2, 0, 1)),
            ("rxx_pi2", 2, lambda c: c.h(0).rxx(np.pi / 2, 0, 1)),
            ("ryy_pi2", 2, lambda c: c.h(0).ryy(np.pi / 2, 0, 1)),
            ("cp_pi", 2, lambda c: c.h(0).h(1).cp(np.pi, 0, 1)),
            ("crx_pi", 2, lambda c: c.h(0).crx(np.pi, 0, 1)),
            ("cry_pi", 2, lambda c: c.h(0).cry(np.pi, 0, 1)),
            ("crz_pi", 2, lambda c: c.h(0).crz(np.pi, 0, 1)),
            ("crx_2pi", 2, lambda c: c.h(0).crx(2 * np.pi, 0, 1)),
            ("cu_x", 2, lambda c: c.h(0).cu(np.pi, 0, np.pi, 0, 1)),
            ("cu_y", 2, lambda c: c.h(0).cu(np.pi, np.pi, 0, 0, 1)),
            ("u_h", 2, lambda c: c.h(1).u(np.pi / 2, 0, np.pi, 0)),
            (
                "unitary_h",
                1,
                lambda c: c.unitary(
                    np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2),
                    [0],
                ),
            ),
        ],
        ids=[
            "iswap",
            "rx_pi2",
            "ry_pi2",
            "rz_pi2",
            "p_pi2",
            "r1_pi2",
            "rzz_pi2",
            "rxx_pi2",
            "ryy_pi2",
            "cp_pi",
            "crx_pi",
            "cry_pi",
            "crz_pi",
            "crx_2pi",
            "cu_x",
            "cu_y",
            "u_h",
            "unitary_h",
        ],
    )
    def test_parameterized_clifford_gates_match_statevector(
        self, name, n_qubits, builder
    ):
        clean = builder(Circuit(n_qubits))
        probs = dict(
            sf.run(clean, device="cpu", method="statevector", shots=0).probabilities
        )
        measured = builder(Circuit(n_qubits))
        for q in range(n_qubits):
            measured.measure(q, q)
        shots = 2000
        res = sf.run(
            measured, device="cpu", method="stabilizer", shots=shots, seed=11
        )
        assert res.metadata["backend"] == "python-stabilizer"
        assert res.metadata.get("sample_path") == "python-stabilizer-tableau"
        assert sum(res.counts.values()) == shots
        for key in set(probs) | set(res.counts):
            observed = res.counts.get(key, 0) / shots
            expected = probs.get(key, 0.0)
            assert abs(observed - expected) < 0.08, (name, key, observed, expected)

    @pytest.mark.parametrize(
        "circuit",
        [
            Circuit(2).cp(np.pi / 2, 0, 1),
            Circuit(2).crx(np.pi / 2, 0, 1),
            Circuit(2).cry(np.pi / 2, 0, 1),
            Circuit(2).crz(np.pi / 2, 0, 1),
            Circuit(2).ch(0, 1),
            Circuit(2).cu(np.pi / 2, 0, np.pi, 0, 1),
            Circuit(2).cu(0, 0, np.pi / 2, 0, 1),
            Circuit(1).u(0.5, 0, 0, 0),
            Circuit(2).rzz(np.pi / 4, 0, 1),
            Circuit(1).unitary(
                np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]]), [0]
            ),
        ],
        ids=[
            "cp_pi2",
            "crx_pi2",
            "cry_pi2",
            "crz_pi2",
            "ch",
            "cu_h",
            "cu_cp_pi2",
            "u_05",
            "rzz_pi4",
            "unitary_t",
        ],
    )
    def test_additional_non_clifford_gates_rejected(self, circuit):
        with pytest.raises(RuntimeError, match="non-Clifford"):
            sf.run(circuit, device="cpu", method="stabilizer", shots=10, seed=1)

    def test_dynamic_parameterized_clifford_gate(self):
        c = Circuit(1, 1)
        c.h(0)
        c.measure(0, 0)
        c.c_if(0, 1).rx(np.pi, 0)
        c.measure(0, 0)
        res = sf.run(c, device="cpu", method="stabilizer", shots=200, seed=7)
        assert res.metadata["backend"] == "python-stabilizer"
        assert res.metadata.get("dynamic") is True
        assert res.counts == {"0": 200}

    def test_rust_storage_preserves_unitary_matrix_for_stabilizer(self):
        h_mat = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
        c = Circuit(1, use_rust_storage=True)
        c.unitary(h_mat, [0]).h(0)
        res = sf.run(c, device="cpu", method="stabilizer", shots=100, seed=2)
        assert res.counts == {"0": 100}


class TestBPOSDCornerCases:
    @staticmethod
    def _syndrome_of(correction, n_data=7):
        vec = np.zeros(n_data, dtype=np.int32)
        for q, _pauli in correction:
            vec[q] ^= 1
        return vec

    def test_zero_max_iter_decodes_via_osd(self):
        dec = BPOSD_Decoder(h_matrix=_STEANE_H, error_rate=0.05, max_iter=0)
        err = np.zeros(7, dtype=np.int32)
        err[2] = 1
        syn = (_STEANE_H @ err) % 2
        correction = dec.decode(syn)
        assert np.array_equal((_STEANE_H @ self._syndrome_of(correction)) % 2, syn)
        assert sorted(q for q, _p in correction) == [2]

    def test_invalid_construction_arguments_rejected(self):
        with pytest.raises(ValueError, match="max_iter"):
            BPOSD_Decoder(h_matrix=_STEANE_H, max_iter=-1)
        with pytest.raises(TypeError, match="max_iter"):
            BPOSD_Decoder(h_matrix=_STEANE_H, max_iter=True)
        with pytest.raises(TypeError, match="osd_order"):
            BPOSD_Decoder(h_matrix=_STEANE_H, osd_order=1.5)
        with pytest.raises(ValueError, match="error_rate"):
            BPOSD_Decoder(h_matrix=_STEANE_H, error_rate=0.0)
        with pytest.raises(ValueError, match="error_rate"):
            BPOSD_Decoder(h_matrix=_STEANE_H, error_rate=1.0)
        with pytest.raises(ValueError, match="h_matrix"):
            BPOSD_Decoder(h_matrix=[0, 1])
        with pytest.raises(ValueError, match="h_matrix"):
            BPOSD_Decoder(h_matrix=np.array([[2, 0]]))
        with pytest.raises(ValueError, match="out of range"):
            BPOSD_Decoder(n_data=2, syndrome_qubit_map=[[0, -1]])

    def test_missing_matrix_wrong_width_and_nonbinary_rejected(self):
        with pytest.raises(ValueError, match="no parity-check matrix"):
            BPOSD_Decoder().decode([0])
        dec = BPOSD_Decoder(h_matrix=_STEANE_H)
        with pytest.raises(ValueError, match="syndrome must have length 3"):
            dec.decode([0, 1])
        with pytest.raises(ValueError, match="0 or 1"):
            dec.decode([2, 0, 0])

    def test_impossible_syndrome_and_more_checks_than_qubits(self):
        H = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int32)
        dec = BPOSD_Decoder(h_matrix=H, max_iter=0)
        correction = dec.decode([1, 0, 1])
        assert np.array_equal((H @ self._syndrome_of(correction, 2)) % 2, [1, 0, 1])
        with pytest.raises(ValueError, match="column space"):
            dec.decode([1, 0, 0])
        plain_bp = BPOSD_Decoder(h_matrix=H, osd_order=-1)
        with pytest.raises(ValueError, match="column space"):
            plain_bp.decode([1, 0, 0])


class TestNeuralDecoderCornerCases:
    @pytest.mark.parametrize(
        "name",
        [
            "surface_d0",
            "surface_d1",
            "repetition_d0",
            "repetition_d1",
            "surface_d3x",
            "device_d3",
        ],
    )
    def test_invalid_builtin_names_rejected(self, name):
        assert NeuralDecoder._shape_for_model(name) is None
        with pytest.raises(KeyError, match="Unknown pre-trained model"):
            NeuralDecoder.load_pretrained(name)

    def test_builders_reject_degenerate_dimensions(self):
        with pytest.raises(ValueError, match="n >= 2"):
            NeuralDecoder._build_repetition_model(1)
        with pytest.raises(ValueError, match="distance"):
            NeuralDecoder._build_surface_model(1)

    def test_surface_d5_registered_and_untrained_label_is_honest(self):
        names = NeuralDecoder.list_pretrained()
        assert names.count("surface_d5") == 1
        assert names == list(dict.fromkeys(names))
        shape = NeuralDecoder._shape_for_model("surface_d5")
        assert shape is not None and shape[0] == 25 and shape[3] == 20
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            decoder = NeuralDecoder.load_pretrained("surface_d5")
        assert any(issubclass(w.category, RuntimeWarning) for w in caught)
        assert decoder.n_qubits == 25 and decoder.n_checks == 20
        assert decoder._trained is False
        assert decoder.backend != "trained-model"

    def test_syndrome_width_validated(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            decoder = NeuralDecoder.load_pretrained("surface_d3")
        with pytest.raises(ValueError, match="syndrome must have length 6"):
            decoder.predict_proba([1, 0, 0])
        with pytest.raises(ValueError, match="syndrome must have length 6"):
            decoder.decode_with_info([1, 0, 0])


def test_python_graphlike_dem_stats_report_engine_and_auto_undecomposed(
    monkeypatch,
):
    pytest.importorskip("stim")
    import superfermion.qec.decoders as decoders_mod

    orig = decoders_mod.RustDetectorGraph
    if orig is None:
        pytest.skip("Rust DetectorGraphDecoder unavailable")

    class _FallbackGraph:
        def __init__(self, *args):
            self._inner = orig(*args)

        @staticmethod
        def from_dem_text(*args):
            return None

        def __getattr__(self, name):
            return getattr(self._inner, name)

    monkeypatch.setattr(decoders_mod, "RustDetectorGraph", _FallbackGraph)
    dec = DetectorErrorModelDecoder(
        "error(0.1) D0 D1 L0\nerror(0.05) L0"
    )
    assert dec.stats["engine"] == "detector-graph-mwpm"
    assert dec.stats["auto_undecomposed"] is False
    assert dec.stats["components"] == 2
    assert dec.stats["zero_detector_components"] == 1


class TestQECManagerCornerCases:
    def test_invalid_decoder_raises_even_with_zero_syndrome(self):
        mgr = QECManager()
        with pytest.raises(ValueError, match="Decoder bogus not supported"):
            mgr.run_logical_lifecycle(
                "repetition", error_type="Z", error_qubit=0, decoder="bogus"
            )

    @pytest.mark.parametrize("bad_qubit", [1.5, True, "0", None])
    def test_non_integer_error_qubit_rejected(self, bad_qubit):
        mgr = QECManager()
        with pytest.raises(ValueError, match="error_qubit must be an integer"):
            mgr.run_logical_lifecycle(
                "repetition", error_type="X", error_qubit=bad_qubit
            )

    def test_numpy_integer_error_qubit_accepted(self):
        mgr = QECManager()
        res = mgr.run_logical_lifecycle(
            "repetition", error_type="X", error_qubit=np.int64(1)
        )
        assert res["success"] is True

    @pytest.mark.parametrize(
        "code_name",
        [
            "repetition",
            "shor",
            "steane",
            "bacon_shor",
            "surface_2d",
            "honeycomb",
        ],
    )
    @pytest.mark.parametrize("error_type", ["X", "Y", "Z"])
    def test_simulate_measures_analytic_syndrome(self, code_name, error_type):
        mgr = QECManager()
        res = mgr.run_logical_lifecycle(
            code_name,
            error_type=error_type,
            error_qubit=0,
            decoder="mwpm",
            simulate=True,
        )
        assert res["circuit_simulated"] is True
        assert res["measured_syndrome"] == res["syndrome_detected"]
        assert res["syndrome_match"] is True
        assert len(res["measured_syndrome"]) == (
            len(res["syndrome_x"]) + len(res["syndrome_z"])
        )

    def test_simulate_false_reports_no_readout(self):
        mgr = QECManager()
        res = mgr.run_logical_lifecycle(
            "steane", error_type="X", error_qubit=0, simulate=False
        )
        assert res["measured_syndrome"] is None
        assert res["circuit_simulated"] is False
        assert res["syndrome_match"] is None
