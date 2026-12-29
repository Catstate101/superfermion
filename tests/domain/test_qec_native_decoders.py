"""Regression tests for the native Rust general-graph decoders and batch API."""

import itertools

import numpy as np
import pytest

pytestmark = pytest.mark.domain

qec = pytest.importorskip("superfermion.qec", reason="qec module unavailable")

ColorCode = qec.ColorCode
MWPMDecoder = qec.MWPMDecoder
RotatedSurfaceCode = qec.RotatedSurfaceCode
ToricCode2D = qec.ToricCode2D
UnionFindDecoder = qec.UnionFindDecoder

DECODERS = [
    (MWPMDecoder, "native-graph-mwpm"),
    (UnionFindDecoder, "native-graph-uf"),
]


def _row_masks(checks):
    out = []
    for support in checks:
        mask = 0
        for q in support:
            mask |= 1 << q
        out.append(mask)
    return out


def _check_matrix(checks, n_data):
    mat = np.zeros((len(checks), n_data), dtype=np.int32)
    for i, support in enumerate(checks):
        for q in support:
            mat[i, q] = 1
    return mat


def _column_masks(rows, n_data):
    cols = []
    for q in range(n_data):
        col = 0
        for i, row in enumerate(rows):
            if (row >> q) & 1:
                col |= 1 << i
        cols.append(col)
    return cols


def _basis(rows):
    """Echelon basis keyed by highest set bit for fast span membership."""
    basis = {}
    for row in rows:
        x = row
        while x:
            hb = x.bit_length() - 1
            if hb in basis:
                x ^= basis[hb]
            else:
                basis[hb] = x
                break
    return basis


def _in_span(basis, vector):
    x = vector
    while x:
        hb = x.bit_length() - 1
        if hb in basis:
            x ^= basis[hb]
        else:
            return False
    return True


def _syndrome_mask(pattern, cols):
    mask = 0
    for q in pattern:
        mask ^= cols[q]
    return mask


def _mask_to_vector(mask, n_checks):
    return [(mask >> i) & 1 for i in range(n_checks)]


def _correction_mask(correction):
    mask = 0
    for q, _pauli in correction:
        mask ^= 1 << q
    return mask


def _residual_mask(pattern, correction, n_data):
    residual = _syndrome_mask(pattern, [1 << q for q in range(n_data)])
    return residual ^ _correction_mask(correction)


class TestNativeGraphDecoders:
    @pytest.mark.parametrize("decoder_cls,engine", DECODERS)
    def test_repetition_single_errors(self, decoder_cls, engine):
        n = 7
        syndrome_map = [[i, i + 1] for i in range(n - 1)]
        decoder = decoder_cls(n, syndrome_map)
        syndromes = [
            [1 if q in (i, i + 1) else 0 for i in range(n - 1)]
            for q in range(n)
        ]
        for q, syndrome in enumerate(syndromes):
            correction, info = decoder.decode_with_info(syndrome)
            assert info["engine"] == engine
            assert info["backend"] == "rust"
            assert info["fallback_used"] is False
            assert info["syndrome_valid"] is True
            assert correction == [(q, "X")]

    @pytest.mark.parametrize("decoder_cls,engine", DECODERS)
    @pytest.mark.parametrize("distance", [3, 5])
    def test_rotated_surface_single_errors(self, decoder_cls, engine, distance):
        code = RotatedSurfaceCode(distance=distance)
        x_checks, z_checks = code.stabilizers()
        n = code.n_data
        zrows = _row_masks(z_checks)
        zcols = _column_masks(zrows, n)
        x_basis = _basis(_row_masks(x_checks))
        decoder = decoder_cls(n, z_checks)

        for q in range(n):
            syndrome = _mask_to_vector(zcols[q], len(z_checks))
            correction, info = decoder.decode_with_info(syndrome)
            assert info["engine"] == engine
            assert info["fallback_used"] is False
            assert info["syndrome_valid"] is True
            residual = (1 << q) ^ _correction_mask(correction)
            assert _in_span(x_basis, residual)
            assert len(correction) == 1

    @pytest.mark.parametrize("decoder_cls,engine", DECODERS)
    def test_steane_hypergraph_uses_gf2_native_path(self, decoder_cls, engine):
        code = ColorCode(3)  # [[7, 1, 3]] Steane code at distance 3
        x_checks, z_checks = code.stabilizers()
        n = code.n_data
        zcols = _column_masks(_row_masks(z_checks), n)
        x_basis = _basis(_row_masks(x_checks))
        decoder = decoder_cls(n, z_checks)

        for q in range(n):
            syndrome = _mask_to_vector(zcols[q], len(z_checks))
            correction, info = decoder.decode_with_info(syndrome)
            assert info["engine"] == engine
            assert info["fallback_used"] is False
            assert info["syndrome_valid"] is True
            residual = (1 << q) ^ _correction_mask(correction)
            assert _in_span(x_basis, residual)
            assert len(correction) == 1

    @pytest.mark.parametrize("decoder_cls,engine", DECODERS)
    def test_toric_distance_three_exhaustive_weight_two(self, decoder_cls, engine):
        code = ToricCode2D(size=3)
        x_checks, z_checks = code.stabilizers()
        n = code.n_data
        zrows = _row_masks(z_checks)
        zcols = _column_masks(zrows, n)
        x_basis = _basis(_row_masks(x_checks))
        single_cols = set(zcols)
        decoder = decoder_cls(n, z_checks)

        patterns = [()] + [(a,) for a in range(n)] + list(
            itertools.combinations(range(n), 2)
        )
        failing = set()
        ambiguous = set()
        for pat in patterns:
            syn_mask = _syndrome_mask(pat, zcols)
            syndrome = _mask_to_vector(syn_mask, len(z_checks))
            correction, info = decoder.decode_with_info(syndrome)
            assert info["engine"] == engine
            assert info["fallback_used"] is False
            assert info["syndrome_valid"] is True
            assert _correction_mask(correction) & (1 << n) == 0
            assert _syndrome_mask(
                [q for q in range(n) if (_correction_mask(correction) >> q) & 1],
                zcols,
            ) == syn_mask
            residual = _residual_mask(pat, correction, n)
            if not _in_span(x_basis, residual):
                failing.add(pat)
            if len(pat) == 2 and syn_mask in single_cols:
                ambiguous.add(pat)

        assert len(patterns) == 172
        assert len(ambiguous) == 18
        # For a distance-3 code, only weight-2 patterns that share a syndrome
        # with a weight-1 error are counted as logical failures by a
        # minimum-weight decoder.
        assert failing == ambiguous

    @pytest.mark.parametrize("decoder_cls,engine", DECODERS)
    def test_toric_distance_five_exhaustive_weight_two(self, decoder_cls, engine):
        code = ToricCode2D(size=5)
        x_checks, z_checks = code.stabilizers()
        n = code.n_data
        zrows = _row_masks(z_checks)
        zcols = _column_masks(zrows, n)
        x_basis = _basis(_row_masks(x_checks))
        decoder = decoder_cls(n, z_checks)

        patterns = [()] + [(a,) for a in range(n)] + list(
            itertools.combinations(range(n), 2)
        )
        assert len(patterns) == 1276
        for pat in patterns:
            syn_mask = _syndrome_mask(pat, zcols)
            syndrome = _mask_to_vector(syn_mask, len(z_checks))
            correction, info = decoder.decode_with_info(syndrome)
            assert info["engine"] == engine
            assert info["fallback_used"] is False
            assert info["syndrome_valid"] is True
            assert len(correction) <= len(pat)
            residual = _residual_mask(pat, correction, n)
            assert _in_span(x_basis, residual)


class TestNativeBatchAPI:
    @pytest.mark.parametrize("decoder_cls,engine", DECODERS)
    def test_batch_matches_single_and_reports_summary(self, decoder_cls, engine):
        code = RotatedSurfaceCode(distance=3)
        _x_checks, z_checks = code.stabilizers()
        n = code.n_data
        zcols = _column_masks(_row_masks(z_checks), n)
        decoder = decoder_cls(n, z_checks)
        syndromes = [
            _mask_to_vector(zcols[q], len(z_checks)) for q in range(n)
        ]

        batch = decoder.decode_batch(syndromes)
        summary = dict(decoder.last_info)
        assert summary["engine"] == "native-graph-batch"
        assert summary["backend"] == "rust"
        assert summary["batch_size"] == n
        assert summary["native_decoded"] == n

        single = [decoder.decode(s) for s in syndromes]
        assert batch == single

        as_array = np.asarray(syndromes, dtype=np.int32)
        assert decoder.decode_batch(as_array) == single
        assert decoder.decode_batch([]) == []

    @pytest.mark.parametrize("decoder_cls,_engine", DECODERS)
    def test_batch_uses_fallback_per_unsupported_shot(self, decoder_cls, _engine):
        # Two identical checks make syndrome [1, 0] unreachable, so the native
        # decoder returns None and the per-shot legacy fallback must answer it.
        decoder = decoder_cls(2, [[0, 1], [0, 1]])
        single, info = decoder.decode_with_info([1, 0])
        assert info["fallback_used"] is True
        assert "engine" not in info
        assert info["backend"] == "bposd-fallback"

        batch = decoder.decode_batch([[1, 1], [1, 0]])
        summary = dict(decoder.last_info)
        assert summary["engine"] == "native-graph-batch"
        assert summary["batch_size"] == 2
        assert summary["native_decoded"] == 1
        assert batch[1] == single

    @pytest.mark.parametrize("decoder_cls,engine", DECODERS)
    def test_batch_dense_matches_sparse_and_reports_summary(
        self, decoder_cls, engine
    ):
        code = RotatedSurfaceCode(distance=3)
        _x_checks, z_checks = code.stabilizers()
        n = code.n_data
        zrows = _check_matrix(z_checks, n)
        zcols = _column_masks(_row_masks(z_checks), n)
        decoder = decoder_cls(n, z_checks)
        syndromes = np.asarray(
            [_mask_to_vector(zcols[q], len(z_checks)) for q in range(n)],
            dtype=np.uint8,
        )

        dense = decoder.decode_batch_dense(syndromes)
        summary = dict(decoder.last_info)
        assert dense.shape == (n, n)
        assert dense.dtype == np.uint8
        assert summary["engine"] == "native-graph-batch-dense"
        assert summary["backend"] == "rust"
        assert summary["batch_size"] == n
        assert summary["native_decoded"] == n
        for q in range(n):
            correction = decoder.decode(syndromes[q].astype(np.int32))
            assert int(dense[q].sum()) == len(correction)
            assert np.array_equal((zrows @ dense[q].astype(np.int32)) % 2, syndromes[q])

        empty = decoder.decode_batch_dense(np.zeros((0, len(z_checks)), dtype=np.uint8))
        assert empty.shape == (0, n)
        assert empty.dtype == np.uint8
        assert decoder.last_info["batch_size"] == 0

    @pytest.mark.parametrize("decoder_cls,engine", DECODERS)
    def test_batch_dense_uses_fallback_per_unsupported_shot(
        self, decoder_cls, engine
    ):
        decoder = decoder_cls(2, [[0, 1], [0, 1]])
        dense = decoder.decode_batch_dense(
            np.asarray([[1, 1], [1, 0]], dtype=np.uint8)
        )
        summary = dict(decoder.last_info)
        assert dense.shape == (2, 2)
        assert summary["engine"] == "native-graph-batch-dense"
        assert summary["batch_size"] == 2
        assert summary["native_decoded"] == 1
        single = decoder.decode([1, 0])
        assert int(dense[1].sum()) == len(single)
        assert int(dense[0].sum()) == 1

    @pytest.mark.parametrize("decoder_cls,engine", DECODERS)
    def test_high_defect_count_batch_still_syndrome_valid(
        self, decoder_cls, engine
    ):
        code = RotatedSurfaceCode(distance=7)
        _x_checks, z_checks = code.stabilizers()
        n = code.n_data
        zrows = _check_matrix(z_checks, n)
        rng = np.random.default_rng(20261225)
        errs = (rng.random((64, n)) < 0.22).astype(np.uint8)
        syndromes = ((errs @ zrows.T) & 1).astype(np.uint8)
        defect_counts = syndromes.sum(axis=1)
        assert defect_counts.max() > 14
        decoder = decoder_cls(n, z_checks)
        dense = decoder.decode_batch_dense(syndromes)
        summary = dict(decoder.last_info)
        assert summary["native_decoded"] == 64
        assert summary["engine"] == "native-graph-batch-dense"
        assert np.array_equal(
            (dense.astype(np.uint8) @ zrows.T.astype(np.uint8)) & 1,
            syndromes,
        )
