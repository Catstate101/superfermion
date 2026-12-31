"""CSS dual-sector decoding tests (T-A2): exhaustive X, Z and Y patterns."""

import numpy as np
import pytest

pytestmark = pytest.mark.domain

qec = pytest.importorskip("superfermion.qec", reason="qec module unavailable")

CSSDecoder = qec.CSSDecoder
MWPMDecoder = qec.MWPMDecoder
UnionFindDecoder = qec.UnionFindDecoder
RotatedSurfaceCode = qec.RotatedSurfaceCode
ToricCode2D = qec.ToricCode2D


def _column_masks(checks, n_data):
    cols = [0] * n_data
    for a, row in enumerate(checks):
        for q in row:
            cols[q] |= 1 << a
    return cols


def _row_masks(checks):
    out = []
    for row in checks:
        mask = 0
        for q in row:
            mask |= 1 << q
        out.append(mask)
    return out


def _basis(rows):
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


def _check_matrix(checks, n_data):
    mat = np.zeros((len(checks), n_data), dtype=np.int32)
    for a, row in enumerate(checks):
        for q in row:
            mat[a, q] = 1
    return mat


def _enumerate_pauli_patterns(n_data):
    """All Pauli patterns of weight <= 2 as (x_masks, z_masks) arrays."""
    xs = [0]
    zs = [0]
    for q in range(n_data):
        bit = 1 << q
        xs.extend([bit, 0, bit])  # X, Z, Y
        zs.extend([0, bit, bit])
    for a in range(n_data):
        ba = 1 << a
        for b in range(a + 1, n_data):
            bb = 1 << b
            for xa, za in ((ba, 0), (0, ba), (ba, ba)):
                for xb, zb in ((bb, 0), (0, bb), (bb, bb)):
                    xs.append(xa | xb)
                    zs.append(za | zb)
    return (
        np.asarray(xs, dtype=np.uint64),
        np.asarray(zs, dtype=np.uint64),
    )


def _syndrome_masks(cols, masks, n_data):
    syn = np.zeros(masks.shape[0], dtype=np.uint64)
    for q in range(n_data):
        c = cols[q]
        if c:
            bit = (masks >> np.uint64(q)) & np.uint64(1)
            syn ^= bit * np.uint64(c)
    return syn


def _expand_syndromes(syn_masks, n_checks):
    bits = np.arange(n_checks, dtype=np.uint64)
    return ((syn_masks[:, None] >> bits[None, :]) & np.uint64(1)).astype(
        np.uint8
    )


def _unpack_bit_columns(masks, n_data):
    bits = np.arange(n_data, dtype=np.uint64)
    return ((masks[:, None] >> bits[None, :]) & np.uint64(1)).astype(
        np.uint8
    )


def _pack_bit_columns(bits, n_data):
    weights = np.uint64(1) << np.arange(n_data, dtype=np.uint64)
    return (bits.astype(np.uint64) * weights[None, :]).sum(
        axis=1, dtype=np.uint64
    )


def _min_weight_expectation(checks, other_checks, masks, n_data):
    """Brute-force min-weight success expectation for each error mask.

    Returns ``(expected_fail, ambiguous)`` boolean arrays. ``expected_fail`` is
    only meaningful where ``ambiguous`` is False (all minimum-weight
    corrections lie in the same coset modulo the stabilizer span).
    """
    masks_list = [int(m) for m in masks.tolist()]
    syn = _syndrome_masks(
        _column_masks(checks, n_data), masks, n_data
    ).tolist()
    stab = _basis(_row_masks(other_checks))
    groups = {}
    for i, s in enumerate(syn):
        groups.setdefault(s, []).append(i)
    expected_fail = np.zeros(len(masks_list), dtype=bool)
    ambiguous = np.zeros(len(masks_list), dtype=bool)
    for idxs in groups.values():
        if len(idxs) == 1:
            continue
        weights = [masks_list[i].bit_count() for i in idxs]
        w_min = min(weights)
        min_masks = [
            masks_list[i] for i, w in zip(idxs, weights) if w == w_min
        ]
        for i in idxs:
            outcomes = {
                _in_span(stab, masks_list[i] ^ c) for c in min_masks
            }
            if len(outcomes) > 1:
                ambiguous[i] = True
            elif not next(iter(outcomes)):
                expected_fail[i] = True
    return expected_fail, ambiguous


def _correction_masks_from_correction(correction):
    x_mask = 0
    z_mask = 0
    for q, pauli in correction:
        if pauli in ("X", "Y"):
            x_mask ^= 1 << q
        if pauli in ("Z", "Y"):
            z_mask ^= 1 << q
    return x_mask, z_mask


def _dense_row_from_correction(correction, n_data):
    row = np.zeros(n_data, dtype=np.uint8)
    for q, pauli in correction:
        row[q] = 1 if pauli == "X" else 2 if pauli == "Z" else 3
    return row


CODES = [
    ("rotated_d3", lambda: RotatedSurfaceCode(distance=3), True),
    ("rotated_d5", lambda: RotatedSurfaceCode(distance=5), False),
    ("toric_l3", lambda: ToricCode2D(size=3), True),
    ("toric_l5", lambda: ToricCode2D(size=5), False),
]


@pytest.mark.parametrize(
    "factory,has_weight_le_2_failures",
    [(factory, flag) for _label, factory, flag in CODES],
    ids=[label for label, _factory, _flag in CODES],
)
def test_css_exhaustive_weight_le_2(factory, has_weight_le_2_failures):
    code = factory()
    x_checks, z_checks = code.stabilizers()
    n = code.n_data
    x_masks, z_masks = _enumerate_pauli_patterns(n)
    n_patterns = x_masks.shape[0]
    assert n_patterns == 1 + 3 * n + 9 * n * (n - 1) // 2
    assert z_masks.shape[0] == n_patterns

    zcols = _column_masks(z_checks, n)
    xcols = _column_masks(x_checks, n)
    # syndrome_x detects Z errors (z_masks); syndrome_z detects X errors.
    sx = _expand_syndromes(
        _syndrome_masks(xcols, z_masks, n), len(x_checks)
    )
    sz = _expand_syndromes(
        _syndrome_masks(zcols, x_masks, n), len(z_checks)
    )

    dec = CSSDecoder(x_checks, z_checks, n_data=n)
    dense = dec.decode_batch_dense(sx, sz)
    assert dense.shape == (n_patterns, n)
    assert dense.dtype == np.uint8
    assert int(dense.max()) <= 3

    info = dec.last_info
    assert info["decoder"] == "css"
    assert info["engine"] == "css-batch-dense"
    assert info["backend"] == "rust"
    assert info["batch_size"] == n_patterns
    assert info["native_decoded"] == n_patterns
    assert info["fallback_used"] is False
    assert info["syndrome_valid"] is True
    for key in ("x_error_sector", "z_error_sector"):
        sector = info[key]
        assert sector["engine"] == "native-graph-batch-dense"
        assert sector["backend"] == "rust"
        assert sector.get("fallback_used", False) is False

    corr_x = _pack_bit_columns(dense & 1, n)
    corr_z = _pack_bit_columns((dense >> 1) & 1, n)

    # 100% syndrome validity on both sectors.
    hx = _check_matrix(x_checks, n)
    hz = _check_matrix(z_checks, n)
    got_z = (_unpack_bit_columns(corr_x, n).astype(np.int32) @ hz.T) & 1
    got_x = (_unpack_bit_columns(corr_z, n).astype(np.int32) @ hx.T) & 1
    assert np.array_equal(got_z, sz)
    assert np.array_equal(got_x, sx)

    # Residual classes compared against the stabilizer spans.
    x_basis = _basis(_row_masks(x_checks))
    z_basis = _basis(_row_masks(z_checks))
    true_x = x_masks.tolist()
    true_z = z_masks.tolist()
    actual_x_fail = np.array(
        [
            not _in_span(x_basis, int(tx) ^ int(cx))
            for tx, cx in zip(true_x, corr_x.tolist())
        ],
        dtype=bool,
    )
    actual_z_fail = np.array(
        [
            not _in_span(z_basis, int(tz) ^ int(cz))
            for tz, cz in zip(true_z, corr_z.tolist())
        ],
        dtype=bool,
    )

    exp_x, amb_x = _min_weight_expectation(
        z_checks, x_checks, x_masks, n
    )
    exp_z, amb_z = _min_weight_expectation(
        x_checks, z_checks, z_masks, n
    )
    assert not amb_x.any()
    assert not amb_z.any()
    assert np.array_equal(actual_x_fail, exp_x)
    assert np.array_equal(actual_z_fail, exp_z)
    actual_fail = actual_x_fail | actual_z_fail
    expected_fail = exp_x | exp_z
    assert np.array_equal(actual_fail, expected_fail)
    if has_weight_le_2_failures:
        assert int(actual_x_fail.sum()) > 0
        assert int(actual_z_fail.sum()) > 0
        assert int(actual_fail.sum()) > 0
    else:
        assert int(actual_fail.sum()) == 0

    # Spot-check single-shot decode_with_info against the dense batch.
    sample = sorted(
        set(range(0, min(n_patterns, 2 * n + 1))) | set(range(0, n_patterns, 97))
    )
    for i in sample:
        corr, sinfo = dec.decode_with_info(sx[i], sz[i])
        assert sinfo["decoder"] == "css"
        assert sinfo["engine"] == "css-sectors"
        assert sinfo["backend"] == "rust"
        assert sinfo["syndrome_valid"] is True
        assert sinfo["fallback_used"] is False
        assert sinfo["weight"] == len(corr)
        assert sinfo["x_error_sector"]["engine"] == "native-graph-mwpm"
        assert sinfo["z_error_sector"]["engine"] == "native-graph-mwpm"
        assert sinfo["x_error_sector"].get("fallback_used", False) is False
        assert sinfo["z_error_sector"].get("fallback_used", False) is False
        assert np.array_equal(
            _dense_row_from_correction(corr, n), dense[i]
        )
        cx, cz = _correction_masks_from_correction(corr)
        assert cx == int(corr_x[i])
        assert cz == int(corr_z[i])


def test_css_sectors_are_independent_and_merge_into_y():
    for code in (RotatedSurfaceCode(distance=3), ToricCode2D(size=3)):
        x_checks, z_checks = code.stabilizers()
        n = code.n_data
        zcols = _column_masks(z_checks, n)
        xcols = _column_masks(x_checks, n)
        dec = CSSDecoder(x_checks, z_checks, n_data=n)
        nz = len(z_checks)
        nx = len(x_checks)
        for q in range(n):
            z_syn = [(zcols[q] >> a) & 1 for a in range(nz)]
            x_syn = [(xcols[q] >> a) & 1 for a in range(nx)]

            x_only, info_x = dec.decode_with_info(None, z_syn)
            assert x_only, (q, "single X error must be corrected")
            assert all(pauli == "X" for _qq, pauli in x_only)
            assert info_x["syndrome_valid"] is True
            assert info_x["fallback_used"] is False
            assert "erasures_x" not in info_x

            z_only, info_z = dec.decode_with_info(x_syn, None)
            assert z_only, (q, "single Z error must be corrected")
            assert all(pauli == "Z" for _qq, pauli in z_only)
            assert info_z["syndrome_valid"] is True
            assert info_z["fallback_used"] is False

            combined, info_y = dec.decode_with_info(x_syn, z_syn)
            assert info_y["syndrome_valid"] is True
            assert info_y["fallback_used"] is False
            assert info_y["x_error_sector"]["weight"] == len(x_only)
            assert info_y["z_error_sector"]["weight"] == len(z_only)
            seen = set()
            for qq, pauli in combined:
                assert qq not in seen
                seen.add(qq)
                assert pauli in ("X", "Z", "Y")
            cx, cz = _correction_masks_from_correction(combined)
            ox, _ = _correction_masks_from_correction(x_only)
            _, oz = _correction_masks_from_correction(z_only)
            assert cx == ox
            assert cz == oz
            overlap = ox & oz
            for qq, pauli in combined:
                if (overlap >> qq) & 1:
                    assert pauli == "Y"
                elif (ox >> qq) & 1:
                    assert pauli == "X"
                else:
                    assert pauli == "Z"
            assert info_y["weight"] == len(combined)


def test_css_single_shot_y_errors_are_syndrome_valid():
    for code in (RotatedSurfaceCode(distance=3), ToricCode2D(size=3)):
        x_checks, z_checks = code.stabilizers()
        n = code.n_data
        zcols = _column_masks(z_checks, n)
        xcols = _column_masks(x_checks, n)
        x_basis = _basis(_row_masks(x_checks))
        z_basis = _basis(_row_masks(z_checks))
        dec = CSSDecoder(x_checks, z_checks, n_data=n)
        for q in range(n):
            x_syn = [(xcols[q] >> a) & 1 for a in range(len(x_checks))]
            z_syn = [(zcols[q] >> a) & 1 for a in range(len(z_checks))]
            corr, info = dec.decode_with_info(x_syn, z_syn)
            assert info["syndrome_valid"] is True
            assert info["fallback_used"] is False
            assert info["weight"] == len(corr)
            cx, cz = _correction_masks_from_correction(corr)
            rx = (1 << q) ^ cx
            rz = (1 << q) ^ cz
            assert _in_span(x_basis, rx), (q, corr)
            assert _in_span(z_basis, rz), (q, corr)


def test_css_input_validation_and_empty_batches():
    with pytest.raises(ValueError):
        CSSDecoder([], [], n_data=None)
    with pytest.raises(ValueError):
        CSSDecoder([[0, -1]], [[0, 1]], n_data=2)
    with pytest.raises(ValueError):
        CSSDecoder([[0, 1]], [[0, 1]], n_data=1)
    with pytest.raises(ValueError):
        CSSDecoder([[0, 1]], [[0, 1]], n_data=2, weights_x=[1.0])
    with pytest.raises(ValueError):
        CSSDecoder([[0, 1]], [[0, 1]], n_data=2, weights_z=[1.0, -1.0])

    code = RotatedSurfaceCode(distance=3)
    x_checks, z_checks = code.stabilizers()
    n = code.n_data
    nx = len(x_checks)
    nz = len(z_checks)
    dec = CSSDecoder(x_checks, z_checks, n_data=n)
    with pytest.raises(ValueError):
        dec.decode([0, 1], [0, 0, 0, 0])
    with pytest.raises(ValueError):
        dec.decode([0, 0, 0, 0], [0, 1])
    with pytest.raises(ValueError):
        dec.decode_batch_dense(None, None)
    with pytest.raises(ValueError):
        dec.decode_batch_dense(
            np.zeros((2, nx), dtype=np.uint8),
            np.zeros((3, nz), dtype=np.uint8),
        )
    with pytest.raises(ValueError):
        dec.decode_batch_dense(
            np.zeros((2, nx + 1), dtype=np.uint8),
            np.zeros((2, nz), dtype=np.uint8),
        )

    empty = dec.decode_batch_dense(
        np.zeros((0, nx), dtype=np.uint8),
        np.zeros((0, nz), dtype=np.uint8),
    )
    assert empty.shape == (0, n)
    assert dec.last_info["engine"] == "css-batch-dense"
    assert dec.last_info["batch_size"] == 0
    assert dec.last_info["native_decoded"] == 0
    assert dec.last_info["fallback_used"] is False

    # One-sector-only batches: X errors only produce X corrections (1),
    # Z errors only produce Z corrections (2).
    zcols = _column_masks(z_checks, n)
    xcols = _column_masks(x_checks, n)
    x_syns = np.zeros((n, nx), dtype=np.uint8)
    z_syns = np.zeros((n, nz), dtype=np.uint8)
    for q in range(n):
        for a in range(nx):
            x_syns[q, a] = (xcols[q] >> a) & 1
        for a in range(nz):
            z_syns[q, a] = (zcols[q] >> a) & 1
    only_x = dec.decode_batch_dense(None, z_syns)
    assert only_x.shape == (n, n)
    assert set(np.unique(only_x).tolist()) <= {0, 1}
    # Syndrome-valid weight-1 X corrections (a boundary weight-2 stabilizer can
    # make two qubits share a column, so allow any single-qubit representative).
    hz = _check_matrix(z_checks, n)
    assert np.all(only_x.sum(axis=1) == 1)
    assert np.array_equal((only_x.astype(np.int32) @ hz.T) & 1, z_syns)
    only_z = dec.decode_batch_dense(x_syns, None)
    assert only_z.shape == (n, n)
    assert set(np.unique(only_z).tolist()) <= {0, 2}
    hx = _check_matrix(x_checks, n)
    assert np.all((only_z >> 1).sum(axis=1) == 1)
    assert np.array_equal((((only_z >> 1).astype(np.int32)) @ hx.T) & 1, x_syns)

    # Union-Find sector decoders are accepted too.
    uf = CSSDecoder(x_checks, z_checks, n_data=n, decoder_cls=UnionFindDecoder)
    dense = uf.decode_batch_dense(x_syns, z_syns)
    assert dense.shape == (n, n)
    assert set(np.unique(dense).tolist()) <= {0, 1, 2, 3}
    assert uf.last_info["fallback_used"] is False
    assert uf.last_info["x_error_sector"]["engine"] == "native-graph-batch-dense"
    assert uf.last_info["z_error_sector"]["engine"] == "native-graph-batch-dense"


def test_css_weights_and_erasures():
    code = RotatedSurfaceCode(distance=3)
    x_checks, z_checks = code.stabilizers()
    n = code.n_data
    nx = len(x_checks)
    nz = len(z_checks)
    zcols = _column_masks(z_checks, n)
    xcols = _column_masks(x_checks, n)
    weights = [0.5 + 0.1 * q for q in range(n)]
    dec = CSSDecoder(
        x_checks, z_checks, n_data=n, weights_x=weights, weights_z=weights
    )
    x_syn = [(xcols[0] >> a) & 1 for a in range(nx)]
    z_syn = [(zcols[0] >> a) & 1 for a in range(nz)]
    corr, info = dec.decode_with_info(x_syn, z_syn)
    assert info["weighted"] is True
    assert info["x_error_sector"]["weighted"] is True
    assert info["z_error_sector"]["weighted"] is True
    assert info["syndrome_valid"] is True
    assert info["fallback_used"] is False
    assert corr

    # Erasures: errors on erased qubits must be repaired successfully when the
    # erased set is smaller than the code distance.
    plain = CSSDecoder(x_checks, z_checks, n_data=n)
    x_basis = _basis(_row_masks(x_checks))
    z_basis = _basis(_row_masks(z_checks))
    erased_x = [0, 1]
    erased_z = [3, 4]
    x_masks = [0, 1, 2, 3]
    z_masks = [0, 8, 16, 24]
    sx = np.zeros((4, nx), dtype=np.uint8)
    sz = np.zeros((4, nz), dtype=np.uint8)
    for i, xtrue in enumerate(x_masks):
        for a in range(nz):
            sz[i, a] = (
                sum((xtrue >> q) & 1 for q in range(n) if (zcols[q] >> a) & 1)
                & 1
            )
    for i, ztrue in enumerate(z_masks):
        for a in range(nx):
            sx[i, a] = (
                sum((ztrue >> q) & 1 for q in range(n) if (xcols[q] >> a) & 1)
                & 1
            )
    dense = plain.decode_batch_dense(
        sx, sz, erasures_x=erased_x, erasures_z=erased_z
    )
    assert dense.shape == (4, n)
    assert plain.last_info["engine"] == "css-batch-dense"
    assert plain.last_info["fallback_used"] is False
    for i in range(4):
        corr, info = plain.decode_with_info(
            sx[i], sz[i], erasures_x=erased_x, erasures_z=erased_z
        )
        assert info["erasures_x"] == 2
        assert info["erasures_z"] == 2
        cx, cz = _correction_masks_from_correction(corr)
        rx = x_masks[i] ^ cx
        rz = z_masks[i] ^ cz
        assert _in_span(x_basis, rx), (i, corr)
        assert _in_span(z_basis, rz), (i, corr)
        assert np.array_equal(_dense_row_from_correction(corr, n), dense[i])
