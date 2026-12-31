"""Weighted matching (T-A1) and known-location erasure (T-A6) tests."""

import numpy as np
import pytest

pytestmark = pytest.mark.domain

qec = pytest.importorskip("superfermion.qec", reason="qec module unavailable")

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


def _mask_to_vector(mask, n_bits):
    return [(mask >> i) & 1 for i in range(n_bits)]


def _correction_mask(correction):
    mask = 0
    for q, _pauli in correction:
        mask ^= 1 << q
    return mask


def _cost_of_mask(mask, weights):
    return float(sum(weights[q] for q in range(len(weights)) if (mask >> q) & 1))


def _parity(mask, support_mask):
    return bin(mask & support_mask).count("1") & 1


def test_weighted_validation_rejects_bad_inputs():
    with pytest.raises(ValueError, match="length"):
        MWPMDecoder(4, [[0, 1], [1, 2], [2, 3]], weights=[1.0, 2.0])
    with pytest.raises(ValueError, match="non-negative"):
        MWPMDecoder(4, [[0, 1]], weights=[1.0, -1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="finite"):
        MWPMDecoder(4, [[0, 1]], weights=[1.0, float("nan"), 1.0, 1.0])
    with pytest.raises(ValueError, match="finite"):
        MWPMDecoder(4, [[0, 1]], weights=[1.0, float("inf"), 1.0, 1.0])
    with pytest.raises(ValueError, match="erasure index"):
        dec = MWPMDecoder(4, [[0, 1], [1, 2], [2, 3]])
        dec.decode([1, 0, 0], erasures=[4])
    with pytest.raises(ValueError, match="erasure index"):
        dec = UnionFindDecoder(4, [[0, 1], [1, 2], [2, 3]])
        dec.decode([1, 0, 0], erasures=[-1])


def test_weighted_edges_change_repetition_choice():
    n = 4
    syndrome_map = [[0, 1], [1, 2], [2, 3]]
    uniform = MWPMDecoder(n, syndrome_map)
    # Syndrome of a single error on qubit 1.
    syndrome = [1, 1, 0]
    assert uniform.decode(syndrome) == [(1, "X")]

    weights = [0.1, 5.0, 0.1, 0.1]
    weighted = MWPMDecoder(n, syndrome_map, weights=weights)
    corr, info = weighted.decode_with_info(syndrome)
    assert corr == [(0, "X"), (2, "X"), (3, "X")]
    assert info["weighted"] is True
    assert info["engine"] == "native-graph-mwpm"
    assert info["syndrome_valid"] is True
    assert info["fallback_used"] is False
    assert _cost_of_mask(_correction_mask(corr), weights) == pytest.approx(0.3)


def test_weighted_for_repetition_constructor_keeps_weights():
    weights = [0.4, 1.0, 0.7, 2.0, 0.3]
    dec = MWPMDecoder.for_repetition(5, weights=weights)
    assert dec.weights is not None
    assert np.allclose(dec.weights, weights)
    corr, info = dec.decode_with_info([1, 1, 0, 0])
    assert info["weighted"] is True
    assert info["syndrome_valid"] is True
    corr_mask = _correction_mask(corr)
    recomputed = [0, 0, 0, 0]
    for a in range(4):
        bit = ((corr_mask >> a) & 1) ^ ((corr_mask >> (a + 1)) & 1)
        recomputed[a] = bit
    assert recomputed == [1, 1, 0, 0]


def test_weighted_bruteforce_repetition_all_syndromes():
    n = 6
    weights = np.random.default_rng(7).uniform(0.2, 1.8, size=n)
    syndrome_map = [[k, k + 1] for k in range(n - 1)]
    cols = _column_masks(syndrome_map, n)
    dec = MWPMDecoder(n, syndrome_map, weights=weights)

    size = 1 << n
    syns = [0] * size
    costs = [0.0] * size
    for mask in range(1, size):
        q = (mask & -mask).bit_length() - 1
        prev = mask ^ (1 << q)
        syns[mask] = syns[prev] ^ cols[q]
        costs[mask] = costs[prev] + weights[q]

    brute_cost = {}
    brute_corr = {}
    for mask in range(size):
        s = syns[mask]
        if s not in brute_cost or costs[mask] < brute_cost[s] - 1e-12:
            brute_cost[s] = costs[mask]
            brute_corr[s] = mask
        elif abs(costs[mask] - brute_cost[s]) <= 1e-12:
            # Genuine tie: both minimum-weight representatives must agree on
            # the residual logical class (the only kernel vector is all-ones).
            assert brute_corr[s] == mask, "unexpected weighted tie"

    failures = set()
    expected_failures = set()
    all_ones = (1 << n) - 1
    for true_mask in range(size):
        syndrome = _mask_to_vector(syns[true_mask], n - 1)
        corr, info = dec.decode_with_info(syndrome)
        assert info["syndrome_valid"] is True
        assert info["fallback_used"] is False
        assert info["weighted"] is True
        corr_mask = _correction_mask(corr)
        assert _cost_of_mask(corr_mask, weights) == pytest.approx(
            brute_cost[syns[true_mask]], abs=1e-4
        )
        residual = true_mask ^ corr_mask
        if residual:
            # Residual is in ker(H) = {0, all-ones}; any nonempty residual is
            # the logical coset.
            assert residual == all_ones
            failures.add(true_mask)
        expected_residual = true_mask ^ brute_corr[syns[true_mask]]
        if expected_residual:
            expected_failures.add(true_mask)
    assert failures == expected_failures
    assert len(failures) > 0


def test_weighted_bruteforce_rotated_d3_failure_set():
    code = RotatedSurfaceCode(distance=3)
    x_checks, z_checks = code.stabilizers()
    _x_logicals, z_logicals = code.logical_operators()
    n = code.n_data
    zcols = _column_masks(z_checks, n)
    z_logical_mask = sum(1 << q for q in z_logicals[0])
    weights = np.random.default_rng(20261225).uniform(0.2, 1.8, size=n)
    dec = MWPMDecoder(n, z_checks, weights=weights)

    size = 1 << n
    costs = np.zeros(1, dtype=np.float64)
    syns = np.zeros(1, dtype=np.uint64)
    log_parity = np.zeros(1, dtype=np.uint8)
    for q in range(n):
        flip = 1 if (z_logical_mask >> q) & 1 else 0
        costs = np.concatenate([costs, costs + weights[q]])
        syns = np.concatenate([syns, syns ^ np.uint64(zcols[q])])
        log_parity = np.concatenate(
            [log_parity, log_parity ^ np.uint8(flip)]
        )

    by_syndrome = {}
    for mask in range(size):
        by_syndrome.setdefault(int(syns[mask]), []).append(mask)
    brute_cost = {}
    brute_corr_parity = {}
    for syndrome_mask, masks in by_syndrome.items():
        min_cost = min(costs[m] for m in masks)
        winners = [
            m for m in masks if abs(costs[m] - min_cost) <= 1e-12
        ]
        assert len(winners) == 1, "randomized weights produced a tie"
        brute_cost[syndrome_mask] = float(min_cost)
        brute_corr_parity[syndrome_mask] = int(log_parity[winners[0]])

    actual_failures = set()
    expected_failures = set()
    n_checks = len(z_checks)
    for true_mask in range(size):
        syndrome_mask = int(syns[true_mask])
        syndrome = _mask_to_vector(syndrome_mask, n_checks)
        corr, info = dec.decode_with_info(syndrome)
        assert info["weighted"] is True
        assert info["engine"] == "native-graph-mwpm"
        assert info["syndrome_valid"] is True
        assert info["fallback_used"] is False
        corr_mask = _correction_mask(corr)
        assert _cost_of_mask(corr_mask, weights) == pytest.approx(
            brute_cost[syndrome_mask], abs=1e-4
        )
        residual = true_mask ^ corr_mask
        actual_fail = _parity(residual, z_logical_mask)
        expected_fail = (
            int(log_parity[true_mask]) ^ brute_corr_parity[syndrome_mask]
        )
        assert actual_fail == expected_fail
        if actual_fail:
            actual_failures.add(true_mask)
        if expected_fail:
            expected_failures.add(true_mask)
    assert actual_failures == expected_failures
    assert len(actual_failures) > 0


def test_weighted_bruteforce_toric_l3_failure_set():
    code = ToricCode2D(size=3)
    x_checks, z_checks = code.stabilizers()
    _x_logicals, z_logicals = code.logical_operators()
    n = code.n_data
    nz = len(z_checks)
    zcols = _column_masks(z_checks, n)
    z_logical_masks = [sum(1 << q for q in loop) for loop in z_logicals]
    weights = np.random.default_rng(31415).uniform(0.2, 1.8, size=n)
    dec = MWPMDecoder(n, z_checks, weights=weights)

    size = 1 << n
    costs = np.zeros(1, dtype=np.float64)
    syns = np.zeros(1, dtype=np.uint32)
    log0 = np.zeros(1, dtype=np.uint8)
    log1 = np.zeros(1, dtype=np.uint8)
    for q in range(n):
        f0 = 1 if (z_logical_masks[0] >> q) & 1 else 0
        f1 = 1 if (z_logical_masks[1] >> q) & 1 else 0
        costs = np.concatenate([costs, costs + weights[q]])
        syns = np.concatenate([syns, syns ^ np.uint32(zcols[q])])
        log0 = np.concatenate([log0, log0 ^ np.uint8(f0)])
        log1 = np.concatenate([log1, log1 ^ np.uint8(f1)])

    order = np.lexsort((costs, syns))
    sorted_syn = syns[order]
    sorted_cost = costs[order]
    first = np.empty(size, dtype=bool)
    first[0] = True
    first[1:] = sorted_syn[1:] != sorted_syn[:-1]
    # Randomized weights must not create an exact tie inside one syndrome.
    same_syn = sorted_syn[1:] == sorted_syn[:-1]
    if np.any(same_syn):
        diffs = sorted_cost[1:] - sorted_cost[:-1]
        assert not np.any(same_syn & (diffs <= 1e-12))
    best_masks = order[first]
    best_syns = syns[best_masks]
    brute_cost = {
        int(s): float(costs[m])
        for s, m in zip(best_syns, best_masks)
    }
    brute_class = {
        int(s): (int(log0[m]), int(log1[m]))
        for s, m in zip(best_syns, best_masks)
    }

    patterns = [0]
    patterns.extend(1 << q for q in range(n))
    patterns.extend(
        (1 << a) | (1 << b)
        for a in range(n)
        for b in range(a + 1, n)
    )
    assert len(patterns) == 172

    actual_failures = set()
    expected_failures = set()
    for true_mask in patterns:
        syndrome_mask = int(syns[true_mask])
        syndrome = _mask_to_vector(syndrome_mask, nz)
        corr, info = dec.decode_with_info(syndrome)
        assert info["weighted"] is True
        assert info["syndrome_valid"] is True
        assert info["fallback_used"] is False
        corr_mask = _correction_mask(corr)
        assert _cost_of_mask(corr_mask, weights) == pytest.approx(
            brute_cost[syndrome_mask], abs=1e-4
        )
        residual = true_mask ^ corr_mask
        residual_class = (
            _parity(residual, z_logical_masks[0]),
            _parity(residual, z_logical_masks[1]),
        )
        expected_class = (
            int(log0[true_mask]) ^ brute_class[syndrome_mask][0],
            int(log1[true_mask]) ^ brute_class[syndrome_mask][1],
        )
        assert residual_class == expected_class
        if residual_class != (0, 0):
            actual_failures.add(true_mask)
        if expected_class != (0, 0):
            expected_failures.add(true_mask)
    assert actual_failures == expected_failures
    assert len(actual_failures) > 0


@pytest.mark.parametrize("decoder_cls", [MWPMDecoder, UnionFindDecoder])
def test_erasure_small_toric_sets_are_always_corrected(decoder_cls):
    size = 3
    code = ToricCode2D(size=size)
    x_checks, z_checks = code.stabilizers()
    n = code.n_data
    nz = len(z_checks)
    zcols = _column_masks(z_checks, n)
    x_basis = _basis(_row_masks(x_checks))
    dec = decoder_cls(n, z_checks)

    erasure_sets = [(q,) for q in range(n)]
    erasure_sets.extend(
        (a, b) for a in range(n) for b in range(a + 1, n)
    )
    assert len(erasure_sets) == 171
    decoded = 0
    for erasures in erasure_sets:
        syndromes = []
        true_masks = []
        for bits in range(1 << len(erasures)):
            error_qubits = [
                erasures[i]
                for i in range(len(erasures))
                if (bits >> i) & 1
            ]
            syn_mask = 0
            true_mask = 0
            for q in error_qubits:
                syn_mask ^= zcols[q]
                true_mask |= 1 << q
            syndromes.append(_mask_to_vector(syn_mask, nz))
            true_masks.append(true_mask)
        syndromes = np.asarray(syndromes, dtype=np.uint8)
        dense = dec.decode_batch_dense(syndromes, erasures=list(erasures))
        assert dec.last_info["engine"] == "native-graph-batch-dense"
        assert dec.last_info["native_decoded"] == len(syndromes)
        assert dec.last_info["erasures"] == len(syndromes) * len(erasures)
        assert dense.shape == (len(syndromes), n)
        for row, true_mask in zip(dense, true_masks):
            corr_mask = 0
            for q in np.nonzero(row)[0]:
                corr_mask |= 1 << int(q)
            residual = true_mask ^ corr_mask
            assert _in_span(x_basis, residual), (
                decoder_cls.__name__,
                erasures,
                true_mask,
                corr_mask,
            )
            # Correction must reproduce the syndrome as well.
            syn_check = 0
            for q in range(n):
                if (corr_mask >> q) & 1:
                    syn_check ^= zcols[q]
            expected_syn = 0
            for q in range(n):
                if (true_mask >> q) & 1:
                    expected_syn ^= zcols[q]
            assert syn_check == expected_syn
            decoded += 1
    assert decoded == 18 * 2 + 153 * 4


@pytest.mark.parametrize("decoder_cls", [MWPMDecoder, UnionFindDecoder])
def test_erasure_logical_loop_success_matches_theory(decoder_cls):
    size = 3
    code = ToricCode2D(size=size)
    x_checks, z_checks = code.stabilizers()
    x_logicals, _ = code.logical_operators()
    n = code.n_data
    nz = len(z_checks)
    zcols = _column_masks(z_checks, n)
    x_basis = _basis(_row_masks(x_checks))
    dec = decoder_cls(n, z_checks)

    for loop in x_logicals:
        assert len(loop) == size
        syndromes = []
        true_masks = []
        for bits in range(1 << size):
            syn_mask = 0
            true_mask = 0
            for i, q in enumerate(loop):
                if (bits >> i) & 1:
                    syn_mask ^= zcols[q]
                    true_mask |= 1 << q
            syndromes.append(_mask_to_vector(syn_mask, nz))
            true_masks.append(true_mask)
        dense = dec.decode_batch_dense(
            np.asarray(syndromes, dtype=np.uint8), erasures=list(loop)
        )
        assert dec.last_info["engine"] == "native-graph-batch-dense"
        assert dec.last_info["native_decoded"] == len(syndromes)
        assert dec.last_info["erasures"] == len(syndromes) * size
        successes = 0
        for row, true_mask in zip(dense, true_masks):
            corr_mask = 0
            for q in np.nonzero(row)[0]:
                corr_mask |= 1 << int(q)
            residual = true_mask ^ corr_mask
            if _in_span(x_basis, residual):
                successes += 1
        # Errors differ by a non-contractible logical loop: half of the 2^L
        # patterns land in each coset and any syndrome-only decoder succeeds
        # on exactly one member of each pair.
        assert successes == (1 << (size - 1))


@pytest.mark.parametrize("decoder_cls", [MWPMDecoder, UnionFindDecoder])
def test_erasure_below_distance_on_rotated_d5(decoder_cls):
    code = RotatedSurfaceCode(distance=5)
    x_checks, z_checks = code.stabilizers()
    n = code.n_data
    nz = len(z_checks)
    zcols = _column_masks(z_checks, n)
    x_basis = _basis(_row_masks(x_checks))
    dec = decoder_cls(n, z_checks)
    erasures = [0, 4, 9, 17]  # weight 4 < distance 5
    syndromes = []
    true_masks = []
    for bits in range(1 << len(erasures)):
        syn_mask = 0
        true_mask = 0
        for i, q in enumerate(erasures):
            if (bits >> i) & 1:
                syn_mask ^= zcols[q]
                true_mask |= 1 << q
        syndromes.append(_mask_to_vector(syn_mask, nz))
        true_masks.append(true_mask)
    dense = dec.decode_batch_dense(
        np.asarray(syndromes, dtype=np.uint8), erasures=erasures
    )
    assert dec.last_info["engine"] == "native-graph-batch-dense"
    assert dec.last_info["native_decoded"] == len(syndromes)
    assert dec.last_info["erasures"] == len(syndromes) * len(erasures)
    for row, true_mask in zip(dense, true_masks):
        corr_mask = 0
        for q in np.nonzero(row)[0]:
            corr_mask |= 1 << int(q)
        residual = true_mask ^ corr_mask
        assert _in_span(x_basis, residual)


@pytest.mark.parametrize("decoder_cls", [MWPMDecoder, UnionFindDecoder])
def test_erasure_mask_matches_single_shot_decode(decoder_cls):
    code = ToricCode2D(size=3)
    _x_checks, z_checks = code.stabilizers()
    n = code.n_data
    zcols = _column_masks(z_checks, n)
    dec = decoder_cls(n, z_checks)

    erasures = [0, 1, 2]
    qubits = [0, 1, 3, 4]
    syndromes = []
    for q in qubits:
        syndromes.append(_mask_to_vector(zcols[q], len(z_checks)))
    dense = dec.decode_batch_dense(
        np.asarray(syndromes, dtype=np.uint8), erasures=erasures
    )
    assert dec.last_info["engine"] == "native-graph-batch-dense"
    assert dec.last_info["native_decoded"] == 4
    for row, syndrome in zip(dense, syndromes):
        corr, info = dec.decode_with_info(syndrome, erasures=erasures)
        assert info["syndrome_valid"] is True
        assert info["erasures"] == len(erasures)
        corr_mask = _correction_mask(corr)
        row_mask = 0
        for q in np.nonzero(row)[0]:
            row_mask |= 1 << int(q)
        assert corr_mask == row_mask
    # Per-shot erasure lists are accepted too.
    per_shot = [[0], [0, 1], [1, 2], [0, 1, 2]]
    dense2 = dec.decode_batch_dense(
        np.asarray(syndromes, dtype=np.uint8), erasures=per_shot
    )
    assert dense2.shape == (4, n)
    assert dec.last_info["native_decoded"] == 4
    assert dec.last_info["erasures"] == sum(len(e) for e in per_shot)


@pytest.mark.parametrize(
    "decoder_cls,weighted",
    [(MWPMDecoder, False), (MWPMDecoder, True), (UnionFindDecoder, False)],
)
def test_per_shot_erasure_dense_native_matches_single_shot(
    decoder_cls, weighted
):
    code = ToricCode2D(size=3)
    _x_checks, z_checks = code.stabilizers()
    n = code.n_data
    nz = len(z_checks)
    rng = np.random.default_rng(20261226)
    shots = 48
    errs = (rng.random((shots, n)) < 0.08).astype(np.uint8)
    syndromes = np.zeros((shots, nz), dtype=np.uint8)
    for row, check in enumerate(z_checks):
        syndromes[:, row] = np.bitwise_xor.reduce(errs[:, check], axis=1)
    per_shot = []
    for k in range(shots):
        if k % 5 == 0:
            per_shot.append([])
            continue
        size = 1 + (k % 4)
        qs = [int(q) for q in rng.integers(0, n, size=size)]
        if k % 2 == 0 and len(qs) > 1:
            qs = list(reversed(qs))
        if k % 3 == 0:
            qs.append(qs[0])
        per_shot.append(qs)
    weights = None
    if weighted:
        weights = 0.2 + 1.6 * rng.random(n)
    if weights is None:
        dec = decoder_cls(n, z_checks)
    else:
        dec = decoder_cls(n, z_checks, weights=weights)

    dense = dec.decode_batch_dense(syndromes, erasures=per_shot)
    info = dict(dec.last_info)
    assert info["engine"] == "native-graph-batch-dense"
    assert info["backend"] == "rust"
    assert info["per_shot_erasures"] is True
    assert info["native_decoded"] == shots
    assert info["erasures"] == sum(len(set(m)) for m in per_shot)
    for k in range(shots):
        corr, single_info = dec.decode_with_info(
            syndromes[k], erasures=per_shot[k]
        )
        assert single_info["syndrome_valid"] is True
        row = np.zeros(n, dtype=np.uint8)
        for q, _pauli in corr:
            row[int(q)] ^= 1
        assert np.array_equal(dense[k], row), k


def test_single_shot_erasure_repeat_and_cache_isolation():
    code_a = ToricCode2D(size=3)
    _xa, za = code_a.stabilizers()
    code_b = RotatedSurfaceCode(distance=3)
    _xb, zb = code_b.stabilizers()
    rng = np.random.default_rng(20261227)
    errs = (rng.random(code_a.n_data) < 0.1).astype(np.uint8)
    syn_a = [int(np.bitwise_xor.reduce(errs[check])) for check in za]
    errs_b = (rng.random(code_b.n_data) < 0.1).astype(np.uint8)
    syn_b = [int(np.bitwise_xor.reduce(errs_b[check])) for check in zb]
    dec_a = MWPMDecoder(code_a.n_data, za, weights=0.3 + rng.random(code_a.n_data))
    dec_b = MWPMDecoder(code_b.n_data, zb, weights=0.3 + rng.random(code_b.n_data))
    mask = [0, 1, 2]

    first_a = dec_a.decode_with_info(syn_a, erasures=mask)[0]
    warm_a = dec_a.decode_with_info(syn_a, erasures=mask)[0]
    cached_a = dec_a.decode_with_info(
        syn_a, erasures=list(reversed(mask)) + [mask[0]]
    )[0]
    switch_b = dec_b.decode_with_info(syn_b, erasures=mask)[0]
    warm_b = dec_b.decode_with_info(syn_b, erasures=mask)[0]
    cached_b = dec_b.decode_with_info(syn_b, erasures=mask)[0]
    back_to_a = dec_a.decode_with_info(syn_a, erasures=mask)[0]
    assert first_a == warm_a == cached_a == back_to_a
    assert switch_b == warm_b == cached_b
    assert dec_b.decode(syn_b, erasures=mask) == switch_b


@pytest.mark.parametrize("decoder_cls", [MWPMDecoder, UnionFindDecoder])
def test_decode_batch_list_routes_per_shot_erasures_through_native(
    decoder_cls,
):
    code = ToricCode2D(size=3)
    _x_checks, z_checks = code.stabilizers()
    n = code.n_data
    zcols = _column_masks(z_checks, n)
    dec = decoder_cls(n, z_checks)
    qubits = [0, 3, 7, 11]
    syndromes = [
        _mask_to_vector(zcols[q], len(z_checks)) for q in qubits
    ]
    per_shot = [[0], [0, 1], [], [1, 2, 3]]
    batch = dec.decode_batch(syndromes, erasures=per_shot)
    info = dict(dec.last_info)
    assert info["engine"] == "native-graph-batch-dense"
    assert info["backend"] == "rust"
    assert info["per_shot_erasures"] is True
    assert info["sparse_output"] is True
    assert info["native_decoded"] == len(syndromes)
    assert info["erasures"] == sum(len(set(m)) for m in per_shot)
    for k, syndrome in enumerate(syndromes):
        assert batch[k] == dec.decode(syndrome, erasures=per_shot[k])


def test_per_shot_erasure_dense_rejects_out_of_range():
    code = ToricCode2D(size=3)
    _x_checks, z_checks = code.stabilizers()
    n = code.n_data
    dec = MWPMDecoder(n, z_checks)
    syn = np.zeros((2, len(z_checks)), dtype=np.uint8)
    with pytest.raises(ValueError, match="erasure index"):
        dec.decode_batch_dense(syn, erasures=[[0], [n]])
