"""FastVQC exact XXZ structure-exploiting solver tests."""

import math

import numpy as np
import pytest

import superfermion.fastvqc.connected as connected_module
import superfermion.fastvqc.support as support_module
from superfermion.fastvqc import (
    ChargeFlow,
    ConnectedDefectPlan,
    JointSparseWindow,
    LayerFactors,
    PlanningBudget,
    PlanningLimit,
    PreparedWindow,
    ReferenceZero,
    ReselectingSupport,
    SparseCellAdjoint,
    SupportAdjoint,
    WindowFlow,
    XXZCircuit,
    absorb_same_side,
    brickwork,
    bridge_activity,
    build_tape,
    candidate_history_count,
    chain_transport,
    charge_circuit_geometry,
    charge_weights,
    commit_unscaled,
    defect_patterns,
    dense_minor_circuit,
    dense_oracle,
    dense_record,
    extended_precision_bits,
    formal_exponential,
    gate_angles,
    high_precision_probability,
    kernels,
    loop_transport,
    polynomial_adjoint,
    polynomial_product,
    prepare_window,
    transport_parameters,
    ursell,
    window_inputs,
)

pytestmark = pytest.mark.domain


def _lookup(arr, charges):
    out = np.zeros(len(charges), dtype=arr.dtype)
    for idx, charge in enumerate(charges):
        if 0 <= charge < len(arr):
            out[idx] = arr[charge]
    return out


def _padded_oracle(circuit, angles, charges):
    return _lookup(dense_oracle(circuit, angles), charges)


def _padded_record(circuit, angles, charges):
    return _lookup(dense_record(circuit, angles), charges)


def _close(actual, expected, atol=2e-12, rtol=2e-10):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)


def _groupify(rng, bridge_count, group_count):
    assignment = list(range(group_count)) + [
        int(rng.integers(group_count)) for _ in range(bridge_count - group_count)
    ]
    rng.shuffle(assignment)
    groups = [[] for _ in range(group_count)]
    for bridge, group in enumerate(assignment):
        groups[group].append(bridge)
    return groups


def _structured_case(rng):
    """Feasible small circuit whose cells interact only through cut bridges."""
    bridges = int(rng.integers(2, 5))
    left_groups = _groupify(rng, bridges, int(rng.integers(1, min(bridges, 3) + 1)))
    right_groups = _groupify(rng, bridges, int(rng.integers(1, min(bridges, 3) + 1)))
    base = 2 * bridges
    meta = [("L", group) for group in left_groups] + [
        ("R", group) for group in right_groups
    ]
    extras = [int(rng.integers(2)) for _ in meta]
    while sum(extras) > max(0, 9 - base):
        extras[int(rng.integers(len(extras)))] = 0
    site = 0
    left_ports, right_ports = {}, {}
    left_cells, right_cells = [], []
    for side in ("L", "R"):
        for (cell_side, group), extra in zip(meta, extras):
            if cell_side != side:
                continue
            ports = [site + j for j in range(len(group))]
            for bridge, port in zip(group, ports):
                (left_ports if side == "L" else right_ports)[bridge] = port
            sites = list(ports)
            site += len(ports)
            if extra:
                sites.append(site)
                site += 1
            (left_cells if side == "L" else right_cells).append(tuple(sites))
    cut = sum(map(len, left_cells))
    cells = tuple(left_cells + right_cells)
    initial = 0
    for port in left_ports.values():
        initial |= 1 << port
    for cell in cells:
        for q in cell:
            if q not in left_ports.values() and q not in right_ports.values():
                initial |= int(rng.integers(2)) << q
    order = [int(b) for b in rng.permutation(bridges)]
    edges = [(left_ports[b], right_ports[b]) for b in order]
    for cell in cells:
        if len(cell) >= 2:
            for _ in range(int(rng.integers(0, 3))):
                i, j = sorted(rng.choice(len(cell), size=2, replace=False))
                edges.append((cell[int(i)], cell[int(j)]))
    circuit = XXZCircuit(site, cut, tuple(edges), initial)
    gates = len(circuit.edges)
    angles = np.column_stack(
        [
            rng.uniform(0.2, 1.3, gates) * rng.choice([-1, 1], gates),
            rng.uniform(-1.2, 1.2, gates),
        ]
    )
    deficit = int(rng.integers(0, min(4, 2 * bridges) + 1))
    return circuit, cells, deficit, angles


class TestCircuitAndKernels:
    def test_validation_and_fixtures(self):
        circuit = XXZCircuit(4, 2, ((3, 1), (0, 2)), 0b1010)
        assert circuit.edges == ((1, 3), (0, 2))
        assert circuit.bridges == (0, 1)
        assert circuit.initial_right == 1
        with pytest.raises(ValueError):
            XXZCircuit(1, 1, (), 0)
        with pytest.raises(ValueError):
            XXZCircuit(4, 0, ((0, 1),), 0)
        with pytest.raises(ValueError):
            XXZCircuit(4, 2, ((0, 1),), 1 << 4)
        with pytest.raises(ValueError):
            XXZCircuit(4, 2, ((0, 0),), 0)
        with pytest.raises(ValueError):
            brickwork(4, 1, "unknown")
        with pytest.raises(ValueError):
            loop_transport(0)
        with pytest.raises(ValueError):
            chain_transport(2)

        brick = brickwork(6, 2)
        assert brick.cut == 3
        assert len(brick.bridges) == 2
        assert brick.initial_right == 0
        assert candidate_history_count(1, 1) == 5
        assert candidate_history_count(2, 1) == 9

        merged = absorb_same_side(brick, ((0, 1), (2,), (3, 4), (5,)))
        assert {frozenset(cell) for cell in merged} == {
            frozenset((0, 1, 2)),
            frozenset((3, 4, 5)),
        }
        minor, cells, target = dense_minor_circuit(3)
        assert target == 2
        assert all(not (min(cell) < minor.cut <= max(cell)) for cell in cells)
        assert minor.width == sum(map(len, cells))

    def test_gate_kernels_derivatives_and_series(self):
        rng = np.random.default_rng(11)
        angles = rng.uniform(-1.5, 1.5, (12, 2))
        eps = 1e-7
        weights, dtheta, dphase = kernels(angles)
        plus = angles.copy()
        minus = angles.copy()
        plus[:, 0] += eps
        minus[:, 0] -= eps
        numeric = (kernels(plus)[0] - kernels(minus)[0]) / (2 * eps)
        np.testing.assert_allclose(numeric, dtheta, atol=1e-7, rtol=1e-7)
        plus = angles.copy()
        minus = angles.copy()
        plus[:, 1] += eps
        minus[:, 1] -= eps
        numeric = (kernels(plus)[0] - kernels(minus)[0]) / (2 * eps)
        np.testing.assert_allclose(numeric, dphase, atol=1e-7, rtol=1e-7)
        assert weights.shape == (12, 4)

        series = np.array([0.0, 0.3, -0.2, 0.45, 0.1])
        expected = np.array(
            [
                1.0,
                series[1],
                series[1] ** 2 / 2 + series[2],
                series[1] ** 3 / 6 + series[1] * series[2] + series[3],
                series[1] ** 4 / 24
                + series[1] ** 2 * series[2] / 2
                + series[2] ** 2 / 2
                + series[1] * series[3]
                + series[4],
            ]
        )
        np.testing.assert_allclose(formal_exponential(series), expected, atol=1e-14)
        series_two = series.copy()
        series_two[0] = 123.0
        np.testing.assert_allclose(formal_exponential(series_two), expected, atol=1e-14)

        a = rng.normal(size=(4, 6))
        b = rng.normal(size=(4, 6))
        c = rng.normal(size=(4, 6))
        product = polynomial_product(a, b)
        np.testing.assert_allclose(
            product[0, 2],
            a[0, 0] * b[0, 2] + a[0, 1] * b[0, 1] + a[0, 2] * b[0, 0],
            atol=1e-12,
        )
        gradient_b = polynomial_adjoint(c, a)
        gradient_a = polynomial_adjoint(c, b)
        lhs_b = np.sum(product * c)
        rhs_b = np.sum(b * gradient_b)
        lhs_a = np.sum(product * c)
        rhs_a = np.sum(a * gradient_a)
        np.testing.assert_allclose(lhs_b, rhs_b, atol=1e-12)
        np.testing.assert_allclose(lhs_a, rhs_a, atol=1e-12)

    def test_input_coercion_errors(self):
        with pytest.raises(ValueError):
            gate_angles(np.array([[1.0, 2.0]]), 2)
        with pytest.raises(ValueError):
            gate_angles(np.array([[1.0 + 1j, 2.0]]), 1)
        with pytest.raises(ValueError):
            gate_angles(np.array([[np.nan, 2.0]]), 1)
        with pytest.raises(ValueError):
            charge_weights(np.zeros(2), 3)
        with pytest.raises(ValueError):
            charge_weights(np.array([1.0, np.inf]), 2)
        with pytest.raises(ValueError):
            charge_weights(np.array([1.0j, 2.0]), 2)


class TestConnectedDefectPlan:
    def test_structured_cases_match_dense_joint_and_fd(self):
        rng = np.random.default_rng(20261231)
        max_probability = 0.0
        max_gradient = 0.0
        max_fd = 0.0
        for _ in range(8):
            circuit, cells, deficit, angles = _structured_case(rng)
            plan = ConnectedDefectPlan(circuit, cells, deficit)
            assert plan.baseline_available
            weights = rng.uniform(-1, 1, deficit + 1)
            probabilities, gradient = plan.evaluate(angles, weights, precision="double")
            assert plan.last_route == "connected defects"
            expected = _padded_oracle(circuit, angles, plan.charges)
            _close(probabilities, expected)
            max_probability = max(
                max_probability, float(np.max(np.abs(probabilities - expected)))
            )

            window = JointSparseWindow(circuit, plan.charges[-1], plan.charges[0])
            pj, gj = window.evaluate(angles, weights[::-1])
            if window.tape is not None:
                _close(probabilities, pj[::-1])
                _close(gradient, gj, atol=2e-11, rtol=2e-8)
                max_gradient = max(
                    max_gradient, float(np.max(np.abs(gradient - gj)))
                )

            direction = rng.normal(size=angles.shape)
            direction /= np.linalg.norm(direction)
            eps = 1e-5
            plus = float(
                np.dot(weights, _padded_oracle(circuit, angles + eps * direction, plan.charges))
            )
            minus = float(
                np.dot(weights, _padded_oracle(circuit, angles - eps * direction, plan.charges))
            )
            finite_difference = (plus - minus) / (2 * eps)
            analytic = float(np.sum(gradient * direction))
            max_fd = max(max_fd, abs(finite_difference - analytic))
            assert abs(finite_difference - analytic) < 5e-6
        assert max_probability < 2e-12
        assert max_gradient < 2e-11
        assert max_fd < 5e-6

    def test_dephased_interference_and_finite_difference(self):
        rng = np.random.default_rng(20261232)
        for _ in range(4):
            circuit, cells, deficit, angles = _structured_case(rng)
            plan = ConnectedDefectPlan(circuit, cells, deficit)
            recorded, difference = plan.interference_response(angles, precision="double")
            dense_rec = _padded_record(circuit, angles, plan.charges)
            dense_all = _padded_oracle(circuit, angles, plan.charges)
            _close(recorded, dense_rec)
            _close(recorded + difference, dense_all)

            weights = rng.uniform(-1, 1, deficit + 1)
            probabilities, gradient = plan.evaluate(
                angles, weights, precision="double", dephase=True
            )
            _close(probabilities, dense_rec)
            direction = rng.normal(size=angles.shape)
            direction /= np.linalg.norm(direction)
            eps = 1e-5
            plus = float(
                np.dot(weights, _padded_record(circuit, angles + eps * direction, plan.charges))
            )
            minus = float(
                np.dot(weights, _padded_record(circuit, angles - eps * direction, plan.charges))
            )
            finite_difference = (plus - minus) / (2 * eps)
            analytic = float(np.sum(gradient * direction))
            assert abs(finite_difference - analytic) < 5e-6

    def test_loop_transport_cycle_sectors(self):
        for order in (1, 2, 3):
            circuit, cells = loop_transport(order)
            plan = ConnectedDefectPlan(circuit, cells, min(4, len(circuit.bridges)))
            assert plan.minimum_cycle == 2 * order
            assert plan.counts["short_cycles"] == 1
            assert plan.counts["circulation_pairs"] > 0
            angles = transport_parameters(circuit, 151, (0.75, 1.05))
            inner = [i for i in range(len(circuit.edges)) if i not in circuit.bridges]
            angles[inner, 0] = np.random.default_rng(602).uniform(0.92, 1.31, len(inner))
            angles[:, 1] *= 0.45
            recorded, difference = plan.interference_response(angles, precision="double")
            probabilities, _ = plan.evaluate(
                angles, np.ones(plan.d + 1), precision="double"
            )
            assert float(np.max(np.abs(recorded + difference - probabilities))) < 1e-11
            if circuit.width <= 12:
                dense_all = _padded_oracle(circuit, angles, plan.charges)
                dense_rec = _padded_record(circuit, angles, plan.charges)
                _close(recorded + difference, dense_all)
                _close(recorded, dense_rec)
            logp, loggrad = plan.log_probability_gradient(
                angles, 0, precision="double"
            )
            refp = _padded_oracle(circuit, angles, plan.charges)[0]
            assert abs(logp - math.log(refp)) < 1e-10
            assert loggrad.shape == angles.shape

    def test_fallback_when_all_forward_reference_infeasible(self):
        circuit = XXZCircuit(4, 2, ((1, 2), (0, 1)), 0b0101)
        plan = ConnectedDefectPlan(circuit, ((0, 1), (2, 3)), 2)
        assert not plan.baseline_available
        angles = np.array([[0.83, 0.27], [0.52, -0.41]])
        weights = np.array([1.0, 0.5, -0.25])
        probabilities, gradient = plan.evaluate(angles, weights, precision="double")
        expected = _padded_oracle(circuit, angles, plan.charges)
        _close(probabilities, expected)
        direction = np.array([[0.3, -0.7], [0.55, 0.2]])
        direction /= np.linalg.norm(direction)
        eps = 1e-6
        plus = float(
            np.dot(weights, _padded_oracle(circuit, angles + eps * direction, plan.charges))
        )
        minus = float(
            np.dot(weights, _padded_oracle(circuit, angles - eps * direction, plan.charges))
        )
        finite_difference = (plus - minus) / (2 * eps)
        analytic = float(np.sum(gradient * direction))
        assert abs(finite_difference - analytic) < 5e-6

        deficit = 2
        logp, loggrad = plan.log_probability_gradient(angles, deficit, precision="double")
        assert abs(logp - math.log(expected[deficit])) < 1e-10
        plus_log = math.log(
            _padded_oracle(circuit, angles + eps * direction, plan.charges)[deficit]
        )
        minus_log = math.log(
            _padded_oracle(circuit, angles - eps * direction, plan.charges)[deficit]
        )
        finite_difference = (plus_log - minus_log) / (2 * eps)
        analytic = float(np.sum(loggrad * direction))
        assert abs(finite_difference - analytic) < 2e-4 * max(1.0, abs(finite_difference))
        with pytest.raises(ReferenceZero):
            plan.interference_response(angles, precision="double")

        empty_left = XXZCircuit(4, 2, ((1, 2),), 0b1100)
        fallback = ConnectedDefectPlan(empty_left, ((0, 1), (2, 3)), 1)
        p, g = fallback.evaluate(np.zeros((1, 2)), [1.0, 2.0])
        _close(p, _padded_oracle(empty_left, np.zeros((1, 2)), (1, 2)))
        logp, loggrad = fallback.log_probability_gradient(
            np.zeros((1, 2)), 1, precision="double"
        )
        assert logp == 0.0
        np.testing.assert_allclose(loggrad, 0.0, atol=1e-12)

    def test_tail_edge_cases_and_limits(self):
        circuit = XXZCircuit(2, 1, ((0, 1),), 1)
        plan = ConnectedDefectPlan(circuit, ((0,), (1,)), 2)
        angles = np.array([[0.7, 0.3]])
        probabilities, gradient = plan.evaluate(angles, np.ones(3), precision="double")
        np.testing.assert_allclose(
            probabilities,
            [math.sin(0.7) ** 2, math.cos(0.7) ** 2, 0.0],
            atol=2e-14,
        )
        assert gradient.shape == angles.shape
        with pytest.raises(ValueError):
            plan.log_probability_gradient(angles, 2, precision="double")
        with pytest.raises(ValueError):
            plan.log_probability_gradient(angles, 3, precision="double")
        logp, loggrad = plan.log_probability_gradient(angles, 0, precision="double")
        assert abs(logp - math.log(math.sin(0.7) ** 2)) < 1e-12
        assert loggrad.shape == angles.shape
        logp, loggrad = plan.log_probability_gradient(angles, 1, precision="double")
        assert abs(logp - math.log(math.cos(0.7) ** 2)) < 1e-12

        # Charges above the particle number must read as zero probabilities.
        impossible = XXZCircuit(2, 1, ((0, 1),), 0b10)
        plan_impossible = ConnectedDefectPlan(impossible, ((0,), (1,)), 1)
        probabilities, _ = plan_impossible.evaluate(
            np.zeros((1, 2)), np.ones(2), precision="double"
        )
        np.testing.assert_allclose(probabilities, [0.0, 1.0], atol=1e-14)
        with pytest.raises(ValueError):
            plan_impossible.log_probability_gradient(
                np.zeros((1, 2)), 0, precision="double"
            )

        zero_weights = np.zeros(3)
        p, g = plan.evaluate(angles, zero_weights, precision="double")
        _close(p, _padded_oracle(circuit, angles, plan.charges))
        np.testing.assert_allclose(g, 0.0)
        with pytest.raises(ValueError):
            plan.evaluate(angles, np.ones(2), precision="double")
        with pytest.raises(ValueError):
            ConnectedDefectPlan(circuit, ((0,), (1,)), 3)
        with pytest.raises(ValueError):
            ConnectedDefectPlan(circuit, ((0,), (1,)), 1.5)
        with pytest.raises(PlanningLimit):
            ConnectedDefectPlan(circuit, ((0,), (1,)), 2, work_limit=1)
        with pytest.raises(ValueError):
            ConnectedDefectPlan(circuit, ((0, 1),), 1)


class TestSupportAndWindowSolvers:
    def test_support_solvers_match_dense_and_fd(self):
        circuit = brickwork(6, 2)
        rng = np.random.default_rng(7)
        angles = np.column_stack(
            [
                rng.uniform(0.2, 1.2, len(circuit.edges)),
                rng.uniform(-1.1, 1.1, len(circuit.edges)),
            ]
        )
        reference = dense_oracle(circuit, angles)[: circuit.initial.bit_count() + 1]
        full_cells = (tuple(range(circuit.cut)), tuple(range(circuit.cut, circuit.width)))
        small_cells = ((0, 1), (2,), (3, 4), (5,))
        for cells in (full_cells, small_cells):
            for solver in (
                SupportAdjoint(circuit, cells, 0, circuit.initial.bit_count()),
                ReselectingSupport(circuit, cells, 0, circuit.initial.bit_count()),
                SparseCellAdjoint(circuit, cells, 0, circuit.initial.bit_count()),
            ):
                weights = rng.uniform(-1, 1, circuit.initial.bit_count() + 1)
                probabilities, gradient = solver.evaluate(angles, weights)
                weighted_reference = dense_oracle(circuit, angles)[
                    : circuit.initial.bit_count() + 1
                ]
                _close(probabilities, weighted_reference)
                assert gradient.shape == angles.shape
                if isinstance(solver, SupportAdjoint):
                    direction = rng.normal(size=angles.shape)
                    direction /= np.linalg.norm(direction)
                    eps = 1e-5
                    plus = dense_oracle(circuit, angles + eps * direction)[
                        : circuit.initial.bit_count() + 1
                    ]
                    minus = dense_oracle(circuit, angles - eps * direction)[
                        : circuit.initial.bit_count() + 1
                    ]
                    finite_difference = float(np.dot(weights, (plus - minus) / (2 * eps)))
                    analytic = float(np.sum(gradient * direction))
                    assert abs(finite_difference - analytic) < 5e-6
        # Explicit unweighted sum sanity check on the reference vector.
        _close(np.sum(reference), 1.0, atol=1e-12, rtol=0)

    def test_sparse_window_matches_dense_and_reuses_certificate(self):
        pytest.importorskip("scipy")
        circuit = brickwork(6, 2)
        rng = np.random.default_rng(9)
        angles = np.column_stack(
            [
                rng.uniform(0.2, 1.2, len(circuit.edges)),
                rng.uniform(-1.1, 1.1, len(circuit.edges)),
            ]
        )
        prepared = prepare_window(circuit, 0, 3)
        flow, fixed = window_inputs(circuit, 0, 3, prepared)
        assert fixed is not None
        assert isinstance(flow, WindowFlow)
        with pytest.raises(ValueError):
            window_inputs(circuit, 0, 2, prepared)
        window = JointSparseWindow(circuit, 0, 3, prepared=prepared)
        weights = rng.uniform(-1, 1, 4)
        probabilities, gradient = window.evaluate(angles, weights)
        reference = dense_oracle(circuit, angles)
        _close(probabilities, reference)
        assert window.entries > 0
        direction = rng.normal(size=angles.shape)
        direction /= np.linalg.norm(direction)
        eps = 1e-5
        plus = dense_oracle(circuit, angles + eps * direction)
        minus = dense_oracle(circuit, angles - eps * direction)
        finite_difference = float(np.dot(weights, (plus - minus) / (2 * eps)))
        analytic = float(np.sum(gradient * direction))
        assert abs(finite_difference - analytic) < 5e-6

        window_flow = WindowFlow(circuit)
        assert window_flow.maximum_right_charge() == 2
        charge_flow = ChargeFlow(circuit)
        fixed_wires = charge_flow.fixed_wires(2)
        assert fixed_wires is not None
        assert charge_flow.fixed_wires(3) is None
        with pytest.raises(ValueError):
            JointSparseWindow(circuit, 3, 0)

    def test_reselecting_fallback_routes(self):
        circuit = XXZCircuit(4, 2, ((1, 2), (0, 1)), 0b0101)
        solver = ReselectingSupport(circuit, ((0, 1), (2, 3)), 0, 2)
        angles = np.array([[0.83, 0.27], [0.52, -0.41]])
        probabilities, gradient = solver.evaluate(angles, np.ones(3))
        _close(probabilities, dense_oracle(circuit, angles)[:3])
        assert solver.last_route in {"orthogonal supports", "reselected support reference"}
        assert gradient.shape == angles.shape


def test_high_precision_probability_matches_dense():
    mp = pytest.importorskip("mpmath")
    circuit = brickwork(3, 1)
    angles = np.array([[0.61, -0.37], [0.92, 0.44]])
    exact = dense_oracle(circuit, angles)
    for charge in range(circuit.initial.bit_count() + 1):
        high = high_precision_probability(circuit, angles, charge, mp)
        assert abs(float(high) - float(exact[charge])) < 1e-12
    high_total = sum(
        high_precision_probability(circuit, angles, charge, mp)
        for charge in range(circuit.initial.bit_count() + 1)
    )
    assert abs(float(high_total) - 1.0) < 1e-12


def test_corner_validation_and_series_helpers():
    with pytest.raises(ValueError):
        XXZCircuit(4.0, 2, (), 0)
    with pytest.raises(ValueError):
        XXZCircuit(4, 2, (), True)
    with pytest.raises(ValueError):
        XXZCircuit(4, 2, ((True, 2),), 0)
    int_circuit = XXZCircuit(
        np.int64(4), np.int64(2), ((np.int64(0), np.int64(1)),), np.int64(0)
    )
    assert int_circuit.width == 4
    with pytest.raises(ValueError):
        brickwork(4, -1)
    with pytest.raises(ValueError):
        brickwork(4, 1.5)
    with pytest.raises(ValueError):
        brickwork(True, 1)
    with pytest.raises(ValueError):
        brickwork(4, True)
    assert brickwork(2, 0).edges == ()
    assert brickwork(3, 0).width == 3
    with pytest.raises(ValueError):
        dense_minor_circuit(1)
    with pytest.raises(ValueError):
        dense_minor_circuit(0)
    with pytest.raises(ValueError):
        dense_minor_circuit(True)
    with pytest.raises(ValueError):
        loop_transport(1.5)
    with pytest.raises(ValueError):
        loop_transport(True)
    with pytest.raises(ValueError):
        chain_transport(2.5)
    with pytest.raises(ValueError):
        chain_transport(True)
    with pytest.raises(ValueError):
        candidate_history_count(2, -1)
    with pytest.raises(ValueError):
        candidate_history_count(-1, 0)
    with pytest.raises(ValueError):
        candidate_history_count(True, 0)
    assert candidate_history_count(0, 0) == 1
    with pytest.raises(ValueError):
        list(defect_patterns(2, -1))
    with pytest.raises(ValueError):
        list(defect_patterns(True, 0))

    c4 = XXZCircuit(4, 2, ((0, 1), (2, 3)), 0)
    bad_cells = (
        ((0, 1), (2,)),
        ((0, 1), (1,), (2, 3)),
        ((0, 1), (2, 3), (4,)),
        ((0, 1, 2), (3,)),
        ((), (0, 1), (2, 3)),
        ((0.0, 1), (2, 3)),
        ((True, 1), (2, 3)),
    )
    for cells in bad_cells:
        with pytest.raises(ValueError):
            absorb_same_side(c4, cells)

    zero = XXZCircuit(2, 1, (), 0)
    assert gate_angles([], 0).shape == (0, 2)
    assert gate_angles(np.zeros((0, 2)), 0).shape == (0, 2)
    assert gate_angles([[]], 0).shape == (0, 2)
    with pytest.raises(ValueError):
        gate_angles([0.1], 0)
    assert charge_weights([], 0).shape == (0,)
    assert transport_parameters(zero, 3).shape == (0, 2)
    no_bridges = transport_parameters(XXZCircuit(4, 2, ((0, 1), (2, 3)), 0), 3)
    assert no_bridges.shape == (2, 2)

    with pytest.raises(ValueError):
        PlanningBudget(-1)
    with pytest.raises(ValueError):
        PlanningBudget(1, used=-1)
    with pytest.raises(ValueError):
        PlanningBudget(1, used=True)
    budget = PlanningBudget(5)
    with pytest.raises(ValueError):
        budget.spend(-1)
    with pytest.raises(ValueError):
        budget.spend(True)
    with pytest.raises(PlanningLimit):
        PlanningBudget(1, deadline=0.0).spend(0)
    with pytest.raises(ValueError):
        build_tape(0, ((0, (0, 1), None),), filters=[])

    series = formal_exponential(np.array([0, 1, 0]))
    assert series.dtype == np.float64
    np.testing.assert_allclose(series, [1.0, 1.0, 0.5], atol=1e-14)
    np.testing.assert_allclose(formal_exponential([0, 1, 0]), [1.0, 1.0, 0.5])
    np.testing.assert_allclose(formal_exponential(np.array([False, True])), [1.0, 1.0])
    complex_series = formal_exponential(np.array([0, 1j, 1.0]))
    assert np.iscomplexobj(complex_series)
    assert formal_exponential(np.array([], dtype=float)).shape == (0,)
    with pytest.raises(ValueError):
        formal_exponential(np.array(0.0))
    with pytest.raises(ValueError):
        formal_exponential(np.zeros((2, 3)))

    with pytest.raises(ValueError):
        polynomial_product(np.zeros((2, 3)), np.zeros((2, 4)))
    with pytest.raises(ValueError):
        polynomial_product(np.array(1.0), np.array(2.0))
    with pytest.raises(ValueError):
        polynomial_product(np.zeros((2, 3)), np.zeros((3, 3)))
    assert polynomial_product(np.zeros((2, 0)), np.zeros((2, 0))).shape == (2, 0)
    with pytest.raises(ValueError):
        polynomial_adjoint(np.zeros((2, 3)), np.zeros((2, 4)))
    with pytest.raises(ValueError):
        polynomial_adjoint(np.array(1.0), np.array(2.0))
    assert polynomial_adjoint(np.zeros((2, 0)), np.zeros((2, 0))).shape == (2, 0)
    np.testing.assert_allclose(
        polynomial_adjoint(np.ones(3), np.ones((2, 3))),
        [[3.0, 2.0, 1.0], [3.0, 2.0, 1.0]],
    )
    scaled_ints = commit_unscaled(np.array([2, 0], dtype=int), math.log(0.5))
    assert scaled_ints.dtype == np.float64
    np.testing.assert_allclose(scaled_ints, [1.0, 0.0])
    np.testing.assert_allclose(commit_unscaled([2.0], 0.0), [2.0])
    assert commit_unscaled(np.array([], dtype=float), 0.0).shape == (0,)
    assert commit_unscaled(np.array(2.0), math.log(0.5)) == pytest.approx(1.0)


def test_zero_gate_and_extreme_occupancy_corners():
    zero = XXZCircuit(2, 1, (), 0)
    zero_cells = ((0,), (1,))
    empty_angles = np.zeros((0, 2))
    np.testing.assert_allclose(dense_oracle(zero, empty_angles), [1.0, 0.0])
    np.testing.assert_allclose(dense_oracle(zero, []), [1.0, 0.0])
    np.testing.assert_allclose(dense_record(zero, empty_angles), [1.0, 0.0])

    window = JointSparseWindow(zero, 0, 1)
    probabilities, gradient = window.evaluate(empty_angles, [1.0, 2.0])
    _close(probabilities, [1.0, 0.0])
    assert gradient.shape == (0, 2)
    plan = ConnectedDefectPlan(zero, zero_cells, 0)
    probabilities, gradient = plan.evaluate(empty_angles, [1.0], precision="double")
    _close(probabilities, [1.0])
    assert gradient.shape == (0, 2)
    logp, loggrad = plan.log_probability_gradient(empty_angles, 0, precision="double")
    assert logp == 0.0
    assert loggrad.shape == (0, 2)
    for solver in (
        SupportAdjoint(zero, zero_cells, 0, 1),
        ReselectingSupport(zero, zero_cells, 0, 1),
        SparseCellAdjoint(zero, zero_cells, 0, 1),
    ):
        probabilities, gradient = solver.evaluate(empty_angles, [1.0, 2.0])
        _close(probabilities, [1.0, 0.0])
        assert gradient.shape == (0, 2)
    prepared = prepare_window(zero, 0, 1)
    assert prepared.fixed is not None
    assert set(prepared.fixed.values()) <= {0}
    assert WindowFlow(zero).maximum_right_charge() == 0
    fixed_zero = ChargeFlow(zero).fixed_wires(0)
    assert fixed_zero is not None and set(fixed_zero.values()) <= {0}

    no_bridge = XXZCircuit(4, 2, ((0, 1), (2, 3)), 0b1010)
    merged = ((0, 1), (2, 3))
    angles = np.full((2, 2), 0.3)
    plan = ConnectedDefectPlan(no_bridge, merged, 0)
    probabilities, gradient = plan.evaluate(angles, [1.0], precision="double")
    _close(probabilities, [1.0])
    np.testing.assert_allclose(gradient, 0.0, atol=1e-14)
    with pytest.raises(ValueError):
        ConnectedDefectPlan(no_bridge, ((0,), (1,), (2,), (3,)), 0)
    probabilities, gradient = JointSparseWindow(no_bridge, 0, 2).evaluate(
        angles, [1.0, 2.0, 3.0]
    )
    _close(probabilities, dense_oracle(no_bridge, angles))
    assert gradient.shape == angles.shape
    assert WindowFlow(no_bridge).maximum_right_charge() == 1

    for initial in (0, 0b1111, 0b1100, 0b0011):
        circuit = XXZCircuit(4, 2, ((1, 2),), initial)
        cells = ((0, 1), (2, 3))
        angles = np.array([[0.6, 0.4]])
        dense = dense_oracle(circuit, angles)
        dense_padded = _lookup(dense, range(5))
        _close(_lookup(dense_record(circuit, angles), range(5)), dense_padded)
        joint = JointSparseWindow(circuit, 0, 4).evaluate(angles, np.ones(5))[0]
        _close(joint, dense_padded)
        support = SupportAdjoint(circuit, cells, 0, 4).evaluate(angles, np.ones(5))[0]
        _close(support, dense_padded)
        plan = ConnectedDefectPlan(circuit, cells, 1)
        probabilities, gradient = plan.evaluate(angles, [1.0, 2.0], precision="double")
        _close(probabilities, _lookup(dense, plan.charges))
        assert gradient.shape == angles.shape


def test_support_singular_fallback_and_validation():
    circuit = XXZCircuit(3, 2, ((0, 1), (1, 2)), 1)
    cells = ((0, 1), (2,))
    angles = np.array([[0.0, 0.2], [0.62, -0.1]])
    for cls, route in (
        (ReselectingSupport, "reselected support reference"),
        (SupportAdjoint, "pair fallback"),
    ):
        for precision in ("double", "extended"):
            solver = cls(circuit, cells, 0, 1)
            probabilities, gradient = solver.evaluate(
                angles, [1.0, 2.0], precision=precision
            )
            _close(probabilities, [1.0, 0.0])
            assert solver.last_route == route
            assert gradient.shape == angles.shape
            with pytest.raises(ValueError):
                solver.evaluate(angles, [1.0, 2.0], precision="auto")

        for precision in ("double", "extended", "auto"):
            solver = cls(circuit, cells, 0, 1)
            logp, loggrad = solver.log_probability_gradient(
                angles, 0, precision=precision
            )
            assert abs(logp) < 1e-12
            np.testing.assert_allclose(loggrad, 0.0, atol=1e-12)
            assert solver.last_route == route
            expected_precision = "extended" if precision == "auto" else precision
            assert solver.last_precision == expected_precision
            with pytest.raises(ValueError):
                cls(circuit, cells, 0, 1).log_probability_gradient(
                    angles, 1, precision=precision
                )

    for cls in (ReselectingSupport, SupportAdjoint):
        solver = cls(circuit, cells, 1, 1)
        probabilities, gradient = solver.evaluate(angles, [1.0])
        _close(probabilities, [0.0])
        np.testing.assert_allclose(gradient, 0.0)
        assert solver.last_route in {"all product vectors vanish", "pair fallback"}
        with pytest.raises(ValueError):
            solver.log_probability_gradient(angles, 1)

    impossible = XXZCircuit(2, 1, ((0, 1),), 0b10)
    cells2 = ((0,), (1,))
    for solver in (
        SupportAdjoint(impossible, cells2, 2, 2),
        SparseCellAdjoint(impossible, cells2, 2, 2),
    ):
        probabilities, gradient = solver.evaluate(np.zeros((1, 2)), [1.0])
        _close(probabilities, [0.0])
        np.testing.assert_allclose(gradient, 0.0)
    with pytest.raises(ValueError):
        SupportAdjoint(impossible, cells2, 2, 2).log_probability_gradient(
            np.zeros((1, 2)), 2
        )

    base = XXZCircuit(2, 1, ((0, 1),), 1)
    base_angles = np.array([[0.7, 0.3]])
    solver = SupportAdjoint(base, cells2, 0, 1)
    for bad_charge in (1.0, 0.5, True, False, "1", 5):
        with pytest.raises(ValueError):
            solver.log_probability_gradient(base_angles, bad_charge)
    with pytest.raises(ValueError):
        solver.log_probability_gradient(base_angles, 1, precision="bogus")
    assert isinstance(
        solver.log_probability_gradient(base_angles, np.int64(1))[0],
        (float, np.floating),
    )
    for bounds in ((0.0, 1.0), (True, 1), (1, 0)):
        with pytest.raises(ValueError):
            SupportAdjoint(base, cells2, *bounds)
        with pytest.raises(ValueError):
            SparseCellAdjoint(base, cells2, *bounds)
    with pytest.raises(ValueError):
        SparseCellAdjoint(base, cells2, 0, 1, block_size=0)
    with pytest.raises(ValueError):
        SparseCellAdjoint(base, cells2, 0, 1, block_size=2.5)
    with pytest.raises(ValueError):
        SupportAdjoint(base, ((0,), (0,)), 0, 1)
    with pytest.raises(ValueError):
        SupportAdjoint(base, ((0, 1),), 0, 1)
    with pytest.raises(ValueError):
        SupportAdjoint(base, ((), (0, 1)), 0, 1)
    with pytest.raises(ValueError):
        SupportAdjoint(base, ((0.0,), (1,)), 0, 1)

    coupled = XXZCircuit(4, 2, ((0, 1), (2, 3), (1, 2)), 0b0110)
    coupled_cells = ((0,), (1,), (2,), (3,))
    coupled_angles = np.array([[0.4, 0.1], [0.7, -0.2], [0.5, 0.3]])
    expected = _lookup(dense_oracle(coupled, coupled_angles), range(4))
    for cls in (SupportAdjoint, ReselectingSupport, SparseCellAdjoint):
        probabilities, gradient = cls(coupled, coupled_cells, 0, 3).evaluate(
            coupled_angles, np.ones(4)
        )
        _close(probabilities, expected)
        assert gradient.shape == coupled_angles.shape


def test_connected_and_oracle_bounds_validation():
    base = XXZCircuit(2, 1, ((0, 1),), 1)
    cells = ((0,), (1,))
    angles = np.array([[0.7, 0.3]])
    plan = ConnectedDefectPlan(base, cells, 2)
    for bad_deficit in (
        True,
        False,
        np.bool_(True),
        1.0,
        np.float64(1.0),
        "1",
        -1,
        3,
    ):
        with pytest.raises(ValueError):
            ConnectedDefectPlan(base, cells, bad_deficit)
    assert ConnectedDefectPlan(base, cells, np.int64(1)).d == 1
    for bad_deficit in (-1, 3, 1.0, np.float64(1.0), True, False, "1"):
        with pytest.raises(ValueError):
            plan.log_probability_gradient(angles, bad_deficit, precision="double")
    logp, loggrad = plan.log_probability_gradient(
        angles, np.int64(0), precision="double"
    )
    assert abs(logp - math.log(math.sin(0.7) ** 2)) < 1e-12
    assert loggrad.shape == angles.shape
    with pytest.raises(ValueError):
        ConnectedDefectPlan(base, ((0.0,), (1,)), 1)
    with pytest.raises(ValueError):
        ConnectedDefectPlan(base, cells, 1, work_limit=-1)
    with pytest.raises(PlanningLimit):
        ConnectedDefectPlan(base, cells, 2, work_limit=1)

    fallback_circuit = XXZCircuit(4, 2, ((1, 2), (0, 1)), 0b0101)
    fallback_angles = np.array([[0.83, 0.27], [0.52, -0.41]])
    fallback = ConnectedDefectPlan(fallback_circuit, ((0, 1), (2, 3)), 2)
    with pytest.raises(ValueError):
        fallback.evaluate(fallback_angles, np.ones(2), precision="double")

    layer_circuit = XXZCircuit(4, 2, ((1, 2),), 0b0010)
    layer = LayerFactors(layer_circuit, ((0, 1), (2, 3)))
    factors, context = layer.values(np.array([[0.4, 0.2]]), "double")
    assert factors.shape == layer.left.shape == layer.right.shape
    np.testing.assert_allclose(factors, 1.0, atol=1e-14)
    assert np.isfinite(context[-1])
    with pytest.raises(ValueError):
        LayerFactors(layer_circuit, ((0, 1), (2, 3))).values(
            np.array([[0.4, 0.2]]), "bogus"
        )
    zero_factors, _ = LayerFactors(XXZCircuit(2, 1, (), 0), ((0,), (1,))).values(
        [], "double"
    )
    assert zero_factors.shape[0] >= 1

    circuit = brickwork(6, 2)
    for lower, upper in ((5, 2), (0.0, 3.0), (True, 3), (0, False)):
        with pytest.raises(ValueError):
            prepare_window(circuit, lower, upper)
        with pytest.raises(ValueError):
            window_inputs(circuit, lower, upper)
        with pytest.raises(ValueError):
            JointSparseWindow(circuit, lower, upper)
    flow = WindowFlow(circuit)
    assert flow.window_certificate(4, 2) is None
    assert flow.window_certificate(0, 3, certify=False) == {}
    with pytest.raises(ValueError):
        flow.window_certificate(1.0, 3)
    with pytest.raises(ValueError):
        flow.window_certificate(0, True)
    charge_flow = ChargeFlow(circuit)
    with pytest.raises(ValueError):
        charge_flow.fixed_wires(1.0)
    with pytest.raises(ValueError):
        charge_flow.fixed_wires(True)
    assert charge_flow.fixed_wires(-1) is None
    assert charge_flow.fixed_wires(5) is None
    assert isinstance(charge_flow.fixed_wires(np.int64(2)), dict)

    prepared = prepare_window(circuit, 0, 3)
    other_circuit = XXZCircuit(6, 3, ((2, 3),), 0)
    with pytest.raises(ValueError):
        window_inputs(other_circuit, 0, 3, prepared)
    equal_copy = XXZCircuit(6, 3, circuit.edges, circuit.initial)
    assert window_inputs(equal_copy, 0, 3, prepared)[0] is prepared.flow
    wide_angles = np.full((len(circuit.edges), 2), 0.2)
    wide_probabilities, wide_gradient = JointSparseWindow(circuit, -2, 10).evaluate(
        wide_angles, np.ones(13)
    )
    assert wide_probabilities.shape == (13,)
    assert abs(float(np.sum(wide_probabilities)) - 1.0) < 1e-12
    assert wide_gradient.shape == wide_angles.shape
    with pytest.raises(ValueError):
        JointSparseWindow(circuit, 0, 3).evaluate(
            np.zeros((len(circuit.edges), 2)), np.ones(2)
        )


def test_reference_corners_and_high_precision_strings():
    mp = pytest.importorskip("mpmath")
    circuit = XXZCircuit(2, 1, ((0, 1),), 1)
    angles = np.array([[0.7, 0.3]])
    dense = dense_oracle(circuit, angles)
    for charge in (0, 1):
        high = high_precision_probability(
            circuit, [[str(angles[0, 0]), str(angles[0, 1])]], charge, mp
        )
        assert abs(float(high) - float(dense[charge])) < 1e-12
    high = high_precision_probability(
        circuit, [[mp.mpf("0.7"), mp.mpf("0.3")]], 1, mp
    )
    assert abs(float(high) - float(dense[1])) < 1e-12
    assert high_precision_probability(circuit, angles, 5, mp) == 0
    empty = XXZCircuit(2, 1, (), 1)
    assert float(high_precision_probability(empty, [], 1, mp)) == 0.0
    assert abs(float(high_precision_probability(empty, [], 0, mp)) - 1.0) < 1e-15
    for bad_charge in (1.0, True, False, 1.5, "1"):
        with pytest.raises(ValueError):
            high_precision_probability(circuit, angles, bad_charge, mp)
    with pytest.raises(ValueError):
        high_precision_probability(circuit, [[0.7]], 1, mp)
    with pytest.raises(ValueError):
        high_precision_probability(circuit, [[0.7, 0.3], [0.1, 0.2]], 1, mp)
    all_occupied = XXZCircuit(2, 1, (), 3)
    np.testing.assert_allclose(
        dense_oracle(all_occupied, np.zeros((0, 2))), [0.0, 1.0, 0.0]
    )
    np.testing.assert_allclose(dense_oracle(all_occupied, []), [0.0, 1.0, 0.0])
    np.testing.assert_allclose(
        dense_record(all_occupied, np.zeros((0, 2))), [0.0, 1.0, 0.0]
    )


def test_circuit_fixture_and_planning_branches():
    with pytest.raises(ValueError):
        brickwork(1, 0)
    with pytest.raises(ValueError):
        brickwork(0, 0)
    staggered = brickwork(5, 1, "staggered")
    assert staggered.width == 5
    assert staggered.cut == 2
    assert staggered.edges == ((0, 1), (2, 3), (1, 2), (3, 4))
    assert staggered.initial == 21

    c3, cells3 = chain_transport(3)
    assert c3.width == 9
    assert c3.cut == 6
    assert len(c3.edges) == 8
    assert c3.bridges == (0, 7)
    assert c3.initial == 265
    assert cells3 == ((0, 1, 2), (3, 4, 5), (6, 7, 8))
    c4, cells4 = chain_transport(4)
    assert c4.width == 12
    assert c4.cut == 6
    assert len(c4.edges) == 11
    assert c4.bridges == (0, 1, 10)
    assert c4.initial == 2329
    assert len(cells4) == 4
    assert all(len(cell) == 3 for cell in cells4)

    budget = PlanningBudget(5, deadline=1e18)
    assert budget.spend(1) is None
    assert budget.used == 1

    assert build_tape(0, ((0, (0, 1), None),), accept=lambda word: False) is None
    budget_accept = PlanningBudget(100)
    tape = build_tape(
        0,
        ((0, (0, 1), None),),
        accept=lambda word: True,
        budget=budget_accept,
    )
    assert tape is not None
    assert tape.final_basis == (0,)
    assert budget_accept.used == 6
    budget_pin = PlanningBudget(100)
    pinned = build_tape(
        1,
        ((0, (0, 1), (0, 1, 0)),),
        budget=budget_pin,
    )
    assert pinned is not None
    assert pinned.final_basis == (0,)
    assert budget_pin.used == 6
    assert extended_precision_bits() == np.finfo(np.longdouble).nmant + 1
    assert extended_precision_bits() >= 53


def test_connected_geometry_layer_and_activity_corners():
    base = XXZCircuit(2, 1, ((0, 1),), 1)
    cells = ((0,), (1,))
    layer = LayerFactors(base, cells)
    assert layer.cell_operand(0, {}) == layer.default[0]
    assert layer.spend(2) is None

    with pytest.raises(ValueError):
        charge_circuit_geometry(base, ((0,), (0,)))
    with pytest.raises(ValueError):
        charge_circuit_geometry(base, ((0,), (2,)))
    with pytest.raises(ValueError):
        charge_circuit_geometry(XXZCircuit(4, 2, (), 0), ((0,), (3,)))
    with pytest.raises(ValueError):
        charge_circuit_geometry(XXZCircuit(2, 1, (), 0), ((0, 1), ()))

    budgeted = LayerFactors(base, cells, PlanningBudget(100))
    assert budgeted.budget.used == 12
    assert budgeted.spend(2) is None
    assert budgeted.budget.used == 14
    assert layer.cell_operand(0, {0: -6}) == layer.default[0]
    exhausted = LayerFactors(base, cells, PlanningBudget(12))
    assert exhausted.budget.used == 12
    with pytest.raises(PlanningLimit):
        exhausted.spend(1)

    with pytest.raises(ReferenceZero):
        LayerFactors(base, cells).values(np.array([[0.0, 0.3]]), "double")
    with pytest.raises(ReferenceZero):
        LayerFactors(base, cells).values(np.array([[0.0, 0.3]]), "extended")
    assert bridge_activity(layer, (0,), False, 0, []) is None
    assert ursell(3, ((0, 1), (1, 2))) == 1
    assert ursell(4, ((0, 1), (1, 2), (2, 3), (3, 0))) == -3


def test_connected_plan_fallback_reuse_dephase_and_series_corners():
    base = XXZCircuit(2, 1, ((0, 1),), 1)
    cells = ((0,), (1,))
    plan = ConnectedDefectPlan(base, cells, 2)
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(FloatingPointError):
            plan.series(np.full((len(plan.layer.left),), 1e200), np.ones(3))

    zero_angles = np.array([[0.0, 0.3]])
    singular = ConnectedDefectPlan(base, cells, 2)
    probabilities, gradient = singular.evaluate(
        zero_angles, np.ones(3), precision="double"
    )
    _close(probabilities, _padded_oracle(base, zero_angles, singular.charges))
    assert singular.fallback is not None
    assert gradient.shape == zero_angles.shape
    with pytest.raises(ReferenceZero):
        ConnectedDefectPlan(base, cells, 2).evaluate(
            zero_angles, np.ones(3), precision="double", dephase=True
        )

    fallback_circuit = XXZCircuit(4, 2, ((1, 2), (0, 1)), 0b0101)
    fallback_cells = ((0, 1), (2, 3))
    fallback_angles = np.array([[0.83, 0.27], [0.52, -0.41]])
    fallback_weights = np.array([1.0, 0.5, -0.25])
    fallback_plan = ConnectedDefectPlan(fallback_circuit, fallback_cells, 2)
    assert not fallback_plan.baseline_available
    p1, g1 = fallback_plan.evaluate(
        fallback_angles, fallback_weights, precision="double"
    )
    first_fallback = fallback_plan.fallback
    assert first_fallback is not None
    expected = _padded_oracle(
        fallback_circuit, fallback_angles, fallback_plan.charges
    )
    _close(p1, expected)
    p2, g2 = fallback_plan.evaluate(
        fallback_angles, fallback_weights, precision="double"
    )
    assert fallback_plan.fallback is first_fallback
    _close(p2, p1)
    _close(g2, g1)
    assert fallback_plan.last_route == "orthogonal supports"
    with pytest.raises(ReferenceZero):
        ConnectedDefectPlan(fallback_circuit, fallback_cells, 2).evaluate(
            fallback_angles, fallback_weights, precision="double", dephase=True
        )

    fresh = ConnectedDefectPlan(fallback_circuit, fallback_cells, 2)
    logp, loggrad = fresh.log_probability_gradient(
        fallback_angles, 2, precision="double"
    )
    assert fresh.fallback is not None
    assert fresh.last_route == "orthogonal supports"
    expected_logp = math.log(expected[2])
    assert abs(logp - expected_logp) < 1e-10
    assert loggrad.shape == fallback_angles.shape
    logp_again, loggrad_again = fresh.log_probability_gradient(
        fallback_angles, 2, precision="double"
    )
    assert abs(logp_again - logp) < 1e-12
    _close(loggrad_again, loggrad)


def test_support_profile_diagnostics_and_validation_corners():
    base = XXZCircuit(2, 1, ((0, 1),), 1)
    base_angles = np.array([[0.7, 0.3]])
    with pytest.raises(ValueError):
        SparseCellAdjoint(base, ((0,), (0,)), 0, 1)
    with pytest.raises(ValueError):
        SparseCellAdjoint(base, ((0,),), 0, 1)
    with pytest.raises(ValueError):
        SparseCellAdjoint(base, ((0,), (2,)), 0, 1)
    crossing = XXZCircuit(4, 2, ((0, 1), (2, 3)), 0)
    with pytest.raises(ValueError):
        SparseCellAdjoint(crossing, ((0, 1, 2), (3,)), 0, 1)
    empty_cell = XXZCircuit(2, 1, (), 0)
    with pytest.raises(ValueError):
        SparseCellAdjoint(empty_cell, ((0, 1), ()), 0, 1)

    sparse_circuit = XXZCircuit(3, 2, ((0, 1), (1, 2)), 1)
    sparse = SparseCellAdjoint(sparse_circuit, ((0, 1), (2,)), 0, 1)
    assert sparse.histories == {0: 2, 1: 1}
    angles = np.array([[0.0, 0.2], [0.62, -0.1]])
    weights = [1.0, 2.0]
    probabilities, gradient = sparse.evaluate(angles, weights, profile=True)
    _close(probabilities, [1.0, 0.0])
    assert gradient.shape == angles.shape
    assert set(sparse.last_profile) == {
        "local_forward",
        "coherent_merge",
        "local_reverse",
    }
    assert all(value >= 0.0 for value in sparse.last_profile.values())
    again, again_gradient = sparse.evaluate(angles, weights, profile=False)
    _close(again, probabilities)
    _close(again_gradient, gradient)

    solver = SupportAdjoint(base, ((0,), (1,)), 0, 1)
    scaled_probs, scaled_grad, scale = solver.scaled(
        base_angles, [1.0, 1.0], "double", diagnostics=True
    )
    assert scaled_probs.shape == (2,)
    assert scaled_grad.shape == base_angles.shape
    assert np.isfinite(scale)
    assert solver.last_condition.shape == (2,)
    assert np.all(solver.last_condition >= 1.0)

    auto = SupportAdjoint(base, ((0,), (1,)), 0, 1)
    logp, loggrad = auto.log_probability_gradient(
        base_angles, 1, precision="auto"
    )
    expected = dense_oracle(base, base_angles)[1]
    assert abs(logp - math.log(expected)) < 1e-12
    assert auto.last_precision == "double"
    assert auto.last_condition.shape == (2,)
    assert loggrad.shape == base_angles.shape

    with pytest.raises(ValueError):
        polynomial_adjoint(np.zeros((2, 3)), np.zeros((3, 3)))


def test_oracle_window_pins_profile_and_prepared_corners():
    pytest.importorskip("scipy")
    trapped = XXZCircuit(4, 2, ((1, 2),), 0b0001)
    flow = WindowFlow(trapped)
    wire = flow.wire_edges[0][0]
    pinned = flow.window_certificate(0, 2, pins={wire: 1})
    assert isinstance(pinned, dict)
    assert pinned[wire] == 1
    assert flow.window_certificate(0, 2, pins={wire: 0}) is None
    assert flow.window_certificate(1, 1) is None
    assert flow.maximum_right_charge() == 0

    angles = np.array([[0.3, 0.1]])
    window = JointSparseWindow(trapped, 1, 1)
    assert window.tape is None
    assert window.labels is None
    assert window.entries == 0
    probabilities, gradient = window.evaluate(angles, [1.0], profile=True)
    _close(probabilities, [0.0])
    np.testing.assert_allclose(gradient, 0.0)
    assert window.last_profile == {
        "forward": 0.0,
        "merge": 0.0,
        "reverse": 0.0,
    }
    probabilities_plain, gradient_plain = window.evaluate(
        angles, [1.0], profile=False
    )
    _close(probabilities_plain, [0.0])
    np.testing.assert_allclose(gradient_plain, 0.0)

    prepared = PreparedWindow(trapped, 1, 1, flow, {})
    empty_certificate = JointSparseWindow(trapped, 1, 1, prepared=prepared)
    assert empty_certificate.tape is None
    assert empty_certificate.labels is None
    assert empty_certificate.entries == 0
    probabilities, gradient = empty_certificate.evaluate(
        angles, [1.0], profile=True
    )
    _close(probabilities, [0.0])
    np.testing.assert_allclose(gradient, 0.0)
    assert empty_certificate.last_profile == {
        "forward": 0.0,
        "merge": 0.0,
        "reverse": 0.0,
    }

    brick = brickwork(6, 2)
    feasible = JointSparseWindow(brick, 0, 3)
    brick_angles = np.full((len(brick.edges), 2), 0.2)
    probs, grad = feasible.evaluate(brick_angles, np.ones(4), profile=True)
    _close(probs, dense_oracle(brick, brick_angles))
    assert feasible.entries > 0
    assert set(feasible.last_profile) == {"forward", "merge", "reverse"}
    assert all(value >= 0.0 for value in feasible.last_profile.values())
    assert grad.shape == brick_angles.shape


def test_connected_activity_none_and_zero_coefficient_branches(monkeypatch):
    edges = ((0, 6), (1, 7), (2, 9), (3, 10), (4, 8), (5, 11))
    cells = ((0, 1, 2, 3), (4, 5), (6, 7, 8), (9, 10, 11))
    circuit = XXZCircuit(12, 6, edges, 63)
    plan = ConnectedDefectPlan(circuit, cells, 3)
    assert plan.baseline_available
    assert plan.counts["connected_regions"] == 57
    assert plan.activities == 56
    assert plan.counts["activities"] == 56

    monkeypatch.setattr(connected_module, "ursell", lambda m, edges: 0)
    groups = connected_module.linked_groups(
        [((0,), 1), ((0,), 1)], 1, 2, lambda n: None
    )
    assert len(groups) == 1
    ids, coefficients = groups[0]
    np.testing.assert_array_equal(ids, [[0], [1]])
    np.testing.assert_allclose(coefficients, [1.0, 1.0])


def test_support_default_equivalent_option_guard(monkeypatch):
    base = XXZCircuit(2, 1, ((0, 1),), 1)
    patched = (
        support_module.OPTIONS[0],
        support_module.OPTIONS[0],
        *support_module.OPTIONS[2:],
    )
    monkeypatch.setattr(support_module, "OPTIONS", patched)
    solver = SupportAdjoint(base, ((0,), (1,)), 0, 1)
    assert solver.charges == (0, 1)
    assert solver.last_route is None


def test_support_auto_precision_escalates_at_high_condition():
    circuit = brickwork(6, 2)
    cells = ((0, 1), (2,), (3, 4), (5,))
    angles = np.array(
        [
            [-2.6924278005564775, 0.5230023556541159],
            [-1.6184587964606258, 1.6648156881351754],
            [-2.050632908310952, -1.1765751041807815],
            [-3.0506971143552355, -2.9397786667539463],
            [-0.02071151217691797, -0.20181398683584212],
            [-2.33929069292276, -1.523279707061903],
            [-3.0937226598584044, -0.7472733794734228],
            [0.47672464683147053, -0.4567952920888705],
            [2.1055101450105944, 0.7319361192754679],
            [-1.4697381271636856, 1.954209560041753],
        ]
    )
    weights = np.array([1.0, 0.0, 0.0, 0.0])
    solver = SupportAdjoint(circuit, cells, 0, 3)
    p_double, _, _ = solver.scaled(
        angles, weights, "double", diagnostics=True
    )
    assert p_double[0] > 0.0
    threshold = 1e-9 / np.finfo(float).eps
    assert solver.last_condition[0] > threshold

    logp, loggrad = solver.log_probability_gradient(angles, 0, precision="auto")
    assert solver.last_precision == "extended"
    assert solver.last_condition.shape == (4,)
    assert solver.last_condition[0] > threshold
    assert math.isfinite(logp) and logp < 0.0
    assert loggrad.shape == angles.shape
    assert np.all(np.isfinite(loggrad))
    assert np.max(np.abs(loggrad)) > 0.0

    p_ext, g_ext, scale_ext = solver.scaled(
        angles, weights, "extended", diagnostics=True
    )
    assert abs(logp - (scale_ext + math.log(float(p_ext[0])))) < 1e-8
    np.testing.assert_allclose(
        loggrad, g_ext / p_ext[0], rtol=1e-7, atol=1e-7
    )
