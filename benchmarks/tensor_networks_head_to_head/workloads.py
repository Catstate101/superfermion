"""Deterministic workload catalog and manifest rows for the head-to-head suite."""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np


def brick_gate_list(n: int, layers: int, seed: int = 7) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(int(seed))
    gates: List[Dict[str, Any]] = []
    n = int(n)
    for lay in range(int(layers)):
        rys = [float(rng.uniform(-np.pi, np.pi)) for _ in range(n)]
        rzzs = [(i, float(rng.uniform(-np.pi, np.pi))) for i in range(lay % 2, n - 1, 2)]
        for i, v in enumerate(rys):
            gates.append({"name": "ry", "qubits": [i], "params": [v]})
        for i, v in rzzs:
            gates.append({"name": "rzz", "qubits": [i, i + 1], "params": [v]})
    return gates


def ghz_gate_list(n: int) -> List[Dict[str, Any]]:
    gates: List[Dict[str, Any]] = [{"name": "h", "qubits": [0], "params": []}]
    for i in range(int(n) - 1):
        gates.append({"name": "cx", "qubits": [i, i + 1], "params": []})
    return gates


def qft_gate_list(n: int) -> List[Dict[str, Any]]:
    n = int(n)
    gates: List[Dict[str, Any]] = []
    for j in range(n):
        gates.append({"name": "h", "qubits": [j], "params": []})
        for k in range(j + 1, n):
            phi = 2.0 * math.pi / (2 ** (k - j + 1))
            gates.append({"name": "cp", "qubits": [k, j], "params": [phi]})
    for i in range(n // 2):
        gates.append({"name": "swap", "qubits": [i, n - 1 - i], "params": []})
    return gates


def grid_gate_list(Lx: int, Ly: int, layers: int, seed: int = 11) -> List[Dict[str, Any]]:
    Lx, Ly = int(Lx), int(Ly)
    rng = np.random.default_rng(int(seed))
    n = Lx * Ly
    gates: List[Dict[str, Any]] = []
    for lay in range(int(layers)):
        for q in range(n):
            gates.append({"name": "ry", "qubits": [q], "params": [float(rng.uniform(-np.pi, np.pi))]})
        for x in range(Lx):
            for y in range(Ly - 1):
                if (x + y + lay) % 2 == 0:
                    gates.append({
                        "name": "rzz",
                        "qubits": [x * Ly + y, x * Ly + y + 1],
                        "params": [float(rng.uniform(-np.pi, np.pi))],
                    })
        for x in range(Lx - 1):
            for y in range(Ly):
                if (x + y + lay) % 2 == 1:
                    gates.append({
                        "name": "rzz",
                        "qubits": [x * Ly + y, (x + 1) * Ly + y],
                        "params": [float(rng.uniform(-np.pi, np.pi))],
                    })
    return gates


def make_peps_grid(Lx: int, Ly: int, seed: int, dmax: int = 2):
    """Return nested [x][y] arrays with shape (du, dr, dd, dl, 2)."""
    rng = np.random.default_rng(int(seed))
    Lx, Ly, dmax = int(Lx), int(Ly), int(dmax)
    grid = [[None] * Ly for _ in range(Lx)]
    for x in range(Lx):
        for y in range(Ly):
            du = dmax if x > 0 else 1
            dr = dmax if y < Ly - 1 else 1
            dd = dmax if x < Lx - 1 else 1
            dl = dmax if y > 0 else 1
            shape = (du, dr, dd, dl, 2)
            grid[x][y] = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return grid


def all_gate_sets() -> Dict[str, Dict[str, Any]]:
    return {
        "brick4_n16": {"n": 16, "gates": brick_gate_list(16, 4, seed=7)},
        "brick4_n120": {"n": 120, "gates": brick_gate_list(120, 4, seed=7)},
        "brick4_n200": {"n": 200, "gates": brick_gate_list(200, 4, seed=7)},
        "brick12_n200": {"n": 200, "gates": brick_gate_list(200, 12, seed=7)},
        "brick4_n1000": {"n": 1000, "gates": brick_gate_list(1000, 4, seed=7)},
        "qft_n50": {"n": 50, "gates": qft_gate_list(50)},
        "qft_n100": {"n": 100, "gates": qft_gate_list(100)},
        "qft_n200": {"n": 200, "gates": qft_gate_list(200)},
        "grid_2x2_l4": {"n": 4, "gates": grid_gate_list(2, 2, 4, seed=11)},
        "grid_3x3_l4": {"n": 9, "gates": grid_gate_list(3, 3, 4, seed=11)},
        "grid_4x4_l3": {"n": 16, "gates": grid_gate_list(4, 4, 3, seed=11)},
    }


def _check(metric: str, op: str, tol: float, ref: Any = None) -> Dict[str, Any]:
    d = {"metric": metric, "op": op, "tol": float(tol)}
    if ref is not None:
        d["ref"] = ref
    return d


def _row(
    wid: str,
    family: str,
    op: str,
    lane: str,
    title: str,
    focus_engine: str,
    engines: List[str],
    params: Dict[str, Any],
    checks: List[Dict[str, Any]],
    *,
    kind: str = "performance",
    accuracy_target: Dict[str, Any] | None = None,
    timeout_s: float = 60.0,
    warmup_timeout_s: float = 240.0,
    warmup: int = 2,
    blocks: int = 2,
    samples_per_visit: int = 1,
    notes: str = "",
) -> Dict[str, Any]:
    return {
        "id": wid,
        "family": family,
        "op": op,
        "lane": lane,
        "title": title,
        "focus_engine": focus_engine,
        "engines": list(engines),
        "params": params,
        "checks": checks,
        "accuracy_target": accuracy_target,
        "kind": kind,
        "timeout_s": float(timeout_s),
        "warmup_timeout_s": float(warmup_timeout_s),
        "warmup": int(warmup),
        "blocks": int(blocks),
        "samples_per_visit": int(samples_per_visit),
        "notes": notes,
    }


def build_workloads(refs: Dict[str, Any]) -> List[Dict[str, Any]]:
    r = refs["scalars"]
    rows: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ MPS
    rows.append(_row(
        "mps_brick4_n200", "mps", "mps_circuit_expectation", "native",
        "MPS brick4 circuit <Z0 Zlast>, n=200, bond 64",
        "sf_core", ["sf_core", "aer", "quimb", "tenpy", "itensor"],
        {"n": 200, "layers": 4, "seed": 7, "bond": 64, "gates_key": "brick4_n200"},
        [_check("zz", "abs_diff_le", 1e-6, r["brick4_n200_zz"])],
        timeout_s=60.0, notes="Timed: fresh |0> MPS + apply all prepared gates at bond<=64 + expectation of Z0*Z199 (native query included).",
    ))
    rows.append(_row(
        "mps_brick12_n200", "mps", "mps_circuit_expectation", "native",
        "MPS brick12 stress circuit <Z0 Zlast>, n=200, bond 64",
        "sf_core", ["sf_core", "aer", "itensor"],
        {"n": 200, "layers": 12, "seed": 7, "bond": 64, "gates_key": "brick12_n200"},
        [_check("zz", "abs_diff_le", 1e-6, r["brick12_n200_zz"])],
        timeout_s=120.0, notes="quimb and tenpy not measured here (preliminary probes exceeded session budget); documented as not measured.",
    ))
    rows.append(_row(
        "mps_brick4_n1000", "mps", "mps_circuit_expectation", "native",
        "MPS brick4 width ladder <Z0 Zlast>, n=1000, bond 64",
        "sf_core", ["sf_core", "aer"],
        {"n": 1000, "layers": 4, "seed": 7, "bond": 64, "gates_key": "brick4_n1000"},
        [_check("zz", "abs_diff_le", 1e-6, r["brick4_n1000_zz"])],
        timeout_s=60.0,
    ))
    for n in (50, 100, 200):
        rows.append(_row(
            f"mps_qft_n{n}", "mps", "mps_circuit_expectation", "native",
            f"MPS QFT <Z0>, <Z0 Zlast>, n={n}, bond 64",
            "sf_core", ["sf_core", "aer"],
            {"n": n, "bond": 64, "gates_key": f"qft_n{n}", "circuit_kind": "qft"},
            [_check("zz", "abs_le", 1e-2), _check("z0", "abs_le", 1e-2)],
            timeout_s=60.0, accuracy_target={"metric": "zz", "op": "abs_le", "tol": 1e-2},
            notes="QFT|0> has uniform amplitudes; exact single-qubit and two-qubit endpoint Z expectations are 0. Checks bound truncation bias.",
        ))

    rows.append(_row(
        "mps_additive_brick4_n120", "mps", "mps_circuit_expectation", "native_additive",
        "Additive Python MPS brick4 <Z0 Zlast>, n=120, bond 64",
        "sf_additive", ["sf_additive", "quimb"],
        {"n": 120, "layers": 4, "seed": 7, "bond": 64, "gates_key": "brick4_n120"},
        [_check("zz", "abs_diff_le", 1e-6, r["brick4_n120_zz"])],
        timeout_s=120.0,
    ))

    # ------------------------------------------------------- MPS bond TVD
    tvd_engines = ["sf_core", "sf_additive", "aer", "quimb", "tenpy", "itensor"]
    for chi in (2, 4, 8):
        perf = chi in (4, 8)
        checks = [
            # chi=2 is a physically lossy cap: unrenormalized truncated MPS
            # states (Superfermion, quimb) keep norm_sq < 1 (0.992288), while
            # aer/tenpy renormalize; require >=99% retained norm there.
            # chi=4/8 are exact and must be normalized to 1e-5.
            _check("norm_sq", "abs_diff_le", 1e-5, 1.0)
            if perf
            else _check("norm_sq", "ge", 0.99),
            _check("tvd", "le", 1e-3 if perf else 0.25),
        ]
        rows.append(_row(
            f"mps_bond_tvd_n16_chi{chi}", "mps", "mps_bond_tvd", "native_bond_sweep",
            f"MPS brick4 n=16 dense TVD vs exact at chi={chi}",
            "sf_core", tvd_engines,
            {"n": 16, "layers": 4, "seed": 7, "chi": chi, "gates_key": "brick4_n16",
             "ref_file": "refs/brick4_n16_ref.bin"},
            checks,
            kind="performance" if perf else "accuracy_sweep",
            accuracy_target={"metric": "tvd", "op": "le", "tol": 1e-3},
            timeout_s=120.0, warmup_timeout_s=300.0,
            blocks=3 if perf else 2,
            notes="Timed: fresh |0> state + capped gate applications + extraction of all 2^16 amplitudes + TVD vs precomputed exact probabilities. chi=2 is an accuracy-characterization cap (physically lossy): frameworks differ in whether truncation is renormalized (SF/quimb keep norm_sq=0.992288, aer/tenpy ~1), TVD is computed on normalized probabilities; chi=4/8 are exact at brick depth 4 (max rank 4 per cut) and require norm_sq=1 within 1e-5.",
        ))

    # ------------------------------------------------ MPS bond exp sweep
    for chi in (8, 16, 32, 64):
        rows.append(_row(
            f"mps_bond_exp_n200_chi{chi}", "mps", "mps_bond_expectation", "native_bond_sweep",
            f"MPS brick12 n=200 <Z0 Zlast> bond sweep chi={chi}",
            "sf_core", ["sf_core", "aer", "itensor"],
            {"n": 200, "layers": 12, "seed": 7, "bond": chi, "gates_key": "brick12_n200"},
            [_check("zz", "abs_le", 1.000001)],
            kind="accuracy_sweep",
            accuracy_target={"metric": "zz", "op": "abs_diff_le", "tol": 1e-6, "ref": r["brick12_n200_zz"]},
            timeout_s=120.0, warmup_timeout_s=300.0,
            notes="Accuracy-vs-cap sweep on a bond-64-converged reference; check is a finiteness/bound sanity gate, accuracy_target drives time-to-target table.",
        ))

    # ------------------------------------------------------------- MPO
    heis64_eng = ["sf_additive", "quimb", "tenpy"]
    rows.append(_row(
        "mpo_heis_build_n64", "mpo", "mpo_build", "specialized",
        "Specialized Heisenberg MPO build, n=64",
        "sf_additive", heis64_eng,
        {"n": 64, "builder": "heisenberg", "terms_kind": "heisenberg", "coupling": 0.25},
        [_check("expectation", "abs_diff_le", 1e-6, 15.75)],
        timeout_s=60.0, notes="Timed: native specialized builder call only. Metric: <0...0|H|0...0> computed outside the timer.",
    ))
    rows.append(_row(
        "mpo_heis_expect_n64", "mpo", "mpo_expect", "specialized",
        "Specialized Heisenberg MPO expectation on |0...0>, n=64",
        "sf_additive", heis64_eng,
        {"n": 64, "builder": "heisenberg", "terms_kind": "heisenberg", "coupling": 0.25},
        [_check("expectation", "abs_diff_le", 1e-6, 15.75)],
        timeout_s=60.0, notes="Prepared MPO and product state outside timer; timed expectation query only.",
    ))
    rows.append(_row(
        "mpo_heis_apply_n32", "mpo", "mpo_apply", "specialized",
        "Specialized Heisenberg MPO apply+compress cap 32, n=32",
        "sf_additive", heis64_eng,
        {"n": 32, "builder": "heisenberg", "terms_kind": "heisenberg", "coupling": 0.25,
         "max_bond": 32, "cutoff": 1e-14},
        [_check("overlap", "abs_diff_le", 1e-6, 7.75)],
        timeout_s=60.0, notes="Timed: fresh |0...0> MPS + apply MPO + truncate to bond<=32 cutoff<=1e-14. Metric: <0...0|H|0...0> overlap of result.",
    ))
    gen_eng = ["sf_additive", "quimb", "itensor"]
    rows.append(_row(
        "mpo_generic_heis_build_n32", "mpo", "mpo_build", "generic_builder",
        "Generic Pauli-sum Heisenberg MPO build, n=32",
        "sf_additive", gen_eng,
        {"n": 32, "builder": "pauli_terms", "terms_kind": "heisenberg", "coupling": 0.25},
        [_check("expectation", "abs_diff_le", 1e-6, 7.75)],
        timeout_s=60.0, warmup_timeout_s=300.0,
        notes="SF MPO.from_pauli_terms (TT-SVD) vs quimb direct-sum MPO_product_operator vs ITensor OpSum->MPO. Timed: construction only; metric computed outside timer.",
    ))
    rows.append(_row(
        "mpo_generic_heis_expect_n32", "mpo", "mpo_expect", "generic_builder",
        "Generic Pauli-sum Heisenberg MPO expectation, n=32",
        "sf_additive", gen_eng,
        {"n": 32, "builder": "pauli_terms", "terms_kind": "heisenberg", "coupling": 0.25},
        [_check("expectation", "abs_diff_le", 1e-6, 7.75)],
        timeout_s=60.0, warmup_timeout_s=300.0,
    ))
    rows.append(_row(
        "mpo_generic_heis_apply_n24", "mpo", "mpo_apply", "generic_builder",
        "Generic Pauli-sum Heisenberg MPO apply+compress cap 32, n=24",
        "sf_additive", gen_eng,
        {"n": 24, "builder": "pauli_terms", "terms_kind": "heisenberg", "coupling": 0.25,
         "max_bond": 32, "cutoff": 1e-14},
        [_check("overlap", "abs_diff_le", 1e-6, 5.75)],
        timeout_s=180.0, warmup_timeout_s=300.0,
    ))
    rows.append(_row(
        "mpo_generic_tfim_build_n32", "mpo", "mpo_build", "generic_builder",
        "Generic Pauli-sum TFIM MPO build, n=32",
        "sf_additive", gen_eng,
        {"n": 32, "builder": "pauli_terms", "terms_kind": "tfim", "zz": 1.0, "x": 0.5},
        [_check("expectation", "abs_diff_le", 1e-6, 31.0)],
        timeout_s=60.0, warmup_timeout_s=300.0,
    ))

    # ------------------------------------------------------------- TTN
    ttn_eng = ["sf_additive", "itensor_ttn"]
    rows.append(_row(
        "ttn_gate_brick4_n16", "ttn", "ttn_gate", "native",
        "Native TTN brick4 gate circuit, n=16, bond<=16",
        "sf_additive", ttn_eng,
        {"n": 16, "layers": 4, "seed": 7, "bond": 16, "gates_key": "brick4_n16"},
        [_check("z0", "abs_diff_le", 1e-6, r["brick4_n16_z0"])],
        timeout_s=60.0, warmup_timeout_s=300.0,
        notes="Timed: fresh product TTN + apply all gates with bond cap 16. Metric: <Z0> query outside timer.",
    ))
    rows.append(_row(
        "ttn_from_dense_brick4_n16", "ttn", "ttn_from_dense", "native",
        "Native TTN from dense exact n=16 state, bond<=16",
        "sf_additive", ttn_eng,
        {"n": 16, "seed": 7, "bond": 16, "gates_key": "brick4_n16"},
        [_check("z0", "abs_diff_le", 1e-6, r["brick4_n16_z0"])],
        timeout_s=60.0, warmup_timeout_s=300.0,
        notes="ITensorNetworks 0.22.0 dense TTN constructor is known broken and is reported as not_offered.",
    ))
    rows.append(_row(
        "ttn_contract_n16", "ttn", "ttn_contract", "native",
        "Native TTN contract to dense statevector, n=16, bond<=16",
        "sf_additive", ttn_eng,
        {"n": 16, "layers": 4, "seed": 7, "bond": 16, "gates_key": "brick4_n16",
         "ref_file": "refs/brick4_n16_ref.bin"},
        [_check("fidelity", "ge", 1.0 - 1e-6), _check("rel_norm_error", "le", 1e-6)],
        timeout_s=120.0, warmup_timeout_s=300.0,
        notes="Prepared TTN outside timer; timed full contraction to little-endian statevector.",
    ))
    rows.append(_row(
        "ttn_expect_z0_n16", "ttn", "ttn_expect", "native",
        "Native TTN <Z0> query, n=16, bond<=16",
        "sf_additive", ttn_eng,
        {"n": 16, "layers": 4, "seed": 7, "bond": 16, "gates_key": "brick4_n16"},
        [_check("z0", "abs_diff_le", 1e-6, r["brick4_n16_z0"])],
        timeout_s=60.0, warmup_timeout_s=300.0,
        notes="Prepared TTN outside timer; timed Z0 expectation query (ITensor copy outside timer because expect mutates).",
    ))
    gen3 = ["sf_generic", "quimb_generic", "tensornetwork"]
    rows.append(_row(
        "generic_ttn_contract_n12", "ttn", "generic_contract", "generic_contraction",
        "Generic labeled tensor-network contraction: TTN n=12",
        "sf_generic", gen3,
        {"network": "generic_ttn12"},
        [_check("fidelity", "ge", 1.0 - 1e-6), _check("rel_norm_error", "le", 1e-6)],
        timeout_s=60.0,
        notes="Timed: construct framework tensors/edges from prepared labeled arrays + contract to full output statevector.",
    ))

    # ------------------------------------------------------------ PEPS 2D
    peps_eng = ["sf_additive", "quimb"]
    rows.append(_row(
        "peps2d_grid_norm_3x3", "peps2d", "peps_grid_norm", "native",
        "Identical random PEPS grid 3x3 d=2: norm",
        "sf_additive", peps_eng,
        {"grid_key": "grid3x3", "Lx": 3, "Ly": 3},
        [_check("norm", "rel_diff_le", 1e-6, r["peps3x3_norm"])],
        timeout_s=60.0,
        notes="Same grid arrays loaded by both engines; timed norm query on a fresh wrapper object prepared outside timer. quimb contraction max_bond=16.",
    ))
    rows.append(_row(
        "peps2d_grid_expect_z_3x3", "peps2d", "peps_grid_expect", "native",
        "Identical random PEPS grid 3x3 d=2: normalized <Z_center>",
        "sf_additive", peps_eng,
        {"grid_key": "grid3x3", "Lx": 3, "Ly": 3, "site": 4},
        [_check("z", "abs_diff_le", 1e-6, r["peps3x3_z4"])],
        timeout_s=60.0,
        notes="quimb local_expectation max_bond=16, optimize=auto (validated exact at d=2 in preliminary probes).",
    ))
    rows.append(_row(
        "peps2d_grid_norm_4x4", "peps2d", "peps_grid_norm", "native",
        "Identical random PEPS grid 4x4 d=2: norm",
        "sf_additive", peps_eng,
        {"grid_key": "grid4x4", "Lx": 4, "Ly": 4},
        [_check("norm", "rel_diff_le", 1e-6, r["peps4x4_norm"])],
        timeout_s=60.0,
    ))
    rows.append(_row(
        "peps2d_grid_expect_z_4x4", "peps2d", "peps_grid_expect", "native",
        "Identical random PEPS grid 4x4 d=2: normalized <Z_center>",
        "sf_additive", peps_eng,
        {"grid_key": "grid4x4", "Lx": 4, "Ly": 4, "site": 10},
        [_check("z", "abs_diff_le", 1e-6, r["peps4x4_z10"])],
        timeout_s=60.0,
    ))
    rows.append(_row(
        "peps2d_circuit_2x2_l4", "peps2d", "peps_circuit", "native",
        "PEPS 2x2 grid circuit (4 layers) statevector, cap 16",
        "sf_additive", peps_eng,
        {"Lx": 2, "Ly": 2, "max_bond": 16, "cutoff": 1e-16,
         "gates_key": "grid_2x2_l4", "ref_file": "refs/grid_2x2_l4_ref.bin"},
        [_check("fidelity", "ge", 1.0 - 1e-6), _check("tvd", "le", 1e-3),
         _check("norm_sq", "abs_diff_le", 1e-5, 1.0)],
        timeout_s=60.0,
        notes="Timed: fresh product PEPS + apply prepared grid gates with bond cap + to_statevector extraction; TVD/fidelity computed outside timer.",
    ))
    for chi in (2, 4, 8):
        sweep = chi != 8
        if chi == 2:
            # Physically lossy cap: truncated PEPS states are not renormalized
            # identically across engines (SF retains norm_sq~0.624, quimb
            # ~1.007); require a non-collapsed norm and a loose TVD bound.
            checks = [
                _check("norm_sq", "ge", 0.5),
                _check("tvd", "le", 0.25),
            ]
        else:
            checks = [_check("norm_sq", "abs_diff_le", 1e-5, 1.0)]
        if not sweep:
            checks += [_check("fidelity", "ge", 1.0 - 1e-6), _check("tvd", "le", 1e-3)]
        rows.append(_row(
            f"peps2d_circuit_3x3_l4_chi{chi}", "peps2d", "peps_circuit", "native_bond_sweep",
            f"PEPS 3x3 grid circuit (4 layers) statevector, cap {chi}",
            "sf_additive", peps_eng,
            {"Lx": 3, "Ly": 3, "max_bond": chi, "cutoff": 1e-16,
             "gates_key": "grid_3x3_l4", "ref_file": "refs/grid_3x3_l4_ref.bin"},
            checks,
            kind="accuracy_sweep" if sweep else "performance",
            accuracy_target={"metric": "tvd", "op": "le", "tol": 1e-3},
            timeout_s=120.0,
            notes=(
                "chi=2 cap is physically lossy (norm and TVD differ between engines); "
                "chi=4/8 are exact on this 3x3 depth-4 circuit."
                if sweep
                else "Timed: fresh product PEPS + prepared grid gates with bond cap + statevector extraction."
            ),
        ))
    rows.append(_row(
        "peps2d_circuit_4x4_l3_chi8", "peps2d", "peps_circuit", "native_bond_sweep",
        "PEPS 4x4 grid circuit (3 layers) statevector, cap 8",
        "sf_additive", peps_eng,
        {"Lx": 4, "Ly": 4, "max_bond": 8, "cutoff": 1e-16,
         "gates_key": "grid_4x4_l3", "ref_file": "refs/grid_4x4_l3_ref.bin"},
        [_check("norm_sq", "abs_diff_le", 1e-5, 1.0)],
        kind="accuracy_sweep",
        accuracy_target={"metric": "tvd", "op": "le", "tol": 1e-3},
        timeout_s=180.0, warmup_timeout_s=300.0,
    ))
    rows.append(_row(
        "generic_peps_contract_3x3", "peps2d", "generic_contract", "generic_contraction",
        "Generic labeled tensor-network contraction: PEPS 3x3 d=2",
        "sf_generic", gen3,
        {"network": "generic_peps3x3"},
        [_check("fidelity", "ge", 1.0 - 1e-6), _check("rel_norm_error", "le", 1e-6)],
        timeout_s=120.0,
    ))

    # ---------------------------------------------------------- PEPS 3D
    rows.append(_row(
        "peps3d_random_norm_2x2x2", "peps3d", "peps3d_norm", "solo",
        "PEPS3D random 2x2x2 d=2: norm (solo)",
        "sf_additive", ["sf_additive"],
        {},
        [_check("norm", "abs_diff_le", 1e-6, r["peps3d_norm"])],
        kind="solo", timeout_s=60.0,
        notes="Only Superfermion offers a native PEPS3D class in this matrix; no peer engine to compare.",
    ))
    rows.append(_row(
        "peps3d_random_dense_2x2x2", "peps3d", "peps3d_dense", "solo",
        "PEPS3D random 2x2x2 d=2: to_statevector (solo)",
        "sf_additive", ["sf_additive"],
        {"ref_file": "refs/peps3d_ref.bin"},
        [_check("fidelity", "ge", 1.0 - 1e-6), _check("rel_norm_error", "le", 1e-6)],
        kind="solo", timeout_s=60.0,
    ))
    rows.append(_row(
        "peps3d_random_expect_z0_2x2x2", "peps3d", "peps3d_expect", "solo",
        "PEPS3D random 2x2x2 d=2: <Z0> (solo)",
        "sf_additive", ["sf_additive"],
        {"site": 0},
        [_check("z0", "abs_diff_le", 1e-6, r["peps3d_z0"])],
        kind="solo", timeout_s=60.0,
    ))
    rows.append(_row(
        "generic_peps3d_contract_2x2x2", "peps3d", "generic_contract", "generic_contraction",
        "Generic labeled tensor-network contraction: PEPS3D 2x2x2 d=2",
        "sf_generic", gen3,
        {"network": "generic_peps3d"},
        [_check("fidelity", "ge", 1.0 - 1e-6), _check("rel_norm_error", "le", 1e-6)],
        timeout_s=120.0,
    ))

    # -------------------------------------------------------------- MERA
    mera_eng = ["sf_additive", "quimb"]
    rows.append(_row(
        "mera_build_n8_d2", "mera", "mera_build", "native",
        "MERA random constructor n=8 bond=2 (native RNG, not instance-matched)",
        "sf_additive", mera_eng,
        {"n": 8, "bond": 2, "seed": 5},
        [_check("norm_sq", "abs_diff_le", 1e-6, 1.0)],
        timeout_s=60.0,
        notes="Each engine builds its own normalized random MERA from seed 5 (different RNG streams); norm^2 sanity check only.",
    ))
    rows.append(_row(
        "mera_norm_n8_d2", "mera", "mera_norm", "native",
        "MERA norm n=8 bond=2 (native RNG instances)",
        "sf_additive", mera_eng,
        {"n": 8, "bond": 2, "seed": 5},
        [_check("norm", "abs_diff_le", 1e-6, 1.0)],
        timeout_s=60.0,
        notes="Fresh native MERA constructed outside timer per sample; timed norm query.",
    ))
    rows.append(_row(
        "mera_expect_z0_n8_d2", "mera", "mera_expect", "native",
        "MERA <Z0> n=8 bond=2 (native RNG instances)",
        "sf_additive", mera_eng,
        {"n": 8, "bond": 2, "seed": 5},
        [_check("z0_dense_absdiff", "le", 1e-6)],
        timeout_s=60.0,
        notes="Different random instances across engines; correctness gate compares native expectation with that engine's own dense statevector expectation.",
    ))
    rows.append(_row(
        "mera_dense_n16_d2", "mera", "mera_dense", "native",
        "MERA dense statevector n=16 bond=2 (native RNG instances)",
        "sf_additive", mera_eng,
        {"n": 16, "bond": 2, "seed": 5},
        [_check("norm_sq", "abs_diff_le", 1e-6, 1.0)],
        timeout_s=60.0,
        notes="Timed dense contraction; quimb to_dense and SF to_statevector (normalized to 1).",
    ))
    rows.append(_row(
        "mera_expect_z0_n16_d2", "mera", "mera_expect", "native",
        "MERA <Z0> n=16 bond=2 (native RNG instances)",
        "sf_additive", mera_eng,
        {"n": 16, "bond": 2, "seed": 5},
        [_check("z0_dense_absdiff", "le", 1e-6)],
        timeout_s=60.0,
        notes="SF additive expectation/norm at n=16 contracts the 120-distinct-index double-layer network via the integer-labeled general contraction planner (62-index string-subscript limit lifted); correctness gate compares against dense statevector expectation.",
    ))
    rows.append(_row(
        "generic_mera_contract_n8", "mera", "generic_contract", "generic_contraction",
        "Generic labeled tensor-network contraction: MERA n=8 d=2",
        "sf_generic", gen3,
        {"network": "generic_mera8"},
        [_check("fidelity", "ge", 1.0 - 1e-6), _check("rel_norm_error", "le", 1e-6)],
        timeout_s=60.0,
    ))

    # --------------------------------------------------------------- MCM
    mcm_eng = ["sf_core", "aer", "pennylane", "cirq"]
    rows.append(_row(
        "mcm_teleport_m4", "mcm", "mcm", "native_mcm",
        "MCM teleportation chain m=4 (n=12), 50 shots",
        "sf_core", mcm_eng,
        {"case": "teleport", "m": 4, "n": 12, "shots": 50, "seed": 5, "bond": 64},
        [_check("all_correct", "eq_bool", 0.0, True)],
        timeout_s=120.0, warmup=1, blocks=2, samples_per_visit=1,
        notes="Timed includes fresh circuit/qnode construction + execution + sampling/counts retrieval per sample; bit check outside timer.",
    ))
    rows.append(_row(
        "mcm_repcode_d3", "mcm", "mcm", "native_mcm",
        "MCM repetition code d=3, 4 error patterns, 50 shots each",
        "sf_core", mcm_eng,
        {"case": "repcode", "n": 12, "shots": 50, "seed": 5, "bond": 64},
        [_check("all_correct", "eq_bool", 0.0, True)],
        timeout_s=180.0, warmup=1, blocks=2, samples_per_visit=1,
        notes="Timed sum over 4 error patterns (none, X0, X1, X2): each build+run+counts retrieval included.",
    ))
    rows.append(_row(
        "mcm_mbqc_n17", "mcm", "mcm", "native_mcm",
        "MCM one-way MBQC wire N=17, 50 shots",
        "sf_core", mcm_eng,
        {"case": "mbqc", "n": 17, "shots": 50, "seed": 5, "bond": 64},
        [_check("all_correct", "eq_bool", 0.0, True)],
        timeout_s=180.0, warmup=1, blocks=2, samples_per_visit=1,
    ))
    rows.append(_row(
        "mcm_teleport_mps_n120_m40", "mcm", "mcm", "native_mcm_mps",
        "MCM teleportation chain m=40 (n=120), MPS bond 64, 64 shots",
        "sf_core", ["sf_core", "aer"],
        {"case": "teleport_mps", "m": 40, "n": 120, "shots": 64, "seed": 5, "bond": 64},
        [_check("all_correct", "eq_bool", 0.0, True)],
        timeout_s=180.0, warmup=1, blocks=2, samples_per_visit=1,
        notes="SF native MPS MCM vs Aer matrix_product_state max_bond_dimension=64; full construction+run+counts inside timer.",
    ))

    return rows
