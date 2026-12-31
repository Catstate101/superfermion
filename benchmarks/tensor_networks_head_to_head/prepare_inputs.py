"""Prepare deterministic inputs, reference values, and the pre-registered manifest."""

from __future__ import annotations

import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import common as C
import workloads as W


def sf_circuit_from_gates(sf, n: int, gates: List[Dict[str, Any]]):
    c = sf.Circuit(int(n))
    for g in gates:
        name = g["name"].lower()
        q = g["qubits"]
        p = g.get("params", [])
        if name == "h":
            c = c.h(q[0])
        elif name == "x":
            c = c.x(q[0])
        elif name == "z":
            c = c.z(q[0])
        elif name == "ry":
            c = c.ry(float(p[0]), q[0])
        elif name == "rzz":
            c = c.rzz(float(p[0]), q[0], q[1])
        elif name in ("cx", "cnot"):
            c = c.cnot(q[0], q[1])
        elif name in ("cp", "cphase"):
            c = c.cp(float(p[0]), q[0], q[1])
        elif name == "swap":
            c = c.swap(q[0], q[1])
        else:
            raise ValueError(f"unsupported SF circuit gate {name!r}")
    return c


def sf_core_expect(n: int, gates, bond: int) -> float:
    import superfermion as sf

    c = sf_circuit_from_gates(sf, n, gates)
    ir = c.to_ir()
    st = ir.simulate_to_state("mps", "cpu", int(bond))
    obs = [([3] + [0] * (n - 2) + [3], 1.0, 0.0)]
    return float(st.expectation(obs))


def contract_generic(engine: str, tensors: List[List[Any]], out_inds: List[str]) -> np.ndarray:
    if engine == "sf_generic":
        from superfermion.tensor_networks import TensorNetwork

        net = TensorNetwork()
        for i, (_, arr, labels) in enumerate(tensors):
            net.add_tensor(i, arr, labels)
        return np.asarray(net.contract(output_inds=out_inds), dtype=np.complex128)
    if engine == "quimb_generic":
        import quimb.tensor as qtn

        qts = []
        labels = []
        for _, _, inds in tensors:
            for ix in inds:
                if ix not in labels:
                    labels.append(ix)
        lmap = {lab: f"i{k}" for k, lab in enumerate(labels)}
        for i, (_, arr, inds) in enumerate(tensors):
            qts.append(qtn.Tensor(np.asarray(arr), inds=[lmap[ix] for ix in inds], tags=[str(i)]))
        qnet = qtn.TensorNetwork(qts)
        return np.asarray(qnet.to_dense([lmap[ix] for ix in out_inds], optimize="auto"), dtype=np.complex128)
    if engine == "tensornetwork":
        import tensornetwork as tn

        nodes = []
        edges = {}
        for _, arr, inds in tensors:
            node = tn.Node(np.asarray(arr, dtype=np.complex128))
            nodes.append(node)
            for axis, ix in enumerate(inds):
                if ix in edges:
                    tn.connect(edges[ix], node[axis])
                else:
                    edges[ix] = node[axis]
        res = tn.contractors.auto(nodes, output_edge_order=[edges[ix] for ix in out_inds])
        return np.asarray(res.tensor, dtype=np.complex128)
    raise ValueError(engine)


def write_generic_network(
    key: str,
    name: str,
    tensors,
    output_inds,
    ref_little: np.ndarray,
    n: int,
    checks: Dict[str, Any],
) -> None:
    str_tensors, str_out = C.stringify_labeled(tensors, output_inds)
    gen_dir = C.INPUTS_DIR / "generic"
    gen_dir.mkdir(parents=True, exist_ok=True)
    npz = {}
    labels = []
    for i, (_, arr, inds) in enumerate(str_tensors):
        arr = np.asarray(arr, dtype=np.complex128)
        npz[f"a{i}"] = arr
        labels.append(inds)
    np.savez(gen_dir / f"{key}.npz", **npz)
    ref_out = np.asarray(ref_little, dtype=np.complex128).reshape(-1)[C.rev_idx(n)]
    ref_rel = f"refs/{key}_ref.bin"
    (C.INPUTS_DIR / "refs").mkdir(parents=True, exist_ok=True)
    ref_out.astype("<c16").tofile(C.INPUTS_DIR / ref_rel)
    meta = {
        "key": key,
        "name": name,
        "n_qubits": int(n),
        "num_tensors": len(str_tensors),
        "labels": labels,
        "output_inds": str_out,
        "ref_file": ref_rel,
    }
    C.save_json(gen_dir / f"{key}.json", meta)
    checks[key] = {}
    for eng in ("sf_generic", "quimb_generic", "tensornetwork"):
        out = contract_generic(eng, str_tensors, str_out).reshape(-1)
        fid = C.normalized_fidelity(ref_out, out)
        rne = C.relative_norm_error(ref_out, out)
        checks[key][eng] = {"fidelity": fid, "rel_norm_error": rne}
        if fid < 1.0 - 1e-6 or rne > 1e-6:
            raise RuntimeError(f"generic input cross-check failed for {key}/{eng}: fid={fid}, rne={rne}")


def main() -> None:
    import superfermion as sf
    from superfermion.tensor_networks import MERA, PEPS, PEPS3D, TTN

    if C.INPUTS_DIR.exists():
        shutil.rmtree(C.INPUTS_DIR)
    for sub in ("gates", "refs", "grids", "generic"):
        (C.INPUTS_DIR / sub).mkdir(parents=True, exist_ok=True)

    # ---- gate sets -------------------------------------------------------
    gate_sets = W.all_gate_sets()
    for key, payload in gate_sets.items():
        C.save_json(C.INPUTS_DIR / "gates" / f"{key}.json", payload)

    # ---- dense exact refs for n<=16 -------------------------------------
    scalars: Dict[str, float] = {}
    exact_states: Dict[str, np.ndarray] = {}
    for key in ("brick4_n16", "grid_2x2_l4", "grid_3x3_l4", "grid_4x4_l3"):
        n = int(gate_sets[key]["n"])
        vec = C.gate_list_dense(n, gate_sets[key]["gates"])
        exact_states[key] = vec
        ref_rel = "refs/brick4_n16_ref.bin" if key == "brick4_n16" else f"refs/{key}_ref.bin"
        vec.reshape(-1).astype("<c16").tofile(C.INPUTS_DIR / ref_rel)
        if key == "brick4_n16":
            p = C.probs_from_little(vec)
            scalars["brick4_n16_z0"] = C.z_from_little_probs(p, 0)
            scalars["brick4_n16_zz"] = C.zz_from_little_probs(p, 0, n - 1)

    # ---- MPS circuit expectation refs -----------------------------------
    convergence: Dict[str, Any] = {}
    for key, n in (("brick4_n120", 120), ("brick4_n200", 200), ("brick12_n200", 200), ("brick4_n1000", 1000)):
        gates = gate_sets[key]["gates"]
        v64 = sf_core_expect(n, gates, 64)
        v128 = sf_core_expect(n, gates, 128)
        convergence[key] = {"bond64": v64, "bond128": v128, "absdiff": abs(v64 - v128)}
        scalars[f"{key}_zz"] = v128
        print(f"[ref] {key}: cap64={v64:.15g} cap128={v128:.15g} diff={abs(v64-v128):.3e}", flush=True)
    if convergence["brick12_n200"]["absdiff"] > 1e-6:
        print("[warn] brick12_n200 cap64 vs cap128 differs > 1e-6", flush=True)

    # ---- PEPS grids (identical arrays for native norm/expect + generic) --
    import quimb as qu
    import quimb.tensor as qtn
    from superfermion.tensor_networks import PEPS as _PEPS

    def make_peps_grid(Lx, Ly, seed, dmax=2):
        rng = np.random.default_rng(int(seed))
        g = [[None] * Ly for _ in range(Lx)]
        for x in range(Lx):
            for y in range(Ly):
                du = dmax if x > 0 else 1
                dr = dmax if y < Ly - 1 else 1
                dd = dmax if x < Lx - 1 else 1
                dl = dmax if y > 0 else 1
                shape = (du, dr, dd, dl, 2)
                g[x][y] = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        return g

    grid_checks: Dict[str, Any] = {}
    grid_specs = [
        ("grid3x3", 3, 3, 21, 4),
        ("grid4x4", 4, 4, 22, 10),
    ]
    grid_objs: Dict[str, Any] = {}
    for gkey, Lx, Ly, seed, site in grid_specs:
        grid = make_peps_grid(Lx, Ly, seed)
        npz = {f"a_{x}_{y}": np.ascontiguousarray(grid[x][y], dtype=np.complex128)
               for x in range(Lx) for y in range(Ly)}
        np.savez(C.INPUTS_DIR / "grids" / f"{gkey}.npz", **npz)
        C.save_json(C.INPUTS_DIR / "grids" / f"{gkey}.json", {"grid_key": gkey, "Lx": Lx, "Ly": Ly, "seed": seed, "site": site})
        pg = _PEPS.from_grid(grid)
        grid_objs[gkey] = pg
        nrm = float(pg.norm())
        obs = "".join("Z" if q == site else "I" for q in range(Lx * Ly))
        zval = C.real_scalar(pg.expectation(obs))
        # Independent quimb contraction cross-check (exact at d=2 / max_bond=16).
        qgrid = [[np.transpose(grid[x][y], (2, 1, 0, 3, 4)) for y in range(Ly)] for x in range(Lx)]
        pqg = qtn.PEPS(qgrid)
        qnrm = C.real_scalar(pqg.norm())
        qz = C.real_scalar(pqg.local_expectation(
            qu.pauli("Z"), where=[(site // Ly, site % Ly)], max_bond=16, optimize="auto"
        ))
        rel = abs(qnrm - nrm) / max(abs(nrm), 1e-12)
        dz = abs(qz - zval)
        grid_checks[gkey] = {
            "Lx": Lx, "Ly": Ly, "seed": seed, "site": site,
            "norm": nrm, "quimb_norm": qnrm, "norm_rel_diff": rel,
            "z": zval, "quimb_z": qz, "z_absdiff": dz,
        }
        if rel > 1e-6 or dz > 1e-6:
            raise RuntimeError(f"PEPS grid cross-check failed for {gkey}: rel={rel}, dz={dz}")
        scalars[f"peps{Lx}x{Ly}_norm"] = nrm
        scalars[f"peps{Lx}x{Ly}_z{site}"] = zval
        print(f"[grid] {gkey}: norm={nrm:.12g} (quimb rel {rel:.2e}) Z{site}={zval:.12g} (quimb dz {dz:.2e})", flush=True)

    # ---- PEPS3D exact references ----------------------------------------
    p3 = PEPS3D.random_peps(2, 2, 2, 2, seed=7)
    p3_vec = np.asarray(p3.to_statevector(), dtype=np.complex128).reshape(-1)
    p3_norm = float(p3.norm())
    p3_z0 = C.real_scalar(p3.expectation("Z" + "I" * 7))
    p3_dense_norm = float(np.linalg.norm(p3_vec))
    p3_dense_z0 = C.z_from_little_probs(C.probs_from_little(p3_vec), 0)
    if abs(p3_norm - p3_dense_norm) > 1e-6 or abs(p3_z0 - p3_dense_z0) > 1e-6:
        raise RuntimeError(
            f"PEPS3D self cross-check failed: norm {p3_norm} vs {p3_dense_norm}, "
            f"z0 {p3_z0} vs {p3_dense_z0}"
        )
    scalars["peps3d_norm"] = p3_norm
    scalars["peps3d_z0"] = p3_z0
    p3_vec.astype("<c16").tofile(C.INPUTS_DIR / "refs" / "peps3d_ref.bin")
    print(f"[peps3d] norm={p3_norm:.12g} z0={p3_z0:.12g}", flush=True)

    # ---- generic labeled tensor networks ---------------------------------
    generic_checks: Dict[str, Any] = {}
    vec12 = C.gate_list_dense(12, W.brick_gate_list(12, 4, seed=7))
    ttn12 = TTN.from_statevector(vec12, 12, max_bond=64, cutoff=1e-14)
    fid_ttn12 = C.normalized_fidelity(vec12, ttn12.to_statevector())
    if fid_ttn12 < 1.0 - 1e-6:
        raise RuntimeError(f"TTN12 decomposition is lossy: fidelity={fid_ttn12}")
    tens12, out12 = C.ttn_labeled(ttn12)
    write_generic_network("generic_ttn12", "ttn_brick4_n12", tens12, out12, vec12, 12, generic_checks)

    tens9, out9 = C.peps_labeled(grid_objs["grid3x3"])
    write_generic_network("generic_peps3x3", "peps_grid_3x3_seed21", tens9, out9,
                          np.asarray(grid_objs["grid3x3"].to_statevector()), 9, generic_checks)

    tens3d, out3d = C.peps3d_labeled(p3)
    write_generic_network("generic_peps3d", "peps3d_random_2x2x2_seed7", tens3d, out3d, p3_vec, 8, generic_checks)

    mera8 = MERA.random(8, 2, seed=5)
    vmera8 = np.asarray(mera8.to_statevector(), dtype=np.complex128).reshape(-1)
    tensm, outm = C.mera_labeled(mera8)
    write_generic_network("generic_mera8", "mera_random_n8_d2_seed5", tensm, outm, vmera8, 8, generic_checks)
    print("[generic] cross-checks:", {k: {e: round(v["fidelity"], 12) for e, v in d.items()} for k, d in generic_checks.items()}, flush=True)

    # ---- manifest ---------------------------------------------------------
    rows = W.build_workloads({"scalars": scalars})
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate workload ids")
    inputs_sha: Dict[str, str] = {}
    for path in sorted(C.INPUTS_DIR.rglob("*")):
        if path.is_file():
            inputs_sha[path.relative_to(C.INPUTS_DIR).as_posix()] = C.sha256_file(path)
    sf_path = Path(sf.__file__).resolve()
    sf_version = getattr(sf, "__version__", None)
    manifest: Dict[str, Any] = {
        "schema": C.SCHEMA_MANIFEST,
        "protocol_version": C.PROTOCOL_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "description": (
            f"Pre-registered head-to-head tensor-network benchmark: Superfermion {sf_version} "
            "vs installed native peers across MPS, MPO, TTN, PEPS 2D/3D, MERA, "
            "mid-circuit measurement, and generic labeled contraction lanes."
        ),
        "environment": {
            "platform": C.platform_info(),
            "python_exe": C.PYTHON_EXE,
            "julia_exe": C.JULIA_EXE,
            "julia_project": C.JULIA_PROJECT,
            "julia_depot": C.JULIA_DEPOT,
            "tmp_dir": C.TMP_DIR,
            "pinned_env": C.PINNED_ENV,
            "superfermion_version": sf_version,
            "superfermion_path": str(sf_path),
        },
        "methodology": {
            "statevector_convention": "little-endian: index = sum_q b_q 2^q; Pauli string char 0 = qubit 0",
            "timing": "wall-clock time.perf_counter around the declared timed scope per sample (time_ns in the Julia worker); setup/preparation outside timer as stated in each row's notes; metrics needed for correctness/TVD that the row declares timed are included",
            "process_isolation": "fresh worker subprocess per (engine, cell, session); peak RSS from OS peak working set (psutil peak_wset / GetProcessMemoryInfo fallback)",
            "threading": "all numerical libraries pinned to 1 thread via PINNED_ENV; JULIA_NUM_THREADS=1",
            "correctness_gate": "validate response checked before warmups/samples; every sample's metrics checked; failures become terminal error status and are never counted as timed wins",
            "counterbalancing": "ABBA per block: odd blocks engines then reversed(engines); even blocks reversed(engines) then engines; warmup runs precede timed samples in each cell",
            "warmup_runs_per_cell": "row.warmup (default 2; 1 for MCM); JIT compilation absorbed in warmup with warmup_timeout_s",
            "blocks": "row.blocks (default 2) per session, two full sessions",
            "budget": "per-sample wall timeout row.timeout_s; killed workers recorded over_budget (never a timed win); slow rows may be recorded not_offered with reason",
            "verdict_rule": {
                "win_speedup": C.WIN_SPEEDUP,
                "memory_regression_ratio": C.MEMORY_REGRESSION_RATIO,
                "win": "paired block median speedup (peer_time / focus_engine_time) >= 1.25 pooled across both sessions, each-session median >= 1.0, correctness passed, and focus/peer peak RSS ratio <= 2.0",
                "loss": "pooled paired block median speedup <= 0.8 (i.e. >= 25% slower) with correctness passed; timeouts/errors/not_offered are never counted as timed wins",
                "tie": "within +/-25% (0.8 < speedup < 1.25) or mixed session signs; otherwise unknown",
                "solo": "no peer engine -> reported as solo measurement, verdict UNKNOWN (not a win)",
            },
            "accuracy_targets": {
                "statevector_tvd_le": 1e-3,
                "expectation_abs_error_le": 1e-6,
                "statevector_fidelity_ge": "1 - 1e-6",
                "qft_analytic_z_expectation_abs_le": 1e-2,
            },
            "limitations": [
                "MERA and PEPS3D random native instances are generated by each engine's own RNG stream and are not instance-matched; correctness is checked against each engine's own dense contraction/scalar invariants.",
                "quimb and TeNPy are not measured on mps_brick12_n200 (preliminary probes exceeded session budget); documented as not measured.",
                "Superfermion additive MERA norm/expectation at n=16 evaluates a 120-distinct-index double-layer network through the general integer-labeled opt_einsum-planned contraction path (tensordot/batched execution), which lifts the former 62-distinct-index string-subscript ceiling.",
                "ITensorNetworks 0.22.0 dense TTN constructor is broken; ttn_from_dense_brick4_n16 is not_offered for itensor_ttn.",
                "Truncation strategies differ by native engine (SVD cutoff/max_bond conventions); fixed bond caps and accuracy gates bound the comparison.",
                "MCM timing includes fresh circuit/qnode construction plus execution and counts retrieval per sample; shots=50 (teleport/repcode/mbqc) and 64 (teleport_mps) to keep session runtime bounded.",
                "Superfermion core engine (sf_core) is timed through its Python circuit/IR wrapper (circuit -> to_ir -> simulate_to_state/expectation), with the Rust extension single-threaded under SF_THREADS=1/OMP_NUM_THREADS=1.",
                "ITensor MPS expectations are evaluated natively as apply-Z + inner product (no dedicated MPO expectation call in this harness); ITensor MPO build timing includes OpSum assembly + MPO conversion; ITensor dense-vector extraction JIT is absorbed in validate/warmup before timed samples.",
                "ITensorNetworks TTN expectation deep-copies the TTN outside the timer because expect mutates its input; TTN gate timing includes fresh product TTN construction + precomputed operator applications.",
                "Generic contraction timing includes constructing the framework tensor-network objects from prepared labeled arrays (sf_generic add_tensor, quimb Tensor/TensorNetwork, tensornetwork Node/connect) plus contraction to the output statevector.",
                "quimb MERA resets the global quimb RNG with qu.seed_rand(seed) immediately before each MERA.rand call; native RNG streams still differ from Superfermion, so random instances are not matched.",
                "TeNPy gate application is grouped into brick layers with per-layer compress_svd(chi_max, svd_min=1e-14); this matches the harness bond-cap semantics but is not identical to per-gate truncation.",
                "quimb PEPS local expectations use local_expectation(max_bond=16, optimize='auto'); identical-grid norms/expectations are cross-checked between SF and quimb at 1e-6 during input preparation.",
                "All row workers are spawned and validated before timed blocks but only one engine executes at a time during a block (ABBA alternates engines); idle workers stay resident, so RSS is per-process peak working set not total system memory.",
                "Superfermion untruncated MPO.from_pauli_terms construction uses an additive fast path (suffix-state ids, inline SVD rank pruning, cached Pauli basis contraction) with the original TT-SVD implementation retained as fallback for truncated builds and reference checks; verified equivalent bond ranks, discarded weight/events and dense tensors.",
                "Superfermion statevector mid-circuit simulation (simulate_dynamic) uses an additive fast path that hoists the unconditional gate prefix and contracts collapsed qubits; for fixed seeds it reproduces the legacy trajectory replay bit-for-bit, and the legacy path remains reachable via SF_DYNAMIC_LEGACY=1.",
            ],
        },
        "references": {
            "scalars": scalars,
            "convergence": convergence,
            "peps_grid_crosscheck": grid_checks,
            "generic_checks": generic_checks,
            "ttn12_decomposition_fidelity": fid_ttn12,
        },
        "inputs_sha256": inputs_sha,
        "workloads": rows,
    }
    manifest["manifest_sha256"] = C.manifest_hash(manifest)
    C.save_json(C.MANIFEST_PATH, manifest)
    print(f"[manifest] wrote {C.MANIFEST_PATH} rows={len(rows)} inputs={len(inputs_sha)} sha256={manifest['manifest_sha256']}", flush=True)


if __name__ == "__main__":
    main()
