# Superfermion 0.1.31 Head-to-Head Tensor-Network Benchmark Report

- Generated (UTC): `2026-12-24T21:37:42.496538+00:00`
- Protocol: `sf-tn-h2h-v1` · Manifest SHA-256: `e0ecf7a50ebe972d3fa76bfa96ef5eed7d02187145380fcfb990852665d82362`
- Superfermion version: `0.1.31` · Python: `D:\sf_bench_venv\Scripts\python.exe` · Julia: `D:\sf_bench_venv\julia_env\pyjuliapkg\install\bin\julia.exe`
- Raw data: `results/session1.jsonl`, `results/session2.jsonl` · Validation: `results/validation_report.json` (ok=True, problems=0, warnings=2) · Scorecard: `results/scorecard.json`

## Verdict summary

| Verdict | Rows |
|---|---:|
| WIN | 37 |
| LOSS | 0 |
| TIE | 9 |
| UNKNOWN | 4 |
| **Total** | **50** |

By row kind:

| Kind | WIN | LOSS | TIE | UNKNOWN | Rows |
|---|---:|---:|---:|---:|---:|
| performance | 32 | 0 | 6 | 1 | 39 |
| accuracy_sweep | 5 | 0 | 3 | 0 | 8 |
| solo | 0 | 0 | 0 | 3 | 3 |

By family:

| Family | WIN | LOSS | TIE | UNKNOWN | Rows |
|---|---:|---:|---:|---:|---:|
| mps | 8 | 0 | 6 | 0 | 14 |
| mpo | 5 | 0 | 2 | 0 | 7 |
| ttn | 3 | 0 | 1 | 1 | 5 |
| peps2d | 10 | 0 | 0 | 0 | 10 |
| peps3d | 1 | 0 | 0 | 3 | 4 |
| mera | 6 | 0 | 0 | 0 | 6 |
| mcm | 4 | 0 | 0 | 0 | 4 |

Peer comparisons (84 total): WIN=74, LOSS=0, TIE=9, UNKNOWN=1

`WIN` means pooled paired-block median speedup (peer_time / focus_time) ≥ 1.25 with each-session median ≥ 1.0, correctness passed in both sessions, and focus/peer peak RSS ratio ≤ 2.0. `LOSS` means pooled speedup ≤ 0.8. `TIE` means within ±25% or mixed session signs. `UNKNOWN` covers solo rows, rows where the focus or a peer was not ok in both sessions, memory-blocked wins, and incomplete comparisons. Errors/timeouts/not-offered are never timed wins.

## Methodology

- **Statevector convention**: little-endian: index = sum_q b_q 2^q; Pauli string char 0 = qubit 0.
- **Timing**: wall-clock time.perf_counter around the declared timed scope per sample (time_ns in the Julia worker); setup/preparation outside timer as stated in each row's notes; metrics needed for correctness/TVD that the row declares timed are included Each row's timed scope is listed in its notes; dense/TVD metrics and transition overheads are timed only where the row states so.
- **Process isolation**: fresh worker subprocess per (engine, cell, session); peak RSS from OS peak working set (psutil peak_wset / GetProcessMemoryInfo fallback). External peak working set is sampled with psutil and combined with worker-reported peak RSS (max wins).
- **Threading**: all numerical libraries pinned to 1 thread via PINNED_ENV; JULIA_NUM_THREADS=1 (`{'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'VECLIB_MAXIMUM_THREADS': '1', 'RAYON_NUM_THREADS': '1', 'SF_THREADS': '1', 'JULIA_NUM_THREADS': '1', 'MPLBACKEND': 'Agg', 'PYTHONHASHSEED': '0', 'TEMP': 'D:\\sf_bench_tmp', 'TMP': 'D:\\sf_bench_tmp', 'TMPDIR': 'D:\\sf_bench_tmp', 'JULIA_DEPOT_PATH': 'D:\\sf_julia_depot'}`).
- **Correctness gate**: validate response checked before warmups/samples; every sample's metrics checked; failures become terminal error status and are never counted as timed wins. Every stored validate/warmup/sample metric is re-evaluated centrally by `report.py` against the manifest checks during validation.
- **Counterbalancing**: ABBA per block: odd blocks engines then reversed(engines); even blocks reversed(engines) then engines; warmup runs precede timed samples in each cell.
- **Warmups / blocks**: row.warmup (default 2; 1 for MCM); JIT compilation absorbed in warmup with warmup_timeout_s; row.blocks (default 2) per session, two full sessions per session; two full sessions; the final score uses paired block medians pooled across both sessions.
- **Budget**: per-sample wall timeout row.timeout_s; killed workers recorded over_budget (never a timed win); slow rows may be recorded not_offered with reason.
- **Verdict rule**: WIN = paired block median speedup (peer_time / focus_engine_time) >= 1.25 pooled across both sessions, each-session median >= 1.0, correctness passed, and focus/peer peak RSS ratio <= 2.0; LOSS = pooled paired block median speedup <= 0.8 (i.e. >= 25% slower) with correctness passed; timeouts/errors/not_offered are never counted as timed wins; TIE = within +/-25% (0.8 < speedup < 1.25) or mixed session signs; otherwise unknown; solo = no peer engine -> reported as solo measurement, verdict UNKNOWN (not a win).
- **Accuracy targets**: {'statevector_tvd_le': 0.001, 'expectation_abs_error_le': 1e-06, 'statevector_fidelity_ge': '1 - 1e-6', 'qft_analytic_z_expectation_abs_le': 0.01}.
- **Validation**: manifest SHA-256 and all `inputs_sha256` verified; both sessions must contain exactly one cell per (row, engine) with complete ABBA-ordered samples (blocks 1..k, visit order odd = manifest order, even = reversed) and matching session meta hashes/counts.

## Headline table (all rows)

| Row | Family | Lane | Kind | Focus | Verdict | Peer comparisons: pooled speedup× (verdict) |
|---|---|---|---|---|---|---|
| `mps_brick4_n200` | mps | native | performance | `sf_core` | **WIN** | `aer` 9.76× (WIN); `quimb` 139.27× (WIN); `tenpy` 662.42× (WIN); `itensor` 133.57× (WIN) |
| `mps_brick12_n200` | mps | native | performance | `sf_core` | **TIE** | `aer` 0.85× (TIE); `itensor` 4.28× (WIN) |
| `mps_brick4_n1000` | mps | native | performance | `sf_core` | **WIN** | `aer` 8.81× (WIN) |
| `mps_qft_n50` | mps | native | performance | `sf_core` | **WIN** | `aer` 13.17× (WIN) |
| `mps_qft_n100` | mps | native | performance | `sf_core` | **WIN** | `aer` 12.36× (WIN) |
| `mps_qft_n200` | mps | native | performance | `sf_core` | **WIN** | `aer` 12.91× (WIN) |
| `mps_additive_brick4_n120` | mps | native_additive | performance | `sf_additive` | **WIN** | `quimb` 11.56× (WIN) |
| `mps_bond_tvd_n16_chi2` | mps | native_bond_sweep | accuracy_sweep | `sf_core` | **WIN** | `sf_additive` 2.34× (WIN); `aer` 13.32× (WIN); `quimb` 7.05× (WIN); `tenpy` 45.10× (WIN); `itensor` 8.21× (WIN) |
| `mps_bond_tvd_n16_chi4` | mps | native_bond_sweep | performance | `sf_core` | **TIE** | `sf_additive` 1.25× (TIE); `aer` 9.61× (WIN); `quimb` 5.38× (WIN); `tenpy` 32.38× (WIN); `itensor` 6.68× (WIN) |
| `mps_bond_tvd_n16_chi8` | mps | native_bond_sweep | performance | `sf_core` | **TIE** | `sf_additive` 1.18× (TIE); `aer` 8.78× (WIN); `quimb` 4.91× (WIN); `tenpy` 30.34× (WIN); `itensor` 4.44× (WIN) |
| `mps_bond_exp_n200_chi8` | mps | native_bond_sweep | accuracy_sweep | `sf_core` | **WIN** | `aer` 1.58× (WIN); `itensor` 20.40× (WIN) |
| `mps_bond_exp_n200_chi16` | mps | native_bond_sweep | accuracy_sweep | `sf_core` | **TIE** | `aer` 1.04× (TIE); `itensor` 7.84× (WIN) |
| `mps_bond_exp_n200_chi32` | mps | native_bond_sweep | accuracy_sweep | `sf_core` | **TIE** | `aer` 0.84× (TIE); `itensor` 4.32× (WIN) |
| `mps_bond_exp_n200_chi64` | mps | native_bond_sweep | accuracy_sweep | `sf_core` | **TIE** | `aer` 0.87× (TIE); `itensor` 4.33× (WIN) |
| `mpo_heis_build_n64` | mpo | specialized | performance | `sf_additive` | **WIN** | `quimb` 2.24× (WIN); `tenpy` 278.96× (WIN) |
| `mpo_heis_expect_n64` | mpo | specialized | performance | `sf_additive` | **WIN** | `quimb` 6.56× (WIN); `tenpy` 25.28× (WIN) |
| `mpo_heis_apply_n32` | mpo | specialized | performance | `sf_additive` | **WIN** | `quimb` 2.74× (WIN); `tenpy` 23.92× (WIN) |
| `mpo_generic_heis_build_n32` | mpo | generic_builder | performance | `sf_additive` | **TIE** | `quimb` 165.12× (WIN); `itensor` 1.12× (TIE) |
| `mpo_generic_heis_expect_n32` | mpo | generic_builder | performance | `sf_additive` | **WIN** | `quimb` 22.34× (WIN); `itensor` 1.72× (WIN) |
| `mpo_generic_heis_apply_n24` | mpo | generic_builder | performance | `sf_additive` | **TIE** | `quimb` 4.77× (WIN); `itensor` 1.19× (TIE) |
| `mpo_generic_tfim_build_n32` | mpo | generic_builder | performance | `sf_additive` | **WIN** | `quimb` 139.84× (WIN); `itensor` 1.36× (WIN) |
| `ttn_gate_brick4_n16` | ttn | native | performance | `sf_additive` | **WIN** | `itensor_ttn` 3.19× (WIN) |
| `ttn_from_dense_brick4_n16` | ttn | native | performance | `sf_additive` | **UNKNOWN** | `itensor_ttn` —× (UNKNOWN) |
| `ttn_contract_n16` | ttn | native | performance | `sf_additive` | **WIN** | `itensor_ttn` 2.82× (WIN) |
| `ttn_expect_z0_n16` | ttn | native | performance | `sf_additive` | **TIE** | `itensor_ttn` 1.04× (TIE) |
| `generic_ttn_contract_n12` | ttn | generic_contraction | performance | `sf_generic` | **WIN** | `quimb_generic` 2.77× (WIN); `tensornetwork` 4.38× (WIN) |
| `peps2d_grid_norm_3x3` | peps2d | native | performance | `sf_additive` | **WIN** | `quimb` 2.17× (WIN) |
| `peps2d_grid_expect_z_3x3` | peps2d | native | performance | `sf_additive` | **WIN** | `quimb` 16.44× (WIN) |
| `peps2d_grid_norm_4x4` | peps2d | native | performance | `sf_additive` | **WIN** | `quimb` 3.30× (WIN) |
| `peps2d_grid_expect_z_4x4` | peps2d | native | performance | `sf_additive` | **WIN** | `quimb` 5.14× (WIN) |
| `peps2d_circuit_2x2_l4` | peps2d | native | performance | `sf_additive` | **WIN** | `quimb` 1.82× (WIN) |
| `peps2d_circuit_3x3_l4_chi2` | peps2d | native_bond_sweep | accuracy_sweep | `sf_additive` | **WIN** | `quimb` 3.08× (WIN) |
| `peps2d_circuit_3x3_l4_chi4` | peps2d | native_bond_sweep | accuracy_sweep | `sf_additive` | **WIN** | `quimb` 2.92× (WIN) |
| `peps2d_circuit_3x3_l4_chi8` | peps2d | native_bond_sweep | performance | `sf_additive` | **WIN** | `quimb` 2.65× (WIN) |
| `peps2d_circuit_4x4_l3_chi8` | peps2d | native_bond_sweep | accuracy_sweep | `sf_additive` | **WIN** | `quimb` 2.73× (WIN) |
| `generic_peps_contract_3x3` | peps2d | generic_contraction | performance | `sf_generic` | **WIN** | `quimb_generic` 1.65× (WIN); `tensornetwork` 4.94× (WIN) |
| `peps3d_random_norm_2x2x2` | peps3d | solo | solo | `sf_additive` | **UNKNOWN** | solo (no peer engine) |
| `peps3d_random_dense_2x2x2` | peps3d | solo | solo | `sf_additive` | **UNKNOWN** | solo (no peer engine) |
| `peps3d_random_expect_z0_2x2x2` | peps3d | solo | solo | `sf_additive` | **UNKNOWN** | solo (no peer engine) |
| `generic_peps3d_contract_2x2x2` | peps3d | generic_contraction | performance | `sf_generic` | **WIN** | `quimb_generic` 2.07× (WIN); `tensornetwork` 9.62× (WIN) |
| `mera_build_n8_d2` | mera | native | performance | `sf_additive` | **WIN** | `quimb` 2.89× (WIN) |
| `mera_norm_n8_d2` | mera | native | performance | `sf_additive` | **WIN** | `quimb` 28.47× (WIN) |
| `mera_expect_z0_n8_d2` | mera | native | performance | `sf_additive` | **WIN** | `quimb` 20.65× (WIN) |
| `mera_dense_n16_d2` | mera | native | performance | `sf_additive` | **WIN** | `quimb` 1.67× (WIN) |
| `mera_expect_z0_n16_d2` | mera | native | performance | `sf_additive` | **WIN** | `quimb` 1.98× (WIN) |
| `generic_mera_contract_n8` | mera | generic_contraction | performance | `sf_generic` | **WIN** | `quimb_generic` 2.09× (WIN); `tensornetwork` 5.09× (WIN) |
| `mcm_teleport_m4` | mcm | native_mcm | performance | `sf_core` | **WIN** | `aer` 68.04× (WIN); `pennylane` 216.83× (WIN); `cirq` 108.44× (WIN) |
| `mcm_repcode_d3` | mcm | native_mcm | performance | `sf_core` | **WIN** | `aer` 55.04× (WIN); `pennylane` 197.68× (WIN); `cirq` 114.25× (WIN) |
| `mcm_mbqc_n17` | mcm | native_mcm | performance | `sf_core` | **WIN** | `aer` 52.62× (WIN); `pennylane` 107.64× (WIN); `cirq` 5.33× (WIN) |
| `mcm_teleport_mps_n120_m40` | mcm | native_mcm_mps | performance | `sf_core` | **WIN** | `aer` 4.96× (WIN) |

Speedup× is `peer_time / focus_time` from paired block medians (>1 means Superfermion is faster).

## Family: MPS (native, additive Python, bond/TVD sweeps)

### `mps_brick4_n200` — MPS brick4 circuit <Z0 Zlast>, n=200, bond 64

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_circuit_expectation` · Lane: `native` · Kind: `performance` · Engines: `sf_core`, `aer`, `quimb`, `tenpy`, `itensor`
- Timed scope / notes: Timed: fresh \|0> MPS + apply all prepared gates at bond<=64 + expectation of Z0*Z199 (native query included).

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 4.626 | 4.631 | 4.626 | 44.5 | PASS |  | — (focus) | WIN |
| `aer` | no | ok | ok | 50.090 | 39.433 | 44.606 | 76.1 | PASS |  | 9.76× (10.95 / 8.66) | WIN |
| `quimb` | no | ok | ok | 768.073 | 552.203 | 648.977 | 159.4 | PASS |  | 139.27× (168.19 / 120.69) | WIN |
| `tenpy` | no | ok | ok | 3350.207 | 3026.981 | 3026.981 | 114.7 | PASS |  | 662.42× (749.86 / 662.42) | WIN |
| `itensor` | no | ok | ok | 619.981 | 609.500 | 609.500 | 1065.6 | PASS |  | 133.57× (137.93 / 133.57) | WIN |

- vs `aer`: **WIN** — pooled speedup 9.758 >= 1.25, session medians 10.950/8.656 >= 1.0, focus/peer peak RSS ratio 0.585 <= 2.0; block speedups S1 ['9.66', '12.24'] / S2 ['9.85', '7.46']; focus/peer peak RSS median = 0.59×
- vs `quimb`: **WIN** — pooled speedup 139.269 >= 1.25, session medians 168.186/120.687 >= 1.0, focus/peer peak RSS ratio 0.279 <= 2.0; block speedups S1 ['145.53', '190.84'] / S2 ['133.01', '108.36']; focus/peer peak RSS median = 0.28×
- vs `tenpy`: **WIN** — pooled speedup 662.421 >= 1.25, session medians 749.859/662.421 >= 1.0, focus/peer peak RSS ratio 0.388 <= 2.0; block speedups S1 ['479.72', '1020.00'] / S2 ['737.27', '587.57']; focus/peer peak RSS median = 0.39×
- vs `itensor`: **WIN** — pooled speedup 133.566 >= 1.25, session medians 137.925/133.566 >= 1.0, focus/peer peak RSS ratio 0.042 <= 2.0; block speedups S1 ['96.80', '179.05'] / S2 ['150.20', '116.93']; focus/peer peak RSS median = 0.04×

### `mps_brick12_n200` — MPS brick12 stress circuit <Z0 Zlast>, n=200, bond 64

- **Verdict: TIE** — within +/-25% of parity (or mixed session signs) vs aer
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_circuit_expectation` · Lane: `native` · Kind: `performance` · Engines: `sf_core`, `aer`, `itensor`
- Timed scope / notes: quimb and tenpy not measured here (preliminary probes exceeded session budget); documented as not measured.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 610.726 | 674.050 | 671.037 | 73.6 | PASS |  | — (focus) | TIE |
| `aer` | no | ok | ok | 442.099 | 598.301 | 520.128 | 89.0 | PASS |  | 0.85× (0.74 / 0.89) | TIE |
| `itensor` | no | ok | ok | 3251.219 | 2880.467 | 2880.467 | 1279.9 | PASS |  | 4.28× (5.57 / 4.28) | WIN |

- vs `aer`: **TIE** — pooled paired-block median speedup 0.855 within +/-25% of parity (0.8..1.25); block speedups S1 ['0.84', '0.64'] / S2 ['0.90', '0.87']; focus/peer peak RSS median = 0.83×
- vs `itensor`: **WIN** — pooled speedup 4.279 >= 1.25, session medians 5.571/4.279 >= 1.0, focus/peer peak RSS ratio 0.058 <= 2.0; block speedups S1 ['7.56', '3.58'] / S2 ['4.50', '4.06']; focus/peer peak RSS median = 0.06×

### `mps_brick4_n1000` — MPS brick4 width ladder <Z0 Zlast>, n=1000, bond 64

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_circuit_expectation` · Lane: `native` · Kind: `performance` · Engines: `sf_core`, `aer`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 17.000 | 21.447 | 19.255 | 51.5 | PASS |  | — (focus) | WIN |
| `aer` | no | ok | ok | 145.306 | 192.287 | 168.733 | 89.1 | PASS |  | 8.81× (8.55 / 8.97) | WIN |

- vs `aer`: **WIN** — pooled speedup 8.809 >= 1.25, session medians 8.549/8.966 >= 1.0, focus/peer peak RSS ratio 0.579 <= 2.0; block speedups S1 ['8.67', '8.43'] / S2 ['8.98', '8.95']; focus/peer peak RSS median = 0.58×

### `mps_qft_n50` — MPS QFT <Z0>, <Z0 Zlast>, n=50, bond 64

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_circuit_expectation` · Lane: `native` · Kind: `performance` · Engines: `sf_core`, `aer`
- Timed scope / notes: QFT\|0> has uniform amplitudes; exact single-qubit and two-qubit endpoint Z expectations are 0. Checks bound truncation bias.
- Accuracy target: `sf_core`: zz=0 (PASS vs abs_le 0.01); `aer`: zz=-3.69779e-32 (PASS vs abs_le 0.01)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 6.491 | 10.243 | 8.000 | 44.3 | PASS | PASS | — (focus) | WIN |
| `aer` | no | ok | ok | 91.411 | 113.307 | 103.174 | 76.5 | PASS | PASS | 13.17× (14.09 / 11.17) | WIN |

- vs `aer`: **WIN** — pooled speedup 13.167 >= 1.25, session medians 14.085/11.169 >= 1.0, focus/peer peak RSS ratio 0.580 <= 2.0; block speedups S1 ['14.02', '14.15'] / S2 ['10.02', '12.32']; focus/peer peak RSS median = 0.58×

### `mps_qft_n100` — MPS QFT <Z0>, <Z0 Zlast>, n=100, bond 64

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_circuit_expectation` · Lane: `native` · Kind: `performance` · Engines: `sf_core`, `aer`
- Timed scope / notes: QFT\|0> has uniform amplitudes; exact single-qubit and two-qubit endpoint Z expectations are 0. Checks bound truncation bias.
- Accuracy target: `sf_core`: zz=0 (PASS vs abs_le 0.01); `aer`: zz=-1.47911e-31 (PASS vs abs_le 0.01)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 33.124 | 34.785 | 34.554 | 49.2 | PASS | PASS | — (focus) | WIN |
| `aer` | no | ok | ok | 378.095 | 461.348 | 425.454 | 85.6 | PASS | PASS | 12.36× (11.42 / 13.26) | WIN |

- vs `aer`: **WIN** — pooled speedup 12.361 >= 1.25, session medians 11.421/13.263 >= 1.0, focus/peer peak RSS ratio 0.575 <= 2.0; block speedups S1 ['11.27', '11.57'] / S2 ['13.15', '13.37']; focus/peer peak RSS median = 0.58×

### `mps_qft_n200` — MPS QFT <Z0>, <Z0 Zlast>, n=200, bond 64

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_circuit_expectation` · Lane: `native` · Kind: `performance` · Engines: `sf_core`, `aer`
- Timed scope / notes: QFT\|0> has uniform amplitudes; exact single-qubit and two-qubit endpoint Z expectations are 0. Checks bound truncation bias.
- Accuracy target: `sf_core`: zz=0 (PASS vs abs_le 0.01); `aer`: zz=-1.72563e-31 (PASS vs abs_le 0.01)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 185.123 | 143.482 | 143.482 | 70.9 | PASS | PASS | — (focus) | WIN |
| `aer` | no | ok | ok | 2249.745 | 1906.789 | 1906.789 | 123.0 | PASS | PASS | 12.91× (12.41 / 13.31) | WIN |

- vs `aer`: **WIN** — pooled speedup 12.907 >= 1.25, session medians 12.415/13.311 >= 1.0, focus/peer peak RSS ratio 0.577 <= 2.0; block speedups S1 ['11.71', '13.11'] / S2 ['12.70', '13.92']; focus/peer peak RSS median = 0.58×

### `mps_additive_brick4_n120` — Additive Python MPS brick4 <Z0 Zlast>, n=120, bond 64

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mps` · Op: `mps_circuit_expectation` · Lane: `native_additive` · Kind: `performance` · Engines: `sf_additive`, `quimb`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 22.176 | 34.249 | 25.262 | 44.3 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 253.078 | 418.005 | 315.615 | 157.3 | PASS |  | 11.56× (11.41 / 12.35) | WIN |

- vs `quimb`: **WIN** — pooled speedup 11.560 >= 1.25, session medians 11.412/12.350 >= 1.0, focus/peer peak RSS ratio 0.282 <= 2.0; block speedups S1 ['11.22', '11.61'] / S2 ['13.19', '11.51']; focus/peer peak RSS median = 0.28×

### `mps_bond_tvd_n16_chi2` — MPS brick4 n=16 dense TVD vs exact at chi=2

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_bond_tvd` · Lane: `native_bond_sweep` · Kind: `accuracy_sweep` · Engines: `sf_core`, `sf_additive`, `aer`, `quimb`, `tenpy`, `itensor`
- Timed scope / notes: Timed: fresh \|0> state + capped gate applications + extraction of all 2^16 amplitudes + TVD vs precomputed exact probabilities. chi=2 is an accuracy-characterization cap (physically lossy): frameworks differ in whether truncation is renormalized (SF/quimb keep norm_sq=0.992288, aer/tenpy ~1), TVD is computed on normalized probabilities; chi=4/8 are exact at brick depth 4 (max rank 4 per cut) and require norm_sq=1 within 1e-5.
- Accuracy target: `sf_core`: tvd=0.0407689 (FAIL vs le 0.001); `sf_additive`: tvd=0.0407689 (FAIL vs le 0.001); `aer`: tvd=0.0407567 (FAIL vs le 0.001); `quimb`: tvd=0.0407689 (FAIL vs le 0.001); `tenpy`: tvd=0.0407663 (FAIL vs le 0.001); `itensor`: tvd=0.0407689 (FAIL vs le 0.001)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 7.149 | 6.704 | 6.729 | 47.1 | PASS | FAIL | — (focus) | WIN |
| `sf_additive` | no | ok | ok | 22.851 | 13.903 | 18.312 | 47.3 | PASS | FAIL | 2.34× (3.32 / 2.06) | WIN |
| `aer` | no | ok | ok | 106.659 | 75.795 | 87.387 | 86.8 | PASS | FAIL | 13.32× (15.08 / 11.43) | WIN |
| `quimb` | no | ok | ok | 59.160 | 40.432 | 48.738 | 160.5 | PASS | FAIL | 7.05× (8.39 / 6.07) | WIN |
| `tenpy` | no | ok | ok | 378.343 | 242.381 | 294.923 | 116.2 | PASS | FAIL | 45.10× (53.46 / 36.53) | WIN |
| `itensor` | no | ok | ok | 59.068 | 62.922 | 60.472 | 1154.2 | PASS | FAIL | 8.21× (8.21 / 9.67) | WIN |

- vs `sf_additive`: **WIN** — pooled speedup 2.341 >= 1.25, session medians 3.324/2.058 >= 1.0, focus/peer peak RSS ratio 0.994 <= 2.0; block speedups S1 ['2.47', '4.18'] / S2 ['2.21', '1.90']; focus/peer peak RSS median = 0.99×
- vs `aer`: **WIN** — pooled speedup 13.321 >= 1.25, session medians 15.084/11.430 >= 1.0, focus/peer peak RSS ratio 0.542 <= 2.0; block speedups S1 ['13.98', '16.19'] / S2 ['10.20', '12.66']; focus/peer peak RSS median = 0.54×
- vs `quimb`: **WIN** — pooled speedup 7.045 >= 1.25, session medians 8.385/6.068 >= 1.0, focus/peer peak RSS ratio 0.293 <= 2.0; block speedups S1 ['7.65', '9.12'] / S2 ['5.70', '6.44']; focus/peer peak RSS median = 0.29×
- vs `tenpy`: **WIN** — pooled speedup 45.100 >= 1.25, session medians 53.456/36.535 >= 1.0, focus/peer peak RSS ratio 0.405 <= 2.0; block speedups S1 ['49.88', '57.03'] / S2 ['32.75', '40.32']; focus/peer peak RSS median = 0.40×
- vs `itensor`: **WIN** — pooled speedup 8.207 >= 1.25, session medians 8.207/9.671 >= 1.0, focus/peer peak RSS ratio 0.041 <= 2.0; block speedups S1 ['8.58', '7.84'] / S2 ['6.84', '12.50']; focus/peer peak RSS median = 0.04×

### `mps_bond_tvd_n16_chi4` — MPS brick4 n=16 dense TVD vs exact at chi=4

- **Verdict: TIE** — within +/-25% of parity (or mixed session signs) vs sf_additive
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_bond_tvd` · Lane: `native_bond_sweep` · Kind: `performance` · Engines: `sf_core`, `sf_additive`, `aer`, `quimb`, `tenpy`, `itensor`
- Timed scope / notes: Timed: fresh \|0> state + capped gate applications + extraction of all 2^16 amplitudes + TVD vs precomputed exact probabilities. chi=2 is an accuracy-characterization cap (physically lossy): frameworks differ in whether truncation is renormalized (SF/quimb keep norm_sq=0.992288, aer/tenpy ~1), TVD is computed on normalized probabilities; chi=4/8 are exact at brick depth 4 (max rank 4 per cut) and require norm_sq=1 within 1e-5.
- Accuracy target: `sf_core`: tvd=1.08837e-15 (PASS vs le 0.001); `sf_additive`: tvd=1.13677e-15 (PASS vs le 0.001); `aer`: tvd=4.86382e-11 (PASS vs le 0.001); `quimb`: tvd=1.09694e-15 (PASS vs le 0.001); `tenpy`: tvd=1.0557e-15 (PASS vs le 0.001); `itensor`: tvd=1.08229e-15 (PASS vs le 0.001)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 7.419 | 9.319 | 7.848 | 47.1 | PASS | PASS | — (focus) | TIE |
| `sf_additive` | no | ok | ok | 7.939 | 11.215 | 9.465 | 47.2 | PASS | PASS | 1.25× (1.00 / 1.34) | TIE |
| `aer` | no | ok | ok | 64.150 | 84.155 | 75.294 | 87.0 | PASS | PASS | 9.61× (8.20 / 10.19) | WIN |
| `quimb` | no | ok | ok | 34.373 | 45.531 | 45.289 | 160.4 | PASS | PASS | 5.38× (4.29 / 5.93) | WIN |
| `tenpy` | no | ok | ok | 185.210 | 322.269 | 297.120 | 116.2 | PASS | PASS | 32.38× (24.20 / 32.96) | WIN |
| `itensor` | no | ok | ok | 41.035 | 51.533 | 50.860 | 1157.0 | PASS | PASS | 6.68× (6.83 / 6.53) | WIN |

- vs `sf_additive`: **TIE** — pooled paired-block median speedup 1.248 within +/-25% of parity (0.8..1.25); block speedups S1 ['1.00', '0.98', '1.32'] / S2 ['1.34', '1.46', '1.18']; focus/peer peak RSS median = 1.00×
- vs `aer`: **WIN** — pooled speedup 9.609 >= 1.25, session medians 8.198/10.187 >= 1.0, focus/peer peak RSS ratio 0.541 <= 2.0; block speedups S1 ['8.00', '8.20', '11.28'] / S2 ['10.19', '10.78', '9.03']; focus/peer peak RSS median = 0.54×
- vs `quimb`: **WIN** — pooled speedup 5.381 >= 1.25, session medians 4.288/5.928 >= 1.0, focus/peer peak RSS ratio 0.294 <= 2.0; block speedups S1 ['4.29', '4.12', '8.24'] / S2 ['6.22', '5.93', '4.83']; focus/peer peak RSS median = 0.29×
- vs `tenpy`: **WIN** — pooled speedup 32.376 >= 1.25, session medians 24.199/32.959 >= 1.0, focus/peer peak RSS ratio 0.405 <= 2.0; block speedups S1 ['23.11', '24.20', '49.59'] / S2 ['32.96', '41.96', '31.79']; focus/peer peak RSS median = 0.41×
- vs `itensor`: **WIN** — pooled speedup 6.682 >= 1.25, session medians 6.829/6.534 >= 1.0, focus/peer peak RSS ratio 0.041 <= 2.0; block speedups S1 ['7.82', '3.25', '6.83'] / S2 ['53.33', '6.53', '5.53']; focus/peer peak RSS median = 0.04×

### `mps_bond_tvd_n16_chi8` — MPS brick4 n=16 dense TVD vs exact at chi=8

- **Verdict: TIE** — within +/-25% of parity (or mixed session signs) vs sf_additive
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_bond_tvd` · Lane: `native_bond_sweep` · Kind: `performance` · Engines: `sf_core`, `sf_additive`, `aer`, `quimb`, `tenpy`, `itensor`
- Timed scope / notes: Timed: fresh \|0> state + capped gate applications + extraction of all 2^16 amplitudes + TVD vs precomputed exact probabilities. chi=2 is an accuracy-characterization cap (physically lossy): frameworks differ in whether truncation is renormalized (SF/quimb keep norm_sq=0.992288, aer/tenpy ~1), TVD is computed on normalized probabilities; chi=4/8 are exact at brick depth 4 (max rank 4 per cut) and require norm_sq=1 within 1e-5.
- Accuracy target: `sf_core`: tvd=1.08837e-15 (PASS vs le 0.001); `sf_additive`: tvd=9.5127e-16 (PASS vs le 0.001); `aer`: tvd=4.86382e-11 (PASS vs le 0.001); `quimb`: tvd=9.5532e-16 (PASS vs le 0.001); `tenpy`: tvd=1.0557e-15 (PASS vs le 0.001); `itensor`: tvd=1.08229e-15 (PASS vs le 0.001)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 9.866 | 10.327 | 10.231 | 47.1 | PASS | PASS | — (focus) | TIE |
| `sf_additive` | no | ok | ok | 11.544 | 15.680 | 13.022 | 47.3 | PASS | PASS | 1.18× (1.13 / 1.40) | TIE |
| `aer` | no | ok | ok | 92.158 | 107.487 | 101.077 | 87.2 | PASS | PASS | 8.78× (8.22 / 10.57) | WIN |
| `quimb` | no | ok | ok | 54.210 | 54.044 | 54.127 | 160.5 | PASS | PASS | 4.91× (4.76 / 5.06) | WIN |
| `tenpy` | no | ok | ok | 302.352 | 326.118 | 312.853 | 116.2 | PASS | PASS | 30.34× (30.64 / 30.03) | WIN |
| `itensor` | no | ok | ok | 44.328 | 53.315 | 48.822 | 1101.1 | PASS | PASS | 4.44× (4.68 / 4.21) | WIN |

- vs `sf_additive`: **TIE** — pooled paired-block median speedup 1.185 within +/-25% of parity (0.8..1.25); block speedups S1 ['1.12', '1.13', '1.17'] / S2 ['1.40', '1.55', '1.20']; focus/peer peak RSS median = 1.00×
- vs `aer`: **WIN** — pooled speedup 8.780 >= 1.25, session medians 8.220/10.575 >= 1.0, focus/peer peak RSS ratio 0.540 <= 2.0; block speedups S1 ['8.22', '8.04', '9.34'] / S2 ['7.64', '10.61', '10.57']; focus/peer peak RSS median = 0.54×
- vs `quimb`: **WIN** — pooled speedup 4.913 >= 1.25, session medians 4.764/5.062 >= 1.0, focus/peer peak RSS ratio 0.294 <= 2.0; block speedups S1 ['4.27', '4.76', '5.49'] / S2 ['4.35', '5.06', '5.23']; focus/peer peak RSS median = 0.29×
- vs `tenpy`: **WIN** — pooled speedup 30.337 >= 1.25, session medians 30.645/30.030 >= 1.0, focus/peer peak RSS ratio 0.406 <= 2.0; block speedups S1 ['39.12', '26.66', '30.64'] / S2 ['23.67', '30.03', '37.15']; focus/peer peak RSS median = 0.41×
- vs `itensor`: **WIN** — pooled speedup 4.445 >= 1.25, session medians 4.683/4.207 >= 1.0, focus/peer peak RSS ratio 0.043 <= 2.0; block speedups S1 ['5.82', '4.68', '3.93'] / S2 ['3.87', '4.21', '5.81']; focus/peer peak RSS median = 0.04×

### `mps_bond_exp_n200_chi8` — MPS brick12 n=200 <Z0 Zlast> bond sweep chi=8

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_bond_expectation` · Lane: `native_bond_sweep` · Kind: `accuracy_sweep` · Engines: `sf_core`, `aer`, `itensor`
- Timed scope / notes: Accuracy-vs-cap sweep on a bond-64-converged reference; check is a finiteness/bound sanity gate, accuracy_target drives time-to-target table.
- Accuracy target: `sf_core`: zz=0.132839 (FAIL vs abs_diff_le 1e-06); `aer`: zz=0.133375 (FAIL vs abs_diff_le 1e-06); `itensor`: zz=0.133374 (FAIL vs abs_diff_le 1e-06)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 75.594 | 128.268 | 102.738 | 48.0 | PASS | FAIL | — (focus) | WIN |
| `aer` | no | ok | ok | 120.997 | 200.990 | 158.171 | 82.2 | PASS | FAIL | 1.58× (1.60 / 1.57) | WIN |
| `itensor` | no | ok | ok | 1589.158 | 2595.687 | 2088.123 | 1113.5 | PASS | FAIL | 20.40× (21.06 / 20.24) | WIN |

- vs `aer`: **WIN** — pooled speedup 1.578 >= 1.25, session medians 1.605/1.568 >= 1.0, focus/peer peak RSS ratio 0.584 <= 2.0; block speedups S1 ['1.70', '1.51'] / S2 ['1.49', '1.65']; focus/peer peak RSS median = 0.58×
- vs `itensor`: **WIN** — pooled speedup 20.402 >= 1.25, session medians 21.057/20.240 >= 1.0, focus/peer peak RSS ratio 0.043 <= 2.0; block speedups S1 ['21.89', '20.23'] / S2 ['19.90', '20.58']; focus/peer peak RSS median = 0.04×

### `mps_bond_exp_n200_chi16` — MPS brick12 n=200 <Z0 Zlast> bond sweep chi=16

- **Verdict: TIE** — within +/-25% of parity (or mixed session signs) vs aer
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_bond_expectation` · Lane: `native_bond_sweep` · Kind: `accuracy_sweep` · Engines: `sf_core`, `aer`, `itensor`
- Timed scope / notes: Accuracy-vs-cap sweep on a bond-64-converged reference; check is a finiteness/bound sanity gate, accuracy_target drives time-to-target table.
- Accuracy target: `sf_core`: zz=0.133362 (PASS vs abs_diff_le 1e-06); `aer`: zz=0.133363 (PASS vs abs_diff_le 1e-06); `itensor`: zz=0.133363 (PASS vs abs_diff_le 1e-06)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 231.389 | 454.445 | 319.314 | 50.6 | PASS | PASS | — (focus) | TIE |
| `aer` | no | ok | ok | 244.408 | 424.511 | 335.730 | 84.5 | PASS | PASS | 1.04× (1.06 / 0.95) | TIE |
| `itensor` | no | ok | ok | 2312.518 | 3138.219 | 2814.493 | 1229.0 | PASS | PASS | 7.84× (10.02 / 6.95) | WIN |

- vs `aer`: **TIE** — pooled paired-block median speedup 1.038 within +/-25% of parity (0.8..1.25); block speedups S1 ['1.10', '1.02'] / S2 ['0.83', '1.06']; focus/peer peak RSS median = 0.60×
- vs `itensor`: **WIN** — pooled speedup 7.835 >= 1.25, session medians 10.025/6.951 >= 1.0, focus/peer peak RSS ratio 0.041 <= 2.0; block speedups S1 ['11.73', '8.32'] / S2 ['6.55', '7.35']; focus/peer peak RSS median = 0.04×

### `mps_bond_exp_n200_chi32` — MPS brick12 n=200 <Z0 Zlast> bond sweep chi=32

- **Verdict: TIE** — within +/-25% of parity (or mixed session signs) vs aer
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_bond_expectation` · Lane: `native_bond_sweep` · Kind: `accuracy_sweep` · Engines: `sf_core`, `aer`, `itensor`
- Timed scope / notes: Accuracy-vs-cap sweep on a bond-64-converged reference; check is a finiteness/bound sanity gate, accuracy_target drives time-to-target table.
- Accuracy target: `sf_core`: zz=0.133363 (PASS vs abs_diff_le 1e-06); `aer`: zz=0.133363 (PASS vs abs_diff_le 1e-06); `itensor`: zz=0.133363 (PASS vs abs_diff_le 1e-06)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 709.889 | 906.846 | 818.449 | 57.0 | PASS | PASS | — (focus) | TIE |
| `aer` | no | ok | ok | 565.047 | 831.820 | 690.527 | 90.6 | PASS | PASS | 0.84× (0.79 / 0.92) | TIE |
| `itensor` | no | ok | ok | 3381.460 | 3519.144 | 3485.478 | 1267.0 | PASS | PASS | 4.32× (4.76 / 3.88) | WIN |

- vs `aer`: **TIE** — pooled paired-block median speedup 0.844 within +/-25% of parity (0.8..1.25); block speedups S1 ['0.73', '0.85'] / S2 ['0.99', '0.84']; focus/peer peak RSS median = 0.63×
- vs `itensor`: **WIN** — pooled speedup 4.325 >= 1.25, session medians 4.765/3.880 >= 1.0, focus/peer peak RSS ratio 0.045 <= 2.0; block speedups S1 ['4.79', '4.74'] / S2 ['3.91', '3.85']; focus/peer peak RSS median = 0.04×

### `mps_bond_exp_n200_chi64` — MPS brick12 n=200 <Z0 Zlast> bond sweep chi=64

- **Verdict: TIE** — within +/-25% of parity (or mixed session signs) vs aer
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_bond_expectation` · Lane: `native_bond_sweep` · Kind: `accuracy_sweep` · Engines: `sf_core`, `aer`, `itensor`
- Timed scope / notes: Accuracy-vs-cap sweep on a bond-64-converged reference; check is a finiteness/bound sanity gate, accuracy_target drives time-to-target table.
- Accuracy target: `sf_core`: zz=0.133363 (PASS vs abs_diff_le 1e-06); `aer`: zz=0.133363 (PASS vs abs_diff_le 1e-06); `itensor`: zz=0.133363 (PASS vs abs_diff_le 1e-06)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 667.280 | 883.182 | 778.570 | 73.7 | PASS | PASS | — (focus) | TIE |
| `aer` | no | ok | ok | 606.355 | 742.727 | 681.078 | 89.2 | PASS | PASS | 0.87× (0.91 / 0.84) | TIE |
| `itensor` | no | ok | ok | 2959.437 | 3672.240 | 3298.777 | 1218.4 | PASS | PASS | 4.33× (4.43 / 4.16) | WIN |

- vs `aer`: **TIE** — pooled paired-block median speedup 0.870 within +/-25% of parity (0.8..1.25); block speedups S1 ['0.90', '0.92'] / S2 ['0.84', '0.84']; focus/peer peak RSS median = 0.83×
- vs `itensor`: **WIN** — pooled speedup 4.325 >= 1.25, session medians 4.434/4.158 >= 1.0, focus/peer peak RSS ratio 0.060 <= 2.0; block speedups S1 ['4.32', '4.55'] / S2 ['4.33', '3.98']; focus/peer peak RSS median = 0.06×

## Family: MPO (specialized and generic builders)

### `mpo_heis_build_n64` — Specialized Heisenberg MPO build, n=64

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mpo` · Op: `mpo_build` · Lane: `specialized` · Kind: `performance` · Engines: `sf_additive`, `quimb`, `tenpy`
- Timed scope / notes: Timed: native specialized builder call only. Metric: <0...0\|H\|0...0> computed outside the timer.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 0.905 | 0.730 | 0.795 | 43.1 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 1.638 | 2.072 | 1.894 | 150.0 | PASS |  | 2.24× (1.86 / 2.93) | WIN |
| `tenpy` | no | ok | ok | 196.370 | 250.983 | 224.687 | 112.5 | PASS |  | 278.96× (224.51 / 353.93) | WIN |

- vs `quimb`: **WIN** — pooled speedup 2.239 >= 1.25, session medians 1.856/2.931 >= 1.0, focus/peer peak RSS ratio 0.288 <= 2.0; block speedups S1 ['2.09', '1.62'] / S2 ['3.48', '2.39']; focus/peer peak RSS median = 0.29×
- vs `tenpy`: **WIN** — pooled speedup 278.956 >= 1.25, session medians 224.507/353.931 >= 1.0, focus/peer peak RSS ratio 0.383 <= 2.0; block speedups S1 ['263.73', '185.28'] / S2 ['413.68', '294.18']; focus/peer peak RSS median = 0.38×

### `mpo_heis_expect_n64` — Specialized Heisenberg MPO expectation on \|0...0>, n=64

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mpo` · Op: `mpo_expect` · Lane: `specialized` · Kind: `performance` · Engines: `sf_additive`, `quimb`, `tenpy`
- Timed scope / notes: Prepared MPO and product state outside timer; timed expectation query only.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 2.944 | 2.668 | 2.944 | 43.2 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 17.574 | 22.807 | 19.808 | 149.9 | PASS |  | 6.56× (5.99 / 9.07) | WIN |
| `tenpy` | no | ok | ok | 68.473 | 85.482 | 76.840 | 112.0 | PASS |  | 25.28× (23.30 / 33.58) | WIN |

- vs `quimb`: **WIN** — pooled speedup 6.557 >= 1.25, session medians 5.993/9.068 >= 1.0, focus/peer peak RSS ratio 0.288 <= 2.0; block speedups S1 ['5.48', '6.51'] / S2 ['11.53', '6.61']; focus/peer peak RSS median = 0.29×
- vs `tenpy`: **WIN** — pooled speedup 25.282 >= 1.25, session medians 23.303/33.580 >= 1.0, focus/peer peak RSS ratio 0.386 <= 2.0; block speedups S1 ['22.33', '24.28'] / S2 ['40.87', '26.29']; focus/peer peak RSS median = 0.39×

### `mpo_heis_apply_n32` — Specialized Heisenberg MPO apply+compress cap 32, n=32

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mpo` · Op: `mpo_apply` · Lane: `specialized` · Kind: `performance` · Engines: `sf_additive`, `quimb`, `tenpy`
- Timed scope / notes: Timed: fresh \|0...0> MPS + apply MPO + truncate to bond<=32 cutoff<=1e-14. Metric: <0...0\|H\|0...0> overlap of result.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 6.416 | 6.820 | 6.641 | 43.8 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 17.757 | 18.713 | 18.713 | 154.4 | PASS |  | 2.74× (2.77 / 2.74) | WIN |
| `tenpy` | no | ok | ok | 135.339 | 174.315 | 159.130 | 111.7 | PASS |  | 23.92× (21.08 / 25.56) | WIN |

- vs `quimb`: **WIN** — pooled speedup 2.744 >= 1.25, session medians 2.773/2.744 >= 1.0, focus/peer peak RSS ratio 0.283 <= 2.0; block speedups S1 ['2.21', '3.34'] / S2 ['2.82', '2.66']; focus/peer peak RSS median = 0.28×
- vs `tenpy`: **WIN** — pooled speedup 23.925 >= 1.25, session medians 21.080/25.558 >= 1.0, focus/peer peak RSS ratio 0.392 <= 2.0; block speedups S1 ['22.37', '19.79'] / S2 ['25.48', '25.64']; focus/peer peak RSS median = 0.39×

### `mpo_generic_heis_build_n32` — Generic Pauli-sum Heisenberg MPO build, n=32

- **Verdict: TIE** — within +/-25% of parity (or mixed session signs) vs itensor
- Focus engine: `sf_additive` · Family: `mpo` · Op: `mpo_build` · Lane: `generic_builder` · Kind: `performance` · Engines: `sf_additive`, `quimb`, `itensor`
- Timed scope / notes: SF MPO.from_pauli_terms (TT-SVD) vs quimb direct-sum MPO_product_operator vs ITensor OpSum->MPO. Timed: construction only; metric computed outside timer.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 7.298 | 8.670 | 8.247 | 44.1 | PASS |  | — (focus) | TIE |
| `quimb` | no | ok | ok | 1168.862 | 1450.923 | 1316.257 | 186.4 | PASS |  | 165.12× (160.60 / 167.35) | WIN |
| `itensor` | no | ok | ok | 8.043 | 163.194 | 8.245 | 1037.3 | PASS |  | 1.12× (1.12 / 18.76) | TIE |

- vs `quimb`: **WIN** — pooled speedup 165.122 >= 1.25, session medians 160.602/167.347 >= 1.0, focus/peer peak RSS ratio 0.237 <= 2.0; block speedups S1 ['154.86', '166.34'] / S2 ['170.79', '163.90']; focus/peer peak RSS median = 0.24×
- vs `itensor`: **TIE** — pooled paired-block median speedup 1.115 within +/-25% of parity (0.8..1.25); block speedups S1 ['0.95', '1.28'] / S2 ['36.62', '0.91']; focus/peer peak RSS median = 0.04×

### `mpo_generic_heis_expect_n32` — Generic Pauli-sum Heisenberg MPO expectation, n=32

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mpo` · Op: `mpo_expect` · Lane: `generic_builder` · Kind: `performance` · Engines: `sf_additive`, `quimb`, `itensor`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 1.186 | 1.221 | 1.186 | 44.1 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 33.743 | 18.436 | 26.335 | 182.9 | PASS |  | 22.34× (28.53 / 15.46) | WIN |
| `itensor` | no | ok | ok | 2.032 | 1.848 | 2.032 | 1025.7 | PASS |  | 1.72× (1.72 / 1.64) | WIN |

- vs `quimb`: **WIN** — pooled speedup 22.338 >= 1.25, session medians 28.527/15.463 >= 1.0, focus/peer peak RSS ratio 0.241 <= 2.0; block speedups S1 ['30.02', '27.04'] / S2 ['17.64', '13.29']; focus/peer peak RSS median = 0.24×
- vs `itensor`: **WIN** — pooled speedup 1.721 >= 1.25, session medians 1.721/1.644 >= 1.0, focus/peer peak RSS ratio 0.043 <= 2.0; block speedups S1 ['1.88', '1.56'] / S2 ['2.41', '0.87']; focus/peer peak RSS median = 0.04×

### `mpo_generic_heis_apply_n24` — Generic Pauli-sum Heisenberg MPO apply+compress cap 32, n=24

- **Verdict: TIE** — within +/-25% of parity (or mixed session signs) vs itensor
- Focus engine: `sf_additive` · Family: `mpo` · Op: `mpo_apply` · Lane: `generic_builder` · Kind: `performance` · Engines: `sf_additive`, `quimb`, `itensor`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 4.309 | 6.555 | 5.794 | 44.1 | PASS |  | — (focus) | TIE |
| `quimb` | no | ok | ok | 17.629 | 31.288 | 24.078 | 164.6 | PASS |  | 4.77× (4.27 / 4.77) | WIN |
| `itensor` | no | ok | ok | 4.747 | 27.056 | 6.778 | 1032.8 | PASS |  | 1.19× (1.11 / 4.07) | TIE |

- vs `quimb`: **WIN** — pooled speedup 4.772 >= 1.25, session medians 4.273/4.772 >= 1.0, focus/peer peak RSS ratio 0.268 <= 2.0; block speedups S1 ['5.19', '3.36'] / S2 ['4.83', '4.71']; focus/peer peak RSS median = 0.27×
- vs `itensor`: **TIE** — pooled paired-block median speedup 1.191 within +/-25% of parity (0.8..1.25); block speedups S1 ['1.14', '1.08'] / S2 ['6.90', '1.24']; focus/peer peak RSS median = 0.04×

### `mpo_generic_tfim_build_n32` — Generic Pauli-sum TFIM MPO build, n=32

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mpo` · Op: `mpo_build` · Lane: `generic_builder` · Kind: `performance` · Engines: `sf_additive`, `quimb`, `itensor`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 4.076 | 5.890 | 5.025 | 43.7 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 621.289 | 789.139 | 701.651 | 165.9 | PASS |  | 139.84× (153.37 / 134.14) | WIN |
| `itensor` | no | ok | ok | 4.693 | 30.628 | 6.217 | 1030.2 | PASS |  | 1.36× (1.18 / 5.04) | WIN |

- vs `quimb`: **WIN** — pooled speedup 139.836 >= 1.25, session medians 153.369/134.136 >= 1.0, focus/peer peak RSS ratio 0.264 <= 2.0; block speedups S1 ['141.53', '165.20'] / S2 ['138.14', '130.13']; focus/peer peak RSS median = 0.26×
- vs `itensor`: **WIN** — pooled speedup 1.356 >= 1.25, session medians 1.179/5.045 >= 1.0, focus/peer peak RSS ratio 0.042 <= 2.0; block speedups S1 ['0.83', '1.53'] / S2 ['1.19', '8.90']; focus/peer peak RSS median = 0.04×

## Family: TTN (native and generic contraction)

### `ttn_gate_brick4_n16` — Native TTN brick4 gate circuit, n=16, bond<=16

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `ttn` · Op: `ttn_gate` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `itensor_ttn`
- Timed scope / notes: Timed: fresh product TTN + apply all gates with bond cap 16. Metric: <Z0> query outside timer.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 11.731 | 16.553 | 14.028 | 44.7 | PASS |  | — (focus) | WIN |
| `itensor_ttn` | no | ok | ok | 47.356 | 48.651 | 48.651 | 1089.0 | PASS |  | 3.19× (4.04 / 2.93) | WIN |

- vs `itensor_ttn`: **WIN** — pooled speedup 3.195 >= 1.25, session medians 4.036/2.933 >= 1.0, focus/peer peak RSS ratio 0.041 <= 2.0; block speedups S1 ['5.03', '3.04'] / S2 ['3.34', '2.52']; focus/peer peak RSS median = 0.04×

### `ttn_from_dense_brick4_n16` — Native TTN from dense exact n=16 state, bond<=16

- **Verdict: UNKNOWN** — peer comparison(s) unknown/unmeasured: itensor_ttn
- Focus engine: `sf_additive` · Family: `ttn` · Op: `ttn_from_dense` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `itensor_ttn`
- Timed scope / notes: ITensorNetworks 0.22.0 dense TTN constructor is known broken and is reported as not_offered.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 41.257 | 43.219 | 43.219 | 53.3 | PASS |  | — (focus) | UNKNOWN |
| `itensor_ttn` | no | not_offered | not_offered | — | — | — | 1052.0 | FAIL |  | — | UNKNOWN |

- vs `itensor_ttn`: **UNKNOWN** — peer itensor_ttn not ok in both sessions (statuses {'session1': 'not_offered', 'session2': 'not_offered'}); block speedups S1 ['—', '—'] / S2 ['—', '—']; focus/peer peak RSS median = 0.05×
- Non-ok `itensor_ttn` session1: `not_offered` — validate: NotOffered: NotOffered("ITensorNetworks 0.22.0 dense TTN constructor is broken upstream; not offered")
- Non-ok `itensor_ttn` session2: `not_offered` — validate: NotOffered: NotOffered("ITensorNetworks 0.22.0 dense TTN constructor is broken upstream; not offered")

### `ttn_contract_n16` — Native TTN contract to dense statevector, n=16, bond<=16

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `ttn` · Op: `ttn_contract` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `itensor_ttn`
- Timed scope / notes: Prepared TTN outside timer; timed full contraction to little-endian statevector.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 2.103 | 2.199 | 2.199 | 53.7 | PASS |  | — (focus) | WIN |
| `itensor_ttn` | no | ok | ok | 23.167 | 6.177 | 6.177 | 1158.8 | PASS |  | 2.82× (14.16 / 2.82) | WIN |

- vs `itensor_ttn`: **WIN** — pooled speedup 2.817 >= 1.25, session medians 14.157/2.817 >= 1.0, focus/peer peak RSS ratio 0.046 <= 2.0; block speedups S1 ['26.98', '1.33'] / S2 ['2.75', '2.88']; focus/peer peak RSS median = 0.05×

### `ttn_expect_z0_n16` — Native TTN <Z0> query, n=16, bond<=16

- **Verdict: TIE** — within +/-25% of parity (or mixed session signs) vs itensor_ttn
- Focus engine: `sf_additive` · Family: `ttn` · Op: `ttn_expect` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `itensor_ttn`
- Timed scope / notes: Prepared TTN outside timer; timed Z0 expectation query (ITensor copy outside timer because expect mutates).

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 7.233 | 9.815 | 9.157 | 52.8 | PASS |  | — (focus) | TIE |
| `itensor_ttn` | no | ok | ok | 5.394 | 25.195 | 7.553 | 1046.5 | PASS |  | 1.04× (0.83 / 2.52) | TIE |

- vs `itensor_ttn`: **TIE** — pooled paired-block median speedup 1.041 within +/-25% of parity (0.8..1.25); block speedups S1 ['1.23', '0.44'] / S2 ['0.86', '4.18']; focus/peer peak RSS median = 0.05×

### `generic_ttn_contract_n12` — Generic labeled tensor-network contraction: TTN n=12

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_generic` · Family: `ttn` · Op: `generic_contract` · Lane: `generic_contraction` · Kind: `performance` · Engines: `sf_generic`, `quimb_generic`, `tensornetwork`
- Timed scope / notes: Timed: construct framework tensors/edges from prepared labeled arrays + contract to full output statevector.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_generic` | yes | ok | ok | 0.930 | 0.894 | 0.894 | 43.4 | PASS |  | — (focus) | WIN |
| `quimb_generic` | no | ok | ok | 1.466 | 2.964 | 2.035 | 149.1 | PASS |  | 2.77× (1.86 / 3.30) | WIN |
| `tensornetwork` | no | ok | ok | 4.001 | 3.897 | 4.001 | 66.3 | PASS |  | 4.38× (4.84 / 4.38) | WIN |

- vs `quimb_generic`: **WIN** — pooled speedup 2.767 >= 1.25, session medians 1.861/3.302 >= 1.0, focus/peer peak RSS ratio 0.291 <= 2.0; block speedups S1 ['2.64', '1.08'] / S2 ['3.71', '2.89']; focus/peer peak RSS median = 0.29×
- vs `tensornetwork`: **WIN** — pooled speedup 4.380 >= 1.25, session medians 4.836/4.380 >= 1.0, focus/peer peak RSS ratio 0.655 <= 2.0; block speedups S1 ['6.30', '3.37'] / S2 ['3.62', '5.14']; focus/peer peak RSS median = 0.65×

## Family: PEPS 2D (native grids, circuits, generic contraction)

### `peps2d_grid_norm_3x3` — Identical random PEPS grid 3x3 d=2: norm

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `peps2d` · Op: `peps_grid_norm` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: Same grid arrays loaded by both engines; timed norm query on a fresh wrapper object prepared outside timer. quimb contraction max_bond=16.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 0.963 | 0.909 | 0.909 | 43.4 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 1.907 | 1.931 | 1.931 | 148.5 | PASS |  | 2.17× (3.19 / 2.17) | WIN |

- vs `quimb`: **WIN** — pooled speedup 2.172 >= 1.25, session medians 3.187/2.172 >= 1.0, focus/peer peak RSS ratio 0.292 <= 2.0; block speedups S1 ['5.49', '0.89'] / S2 ['2.70', '1.64']; focus/peer peak RSS median = 0.29×

### `peps2d_grid_expect_z_3x3` — Identical random PEPS grid 3x3 d=2: normalized <Z_center>

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `peps2d` · Op: `peps_grid_expect` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: quimb local_expectation max_bond=16, optimize=auto (validated exact at d=2 in preliminary probes).

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 1.746 | 2.109 | 1.766 | 43.4 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 28.686 | 36.112 | 31.316 | 150.2 | PASS |  | 16.44× (16.44 / 18.10) | WIN |

- vs `quimb`: **WIN** — pooled speedup 16.440 >= 1.25, session medians 16.440/18.102 >= 1.0, focus/peer peak RSS ratio 0.289 <= 2.0; block speedups S1 ['16.21', '16.67'] / S2 ['23.14', '13.07']; focus/peer peak RSS median = 0.29×

### `peps2d_grid_norm_4x4` — Identical random PEPS grid 4x4 d=2: norm

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `peps2d` · Op: `peps_grid_norm` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 1.977 | 1.555 | 1.825 | 43.5 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 4.503 | 7.310 | 5.423 | 151.1 | PASS |  | 3.30× (2.27 / 4.64) | WIN |

- vs `quimb`: **WIN** — pooled speedup 3.301 >= 1.25, session medians 2.273/4.641 >= 1.0, focus/peer peak RSS ratio 0.288 <= 2.0; block speedups S1 ['1.94', '2.60'] / S2 ['4.00', '5.28']; focus/peer peak RSS median = 0.29×

### `peps2d_grid_expect_z_4x4` — Identical random PEPS grid 4x4 d=2: normalized <Z_center>

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `peps2d` · Op: `peps_grid_expect` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 2.174 | 3.961 | 2.514 | 43.8 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 11.165 | 14.175 | 12.678 | 150.2 | PASS |  | 5.14× (5.14 / 3.96) | WIN |

- vs `quimb`: **WIN** — pooled speedup 5.135 >= 1.25, session medians 5.135/3.956 >= 1.0, focus/peer peak RSS ratio 0.292 <= 2.0; block speedups S1 ['5.13', '5.15'] / S2 ['5.23', '2.69']; focus/peer peak RSS median = 0.29×

### `peps2d_circuit_2x2_l4` — PEPS 2x2 grid circuit (4 layers) statevector, cap 16

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `peps2d` · Op: `peps_circuit` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: Timed: fresh product PEPS + apply prepared grid gates with bond cap + to_statevector extraction; TVD/fidelity computed outside timer.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 3.238 | 3.554 | 3.533 | 43.8 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 5.584 | 7.338 | 6.924 | 151.3 | PASS |  | 1.82× (1.72 / 2.08) | WIN |

- vs `quimb`: **WIN** — pooled speedup 1.820 >= 1.25, session medians 1.724/2.084 >= 1.0, focus/peer peak RSS ratio 0.289 <= 2.0; block speedups S1 ['1.72', '1.73'] / S2 ['2.25', '1.92']; focus/peer peak RSS median = 0.29×

### `peps2d_circuit_3x3_l4_chi2` — PEPS 3x3 grid circuit (4 layers) statevector, cap 2

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `peps2d` · Op: `peps_circuit` · Lane: `native_bond_sweep` · Kind: `accuracy_sweep` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: chi=2 cap is physically lossy (norm and TVD differ between engines); chi=4/8 are exact on this 3x3 depth-4 circuit.
- Accuracy target: `sf_additive`: tvd=0.166773 (FAIL vs le 0.001); `quimb`: tvd=0.0778754 (FAIL vs le 0.001)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 9.091 | 9.013 | 9.021 | 43.9 | PASS | FAIL | — (focus) | WIN |
| `quimb` | no | ok | ok | 24.167 | 33.495 | 28.509 | 156.2 | PASS | FAIL | 3.08× (2.65 / 3.72) | WIN |

- vs `quimb`: **WIN** — pooled speedup 3.084 >= 1.25, session medians 2.654/3.724 >= 1.0, focus/peer peak RSS ratio 0.281 <= 2.0; block speedups S1 ['2.85', '2.46'] / S2 ['3.32', '4.13']; focus/peer peak RSS median = 0.28×

### `peps2d_circuit_3x3_l4_chi4` — PEPS 3x3 grid circuit (4 layers) statevector, cap 4

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `peps2d` · Op: `peps_circuit` · Lane: `native_bond_sweep` · Kind: `accuracy_sweep` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: chi=2 cap is physically lossy (norm and TVD differ between engines); chi=4/8 are exact on this 3x3 depth-4 circuit.
- Accuracy target: `sf_additive`: tvd=3.02772e-15 (PASS vs le 0.001); `quimb`: tvd=4.66892e-15 (PASS vs le 0.001)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 8.795 | 14.623 | 11.781 | 44.6 | PASS | PASS | — (focus) | WIN |
| `quimb` | no | ok | ok | 25.700 | 42.440 | 34.106 | 156.9 | PASS | PASS | 2.92× (2.92 / 2.90) | WIN |

- vs `quimb`: **WIN** — pooled speedup 2.920 >= 1.25, session medians 2.920/2.904 >= 1.0, focus/peer peak RSS ratio 0.284 <= 2.0; block speedups S1 ['2.85', '2.99'] / S2 ['2.77', '3.04']; focus/peer peak RSS median = 0.28×

### `peps2d_circuit_3x3_l4_chi8` — PEPS 3x3 grid circuit (4 layers) statevector, cap 8

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `peps2d` · Op: `peps_circuit` · Lane: `native_bond_sweep` · Kind: `performance` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: Timed: fresh product PEPS + prepared grid gates with bond cap + statevector extraction.
- Accuracy target: `sf_additive`: tvd=3.02772e-15 (PASS vs le 0.001); `quimb`: tvd=4.66892e-15 (PASS vs le 0.001)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 10.420 | 12.415 | 12.415 | 44.7 | PASS | PASS | — (focus) | WIN |
| `quimb` | no | ok | ok | 31.494 | 31.159 | 31.159 | 156.9 | PASS | PASS | 2.65× (3.15 / 2.52) | WIN |

- vs `quimb`: **WIN** — pooled speedup 2.653 >= 1.25, session medians 3.151/2.516 >= 1.0, focus/peer peak RSS ratio 0.285 <= 2.0; block speedups S1 ['3.65', '2.66'] / S2 ['2.65', '2.38']; focus/peer peak RSS median = 0.28×

### `peps2d_circuit_4x4_l3_chi8` — PEPS 4x4 grid circuit (3 layers) statevector, cap 8

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `peps2d` · Op: `peps_circuit` · Lane: `native_bond_sweep` · Kind: `accuracy_sweep` · Engines: `sf_additive`, `quimb`
- Accuracy target: `sf_additive`: tvd=1.08241e-15 (PASS vs le 0.001); `quimb`: tvd=1.13806e-15 (PASS vs le 0.001)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 19.380 | 21.846 | 21.846 | 48.5 | PASS | PASS | — (focus) | WIN |
| `quimb` | no | ok | ok | 49.368 | 59.716 | 53.783 | 163.2 | PASS | PASS | 2.73× (2.67 / 2.73) | WIN |

- vs `quimb`: **WIN** — pooled speedup 2.733 >= 1.25, session medians 2.667/2.733 >= 1.0, focus/peer peak RSS ratio 0.297 <= 2.0; block speedups S1 ['2.05', '3.28'] / S2 ['2.88', '2.59']; focus/peer peak RSS median = 0.30×

### `generic_peps_contract_3x3` — Generic labeled tensor-network contraction: PEPS 3x3 d=2

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_generic` · Family: `peps2d` · Op: `generic_contract` · Lane: `generic_contraction` · Kind: `performance` · Engines: `sf_generic`, `quimb_generic`, `tensornetwork`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_generic` | yes | ok | ok | 0.652 | 0.438 | 0.497 | 43.5 | PASS |  | — (focus) | WIN |
| `quimb_generic` | no | ok | ok | 0.888 | 1.027 | 0.888 | 148.4 | PASS |  | 1.65× (1.44 / 2.51) | WIN |
| `tensornetwork` | no | ok | ok | 2.248 | 2.448 | 2.448 | 65.7 | PASS |  | 4.94× (3.80 / 5.77) | WIN |

- vs `quimb_generic`: **WIN** — pooled speedup 1.649 >= 1.25, session medians 1.440/2.513 >= 1.0, focus/peer peak RSS ratio 0.293 <= 2.0; block speedups S1 ['1.15', '1.73'] / S2 ['3.46', '1.57']; focus/peer peak RSS median = 0.29×
- vs `tensornetwork`: **WIN** — pooled speedup 4.935 >= 1.25, session medians 3.798/5.775 >= 1.0, focus/peer peak RSS ratio 0.662 <= 2.0; block speedups S1 ['2.48', '5.12'] / S2 ['6.80', '4.75']; focus/peer peak RSS median = 0.66×

## Family: PEPS 3D (solo native + generic contraction)

### `peps3d_random_norm_2x2x2` — PEPS3D random 2x2x2 d=2: norm (solo)

- **Verdict: UNKNOWN** — solo measurement (no peer engine)
- Focus engine: `sf_additive` · Family: `peps3d` · Op: `peps3d_norm` · Lane: `solo` · Kind: `solo` · Engines: `sf_additive`
- Timed scope / notes: Only Superfermion offers a native PEPS3D class in this matrix; no peer engine to compare.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 0.641 | 0.846 | 0.749 | 45.5 | PASS |  | — (focus) | UNKNOWN |


### `peps3d_random_dense_2x2x2` — PEPS3D random 2x2x2 d=2: to_statevector (solo)

- **Verdict: UNKNOWN** — solo measurement (no peer engine)
- Focus engine: `sf_additive` · Family: `peps3d` · Op: `peps3d_dense` · Lane: `solo` · Kind: `solo` · Engines: `sf_additive`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 0.313 | 0.780 | 0.518 | 45.4 | PASS |  | — (focus) | UNKNOWN |


### `peps3d_random_expect_z0_2x2x2` — PEPS3D random 2x2x2 d=2: <Z0> (solo)

- **Verdict: UNKNOWN** — solo measurement (no peer engine)
- Focus engine: `sf_additive` · Family: `peps3d` · Op: `peps3d_expect` · Lane: `solo` · Kind: `solo` · Engines: `sf_additive`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 1.906 | 1.665 | 1.680 | 45.7 | PASS |  | — (focus) | UNKNOWN |


### `generic_peps3d_contract_2x2x2` — Generic labeled tensor-network contraction: PEPS3D 2x2x2 d=2

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_generic` · Family: `peps3d` · Op: `generic_contract` · Lane: `generic_contraction` · Kind: `performance` · Engines: `sf_generic`, `quimb_generic`, `tensornetwork`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_generic` | yes | ok | ok | 0.487 | 0.486 | 0.487 | 43.6 | PASS |  | — (focus) | WIN |
| `quimb_generic` | no | ok | ok | 0.934 | 1.335 | 1.185 | 148.6 | PASS |  | 2.07× (1.91 / 3.17) | WIN |
| `tensornetwork` | no | ok | ok | 4.741 | 4.063 | 4.263 | 66.1 | PASS |  | 9.62× (9.62 / 10.63) | WIN |

- vs `quimb_generic`: **WIN** — pooled speedup 2.066 >= 1.25, session medians 1.907/3.173 >= 1.0, focus/peer peak RSS ratio 0.293 <= 2.0; block speedups S1 ['1.73', '2.09'] / S2 ['4.30', '2.05']; focus/peer peak RSS median = 0.29×
- vs `tensornetwork`: **WIN** — pooled speedup 9.624 >= 1.25, session medians 9.624/10.631 >= 1.0, focus/peer peak RSS ratio 0.659 <= 2.0; block speedups S1 ['7.61', '11.64'] / S2 ['16.63', '4.63']; focus/peer peak RSS median = 0.66×

## Family: MERA (native, solo/dense, generic contraction)

### `mera_build_n8_d2` — MERA random constructor n=8 bond=2 (native RNG, not instance-matched)

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mera` · Op: `mera_build` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: Each engine builds its own normalized random MERA from seed 5 (different RNG streams); norm^2 sanity check only.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 1.465 | 1.470 | 1.470 | 46.8 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 4.110 | 4.856 | 4.391 | 148.8 | PASS |  | 2.89× (2.82 / 3.29) | WIN |

- vs `quimb`: **WIN** — pooled speedup 2.890 >= 1.25, session medians 2.821/3.294 >= 1.0, focus/peer peak RSS ratio 0.314 <= 2.0; block speedups S1 ['2.92', '2.72'] / S2 ['2.86', '3.73']; focus/peer peak RSS median = 0.31×

### `mera_norm_n8_d2` — MERA norm n=8 bond=2 (native RNG instances)

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mera` · Op: `mera_norm` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: Fresh native MERA constructed outside timer per sample; timed norm query.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 0.185 | 0.268 | 0.185 | 46.5 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 5.084 | 3.358 | 4.764 | 149.1 | PASS |  | 28.47× (28.47 / 22.58) | WIN |

- vs `quimb`: **WIN** — pooled speedup 28.466 >= 1.25, session medians 28.466/22.579 >= 1.0, focus/peer peak RSS ratio 0.312 <= 2.0; block speedups S1 ['23.55', '33.38'] / S2 ['40.18', '4.98']; focus/peer peak RSS median = 0.31×

### `mera_expect_z0_n8_d2` — MERA <Z0> n=8 bond=2 (native RNG instances)

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mera` · Op: `mera_expect` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: Different random instances across engines; correctness gate compares native expectation with that engine's own dense statevector expectation.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 0.189 | 0.196 | 0.191 | 46.5 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 3.888 | 4.700 | 4.515 | 150.0 | PASS |  | 20.65× (20.36 / 24.68) | WIN |

- vs `quimb`: **WIN** — pooled speedup 20.653 >= 1.25, session medians 20.360/24.681 >= 1.0, focus/peer peak RSS ratio 0.310 <= 2.0; block speedups S1 ['21.74', '18.98'] / S2 ['29.80', '19.56']; focus/peer peak RSS median = 0.31×

### `mera_dense_n16_d2` — MERA dense statevector n=16 bond=2 (native RNG instances)

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mera` · Op: `mera_dense` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: Timed dense contraction; quimb to_dense and SF to_statevector (normalized to 1).

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 0.822 | 1.127 | 0.939 | 47.8 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 2.077 | 1.725 | 1.725 | 152.6 | PASS |  | 1.67× (2.57 / 1.54) | WIN |

- vs `quimb`: **WIN** — pooled speedup 1.669 >= 1.25, session medians 2.572/1.541 >= 1.0, focus/peer peak RSS ratio 0.313 <= 2.0; block speedups S1 ['1.70', '3.44'] / S2 ['1.64', '1.44']; focus/peer peak RSS median = 0.31×

### `mera_expect_z0_n16_d2` — MERA <Z0> n=16 bond=2 (native RNG instances)

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mera` · Op: `mera_expect` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: SF additive expectation/norm at n=16 contracts the 120-distinct-index double-layer network via the integer-labeled general contraction planner (62-index string-subscript limit lifted); correctness gate compares against dense statevector expectation.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 3.491 | 6.773 | 4.737 | 49.9 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 8.459 | 11.409 | 9.393 | 154.6 | PASS |  | 1.98× (2.60 / 1.74) | WIN |

- vs `quimb`: **WIN** — pooled speedup 1.984 >= 1.25, session medians 2.595/1.742 >= 1.0, focus/peer peak RSS ratio 0.323 <= 2.0; block speedups S1 ['3.18', '2.01'] / S2 ['1.96', '1.53']; focus/peer peak RSS median = 0.32×

### `generic_mera_contract_n8` — Generic labeled tensor-network contraction: MERA n=8 d=2

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_generic` · Family: `mera` · Op: `generic_contract` · Lane: `generic_contraction` · Kind: `performance` · Engines: `sf_generic`, `quimb_generic`, `tensornetwork`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_generic` | yes | ok | ok | 0.537 | 0.650 | 0.602 | 43.5 | PASS |  | — (focus) | WIN |
| `quimb_generic` | no | ok | ok | 1.134 | 1.360 | 1.187 | 148.6 | PASS |  | 2.09× (2.13 / 2.09) | WIN |
| `tensornetwork` | no | ok | ok | 2.722 | 3.164 | 2.975 | 65.7 | PASS |  | 5.09× (5.09 / 4.91) | WIN |

- vs `quimb_generic`: **WIN** — pooled speedup 2.086 >= 1.25, session medians 2.135/2.086 >= 1.0, focus/peer peak RSS ratio 0.293 <= 2.0; block speedups S1 ['2.33', '1.94'] / S2 ['2.00', '2.17']; focus/peer peak RSS median = 0.29×
- vs `tensornetwork`: **WIN** — pooled speedup 5.087 >= 1.25, session medians 5.087/4.910 >= 1.0, focus/peer peak RSS ratio 0.663 <= 2.0; block speedups S1 ['5.25', '4.92'] / S2 ['5.52', '4.30']; focus/peer peak RSS median = 0.66×

## Family: Mid-circuit measurement / feed-forward

### `mcm_teleport_m4` — MCM teleportation chain m=4 (n=12), 50 shots

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mcm` · Op: `mcm` · Lane: `native_mcm` · Kind: `performance` · Engines: `sf_core`, `aer`, `pennylane`, `cirq`
- Timed scope / notes: Timed includes fresh circuit/qnode construction + execution + sampling/counts retrieval per sample; bit check outside timer.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 2.339 | 3.182 | 2.552 | 42.6 | PASS |  | — (focus) | WIN |
| `aer` | no | ok | ok | 129.236 | 205.617 | 151.309 | 72.8 | PASS |  | 68.04× (61.83 / 70.53) | WIN |
| `pennylane` | no | ok | ok | 448.953 | 588.060 | 519.234 | 331.7 | PASS |  | 216.83× (216.83 / 216.30) | WIN |
| `cirq` | no | ok | ok | 234.598 | 292.678 | 262.049 | 198.8 | PASS |  | 108.44× (114.97 / 106.57) | WIN |

- vs `aer`: **WIN** — pooled speedup 68.037 >= 1.25, session medians 61.825/70.532 >= 1.0, focus/peer peak RSS ratio 0.585 <= 2.0; block speedups S1 ['80.90', '42.76'] / S2 ['85.88', '55.18']; focus/peer peak RSS median = 0.59×
- vs `pennylane`: **WIN** — pooled speedup 216.833 >= 1.25, session medians 216.833/216.302 >= 1.0, focus/peer peak RSS ratio 0.128 <= 2.0; block speedups S1 ['289.05', '144.62'] / S2 ['298.10', '134.50']; focus/peer peak RSS median = 0.13×
- vs `cirq`: **WIN** — pooled speedup 108.438 >= 1.25, session medians 114.968/106.570 >= 1.0, focus/peer peak RSS ratio 0.214 <= 2.0; block speedups S1 ['157.52', '72.41'] / S2 ['144.46', '68.68']; focus/peer peak RSS median = 0.21×

### `mcm_repcode_d3` — MCM repetition code d=3, 4 error patterns, 50 shots each

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mcm` · Op: `mcm` · Lane: `native_mcm` · Kind: `performance` · Engines: `sf_core`, `aer`, `pennylane`, `cirq`
- Timed scope / notes: Timed sum over 4 error patterns (none, X0, X1, X2): each build+run+counts retrieval included.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 7.683 | 8.484 | 7.950 | 42.9 | PASS |  | — (focus) | WIN |
| `aer` | no | ok | ok | 426.478 | 469.662 | 469.662 | 73.5 | PASS |  | 55.04× (55.04 / 56.26) | WIN |
| `pennylane` | no | ok | ok | 1511.157 | 1622.496 | 1582.830 | 331.2 | PASS |  | 197.68× (197.68 / 194.02) | WIN |
| `cirq` | no | ok | ok | 823.615 | 1157.160 | 945.085 | 199.3 | PASS |  | 114.25× (107.98 / 139.52) | WIN |

- vs `aer`: **WIN** — pooled speedup 55.037 >= 1.25, session medians 55.037/56.260 >= 1.0, focus/peer peak RSS ratio 0.584 <= 2.0; block speedups S1 ['60.26', '49.81'] / S2 ['48.30', '64.22']; focus/peer peak RSS median = 0.58×
- vs `pennylane`: **WIN** — pooled speedup 197.680 >= 1.25, session medians 197.680/194.018 >= 1.0, focus/peer peak RSS ratio 0.130 <= 2.0; block speedups S1 ['186.75', '208.61'] / S2 ['169.50', '218.54']; focus/peer peak RSS median = 0.13×
- vs `cirq`: **WIN** — pooled speedup 114.253 >= 1.25, session medians 107.978/139.515 >= 1.0, focus/peer peak RSS ratio 0.215 <= 2.0; block speedups S1 ['99.40', '116.56'] / S2 ['111.95', '167.09']; focus/peer peak RSS median = 0.22×

### `mcm_mbqc_n17` — MCM one-way MBQC wire N=17, 50 shots

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mcm` · Op: `mcm` · Lane: `native_mcm` · Kind: `performance` · Engines: `sf_core`, `aer`, `pennylane`, `cirq`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 130.234 | 149.317 | 132.269 | 46.9 | PASS |  | — (focus) | WIN |
| `aer` | no | ok | ok | 6037.638 | 8239.410 | 6491.753 | 75.5 | PASS |  | 52.62× (46.75 / 54.85) | WIN |
| `pennylane` | no | ok | ok | 12768.456 | 17024.353 | 13871.028 | 339.1 | PASS |  | 107.64× (98.49 / 114.73) | WIN |
| `cirq` | no | ok | ok | 690.762 | 896.850 | 771.926 | 204.4 | PASS |  | 5.33× (5.33 / 6.22) | WIN |

- vs `aer`: **WIN** — pooled speedup 52.620 >= 1.25, session medians 46.751/54.848 >= 1.0, focus/peer peak RSS ratio 0.621 <= 2.0; block speedups S1 ['41.04', '52.47'] / S2 ['56.92', '52.77']; focus/peer peak RSS median = 0.62×
- vs `pennylane`: **WIN** — pooled speedup 107.643 >= 1.25, session medians 98.490/114.731 >= 1.0, focus/peer peak RSS ratio 0.138 <= 2.0; block speedups S1 ['91.95', '105.03'] / S2 ['110.26', '119.21']; focus/peer peak RSS median = 0.14×
- vs `cirq`: **WIN** — pooled speedup 5.326 >= 1.25, session medians 5.326/6.219 >= 1.0, focus/peer peak RSS ratio 0.229 <= 2.0; block speedups S1 ['5.01', '5.64'] / S2 ['4.89', '7.55']; focus/peer peak RSS median = 0.23×

### `mcm_teleport_mps_n120_m40` — MCM teleportation chain m=40 (n=120), MPS bond 64, 64 shots

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mcm` · Op: `mcm` · Lane: `native_mcm_mps` · Kind: `performance` · Engines: `sf_core`, `aer`
- Timed scope / notes: SF native MPS MCM vs Aer matrix_product_state max_bond_dimension=64; full construction+run+counts inside timer.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 33.086 | 37.111 | 35.357 | 43.2 | PASS |  | — (focus) | WIN |
| `aer` | no | ok | ok | 153.869 | 184.066 | 172.946 | 78.2 | PASS |  | 4.96× (4.66 / 4.96) | WIN |

- vs `aer`: **WIN** — pooled speedup 4.960 >= 1.25, session medians 4.658/4.960 >= 1.0, focus/peer peak RSS ratio 0.552 <= 2.0; block speedups S1 ['5.04', '4.27'] / S2 ['5.00', '4.92']; focus/peer peak RSS median = 0.55×

## Accuracy targets and time-to-target

Bond-cap sweep rows (`kind=accuracy_sweep`) characterize accuracy at intermediate caps; where the cap is physically lossy the per-row notes document the relaxed state-retention check, while exact rows still require norm_sq=1 within 1e-5. Sweep rows remain in the headline verdict counts under the same pre-registered rule, and their timings are the same two-session ABBA paired-block medians as performance rows.

### Group `mps/mps_circuit_expectation` — target: `zz` abs_le 0.01

| Row | Engine | Metric value | Target | Both sessions ok | Pooled median (ms) |
|---|---|---:|---|---|---:|
| `mps_qft_n50` | `sf_core` | 0 | PASS | yes | 8.000 |
| `mps_qft_n50` | `aer` | -3.69779e-32 | PASS | yes | 103.174 |
| `mps_qft_n100` | `sf_core` | 0 | PASS | yes | 34.554 |
| `mps_qft_n100` | `aer` | -1.47911e-31 | PASS | yes | 425.454 |
| `mps_qft_n200` | `sf_core` | 0 | PASS | yes | 143.482 |
| `mps_qft_n200` | `aer` | -1.72563e-31 | PASS | yes | 1906.789 |

First passing row per engine (time-to-target):

| Engine | First passing row | Metric value | Pooled median (ms) |
|---|---|---:|---:|
| `sf_core` | `mps_qft_n50` | 0 | 8.000 |
| `aer` | `mps_qft_n50` | -3.69779e-32 | 103.174 |

### Group `mps/mps_bond_tvd` — target: `tvd` le 0.001

| Row | Engine | Metric value | Target | Both sessions ok | Pooled median (ms) |
|---|---|---:|---|---|---:|
| `mps_bond_tvd_n16_chi2` | `sf_core` | 0.0407689 | FAIL | yes | 6.729 |
| `mps_bond_tvd_n16_chi2` | `sf_additive` | 0.0407689 | FAIL | yes | 18.312 |
| `mps_bond_tvd_n16_chi2` | `aer` | 0.0407567 | FAIL | yes | 87.387 |
| `mps_bond_tvd_n16_chi2` | `quimb` | 0.0407689 | FAIL | yes | 48.738 |
| `mps_bond_tvd_n16_chi2` | `tenpy` | 0.0407663 | FAIL | yes | 294.923 |
| `mps_bond_tvd_n16_chi2` | `itensor` | 0.0407689 | FAIL | yes | 60.472 |
| `mps_bond_tvd_n16_chi4` | `sf_core` | 1.08837e-15 | PASS | yes | 7.848 |
| `mps_bond_tvd_n16_chi4` | `sf_additive` | 1.13677e-15 | PASS | yes | 9.465 |
| `mps_bond_tvd_n16_chi4` | `aer` | 4.86382e-11 | PASS | yes | 75.294 |
| `mps_bond_tvd_n16_chi4` | `quimb` | 1.09694e-15 | PASS | yes | 45.289 |
| `mps_bond_tvd_n16_chi4` | `tenpy` | 1.0557e-15 | PASS | yes | 297.120 |
| `mps_bond_tvd_n16_chi4` | `itensor` | 1.08229e-15 | PASS | yes | 50.860 |
| `mps_bond_tvd_n16_chi8` | `sf_core` | 1.08837e-15 | PASS | yes | 10.231 |
| `mps_bond_tvd_n16_chi8` | `sf_additive` | 9.5127e-16 | PASS | yes | 13.022 |
| `mps_bond_tvd_n16_chi8` | `aer` | 4.86382e-11 | PASS | yes | 101.077 |
| `mps_bond_tvd_n16_chi8` | `quimb` | 9.5532e-16 | PASS | yes | 54.127 |
| `mps_bond_tvd_n16_chi8` | `tenpy` | 1.0557e-15 | PASS | yes | 312.853 |
| `mps_bond_tvd_n16_chi8` | `itensor` | 1.08229e-15 | PASS | yes | 48.822 |

First passing row per engine (time-to-target):

| Engine | First passing row | Metric value | Pooled median (ms) |
|---|---|---:|---:|
| `sf_core` | `mps_bond_tvd_n16_chi4` | 1.08837e-15 | 7.848 |
| `sf_additive` | `mps_bond_tvd_n16_chi4` | 1.13677e-15 | 9.465 |
| `aer` | `mps_bond_tvd_n16_chi4` | 4.86382e-11 | 75.294 |
| `quimb` | `mps_bond_tvd_n16_chi4` | 1.09694e-15 | 45.289 |
| `tenpy` | `mps_bond_tvd_n16_chi4` | 1.0557e-15 | 297.120 |
| `itensor` | `mps_bond_tvd_n16_chi4` | 1.08229e-15 | 50.860 |

### Group `mps/mps_bond_expectation` — target: `zz` abs_diff_le 1e-06 (ref 0.13336252323098585)

| Row | Engine | Metric value | Target | Both sessions ok | Pooled median (ms) |
|---|---|---:|---|---|---:|
| `mps_bond_exp_n200_chi8` | `sf_core` | 0.132839 | FAIL | yes | 102.738 |
| `mps_bond_exp_n200_chi8` | `aer` | 0.133375 | FAIL | yes | 158.171 |
| `mps_bond_exp_n200_chi8` | `itensor` | 0.133374 | FAIL | yes | 2088.123 |
| `mps_bond_exp_n200_chi16` | `sf_core` | 0.133362 | PASS | yes | 319.314 |
| `mps_bond_exp_n200_chi16` | `aer` | 0.133363 | PASS | yes | 335.730 |
| `mps_bond_exp_n200_chi16` | `itensor` | 0.133363 | PASS | yes | 2814.493 |
| `mps_bond_exp_n200_chi32` | `sf_core` | 0.133363 | PASS | yes | 818.449 |
| `mps_bond_exp_n200_chi32` | `aer` | 0.133363 | PASS | yes | 690.527 |
| `mps_bond_exp_n200_chi32` | `itensor` | 0.133363 | PASS | yes | 3485.478 |
| `mps_bond_exp_n200_chi64` | `sf_core` | 0.133363 | PASS | yes | 778.570 |
| `mps_bond_exp_n200_chi64` | `aer` | 0.133363 | PASS | yes | 681.078 |
| `mps_bond_exp_n200_chi64` | `itensor` | 0.133363 | PASS | yes | 3298.777 |

First passing row per engine (time-to-target):

| Engine | First passing row | Metric value | Pooled median (ms) |
|---|---|---:|---:|
| `sf_core` | `mps_bond_exp_n200_chi16` | 0.133362 | 319.314 |
| `aer` | `mps_bond_exp_n200_chi16` | 0.133363 | 335.730 |
| `itensor` | `mps_bond_exp_n200_chi16` | 0.133363 | 2814.493 |

### Group `peps2d/peps_circuit` — target: `tvd` le 0.001

| Row | Engine | Metric value | Target | Both sessions ok | Pooled median (ms) |
|---|---|---:|---|---|---:|
| `peps2d_circuit_3x3_l4_chi2` | `sf_additive` | 0.166773 | FAIL | yes | 9.021 |
| `peps2d_circuit_3x3_l4_chi2` | `quimb` | 0.0778754 | FAIL | yes | 28.509 |
| `peps2d_circuit_3x3_l4_chi4` | `sf_additive` | 3.02772e-15 | PASS | yes | 11.781 |
| `peps2d_circuit_3x3_l4_chi4` | `quimb` | 4.66892e-15 | PASS | yes | 34.106 |
| `peps2d_circuit_3x3_l4_chi8` | `sf_additive` | 3.02772e-15 | PASS | yes | 12.415 |
| `peps2d_circuit_3x3_l4_chi8` | `quimb` | 4.66892e-15 | PASS | yes | 31.159 |
| `peps2d_circuit_4x4_l3_chi8` | `sf_additive` | 1.08241e-15 | PASS | yes | 21.846 |
| `peps2d_circuit_4x4_l3_chi8` | `quimb` | 1.13806e-15 | PASS | yes | 53.783 |

First passing row per engine (time-to-target):

| Engine | First passing row | Metric value | Pooled median (ms) |
|---|---|---:|---:|
| `sf_additive` | `peps2d_circuit_3x3_l4_chi4` | 3.02772e-15 | 11.781 |
| `quimb` | `peps2d_circuit_3x3_l4_chi4` | 4.66892e-15 | 34.106 |

## Generic labeled contraction lane

| Row | Network | Focus | Focus pooled median (ms) | Peer speedups | Verdict |
|---|---|---|---:|---|---|
| `generic_ttn_contract_n12` | ttn/generic_ttn12 | `sf_generic` | 0.894 | `quimb_generic` 2.77× (WIN); `tensornetwork` 4.38× (WIN) | **WIN** |
| `generic_peps_contract_3x3` | peps2d/generic_peps3x3 | `sf_generic` | 0.497 | `quimb_generic` 1.65× (WIN); `tensornetwork` 4.94× (WIN) | **WIN** |
| `generic_peps3d_contract_2x2x2` | peps3d/generic_peps3d | `sf_generic` | 0.487 | `quimb_generic` 2.07× (WIN); `tensornetwork` 9.62× (WIN) | **WIN** |
| `generic_mera_contract_n8` | mera/generic_mera8 | `sf_generic` | 0.602 | `quimb_generic` 2.09× (WIN); `tensornetwork` 5.09× (WIN) | **WIN** |

## Solo measurements (not wins)

| Row | Focus | Pooled median (ms) | Peak RSS median (MB) | Correctness | Note |
|---|---|---:|---:|---|---|
| `peps3d_random_norm_2x2x2` | `sf_additive` | 0.749 | 45.5 | PASS | Only Superfermion offers a native PEPS3D class in this matrix; no peer engine to compare. |
| `peps3d_random_dense_2x2x2` | `sf_additive` | 0.518 | 45.4 | PASS |  |
| `peps3d_random_expect_z0_2x2x2` | `sf_additive` | 1.680 | 45.7 | PASS |  |

Solo rows have no peer engine in this matrix and are reported as `UNKNOWN`, never as wins.

## Not measured, not offered, and failed cells

Non-ok cell outcomes across both sessions (errors, wall-timeouts `over_budget`, and `not_offered`):

| Row | Engine | Session 1 | Session 2 | Reason (truncated) |
|---|---|---|---|---|
| `ttn_from_dense_brick4_n16` | `itensor_ttn` | not_offered | not_offered | validate: NotOffered: NotOffered("ITensorNetworks 0.22.0 dense TTN constructor is broken upstream; not offered") \| validate: NotOffered: NotOffered("ITensorNetworks 0.22.0 dense TTN constructor is broken upstream; not offered") |

Pre-registered scope exclusions / not-measured notes:

- `mps_brick12_n200`: quimb and tenpy not measured here (preliminary probes exceeded session budget); documented as not measured.

## Limitations

- MERA and PEPS3D random native instances are generated by each engine's own RNG stream and are not instance-matched; correctness is checked against each engine's own dense contraction/scalar invariants.
- quimb and TeNPy are not measured on mps_brick12_n200 (preliminary probes exceeded session budget); documented as not measured.
- Superfermion additive MERA norm/expectation at n=16 evaluates a 120-distinct-index double-layer network through the general integer-labeled opt_einsum-planned contraction path (tensordot/batched execution), which lifts the former 62-distinct-index string-subscript ceiling.
- ITensorNetworks 0.22.0 dense TTN constructor is broken; ttn_from_dense_brick4_n16 is not_offered for itensor_ttn.
- Truncation strategies differ by native engine (SVD cutoff/max_bond conventions); fixed bond caps and accuracy gates bound the comparison.
- MCM timing includes fresh circuit/qnode construction plus execution and counts retrieval per sample; shots=50 (teleport/repcode/mbqc) and 64 (teleport_mps) to keep session runtime bounded.
- Superfermion core engine (sf_core) is timed through its Python circuit/IR wrapper (circuit -> to_ir -> simulate_to_state/expectation), with the Rust extension single-threaded under SF_THREADS=1/OMP_NUM_THREADS=1.
- ITensor MPS expectations are evaluated natively as apply-Z + inner product (no dedicated MPO expectation call in this harness); ITensor MPO build timing includes OpSum assembly + MPO conversion; ITensor dense-vector extraction JIT is absorbed in validate/warmup before timed samples.
- ITensorNetworks TTN expectation deep-copies the TTN outside the timer because expect mutates its input; TTN gate timing includes fresh product TTN construction + precomputed operator applications.
- Generic contraction timing includes constructing the framework tensor-network objects from prepared labeled arrays (sf_generic add_tensor, quimb Tensor/TensorNetwork, tensornetwork Node/connect) plus contraction to the output statevector.
- quimb MERA resets the global quimb RNG with qu.seed_rand(seed) immediately before each MERA.rand call; native RNG streams still differ from Superfermion, so random instances are not matched.
- TeNPy gate application is grouped into brick layers with per-layer compress_svd(chi_max, svd_min=1e-14); this matches the harness bond-cap semantics but is not identical to per-gate truncation.
- quimb PEPS local expectations use local_expectation(max_bond=16, optimize='auto'); identical-grid norms/expectations are cross-checked between SF and quimb at 1e-6 during input preparation.
- All row workers are spawned and validated before timed blocks but only one engine executes at a time during a block (ABBA alternates engines); idle workers stay resident, so RSS is per-process peak working set not total system memory.
- Superfermion untruncated MPO.from_pauli_terms construction uses an additive fast path (suffix-state ids, inline SVD rank pruning, cached Pauli basis contraction) with the original TT-SVD implementation retained as fallback for truncated builds and reference checks; verified equivalent bond ranks, discarded weight/events and dense tensors.
- Superfermion statevector mid-circuit simulation (simulate_dynamic) uses an additive fast path that hoists the unconditional gate prefix and contracts collapsed qubits; for fixed seeds it reproduces the legacy trajectory replay bit-for-bit, and the legacy path remains reachable via SF_DYNAMIC_LEGACY=1.
- Measurements are from a single shared Windows machine with pinned single-thread libraries; absolute milliseconds may vary across runs, while verdicts rely on paired block medians across two sessions.
- Per-engine timing scopes are specified in each row's notes (e.g., ITensor MPO build includes OpSum assembly; ITensor MPS expectation uses apply-Z + inner; generic contraction includes framework tensor construction; MCM includes fresh circuit/qnode construction + run + counts/sample retrieval).

## Reproduction

```powershell
cd c:\Users\ASUS\OneDrive\Desktop\sfdocs\superfermion\benchmarks\tensor_networks_head_to_head
D:\sf_bench_venv\Scripts\python.exe prepare_inputs.py
D:\sf_bench_venv\Scripts\python.exe run_head_to_head.py --session all
D:\sf_bench_venv\Scripts\python.exe report.py
```

Raw records: `results/session1.jsonl`, `results/session2.jsonl`, metas `results/session{1,2}_meta.json`, worker logs `results/logs/session{1,2}/`, validation `results/validation_report.json`, scorecard `results/scorecard.json`.

