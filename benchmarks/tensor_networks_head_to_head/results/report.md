# Superfermion 0.1.32 Head-to-Head Tensor-Network Benchmark Report

- Generated (UTC): `2026-12-30T03:34:38.866490+00:00`
- Protocol: `sf-tn-h2h-v1` · Manifest SHA-256: `15b5282e0868f587d96637f7c3b542c071f41f073203a88e0944093e2f69d606`
- Superfermion version: `0.1.32` · Python: `D:\sf_bench_venv\Scripts\python.exe` · Julia: `D:\sf_bench_venv\julia_env\pyjuliapkg\install\bin\julia.exe`
- Raw data: `results/session1.jsonl`, `results/session2.jsonl` · Validation: `results/validation_report.json` (ok=True, problems=0, warnings=2) · Scorecard: `results/scorecard.json`

## Verdict summary

| Verdict | Rows |
|---|---:|
| WIN | 37 |
| LOSS | 3 |
| TIE | 6 |
| UNKNOWN | 4 |
| **Total** | **50** |

By row kind:

| Kind | WIN | LOSS | TIE | UNKNOWN | Rows |
|---|---:|---:|---:|---:|---:|
| performance | 32 | 1 | 5 | 1 | 39 |
| accuracy_sweep | 5 | 2 | 1 | 0 | 8 |
| solo | 0 | 0 | 0 | 3 | 3 |

By family:

| Family | WIN | LOSS | TIE | UNKNOWN | Rows |
|---|---:|---:|---:|---:|---:|
| mps | 9 | 3 | 2 | 0 | 14 |
| mpo | 4 | 0 | 3 | 0 | 7 |
| ttn | 3 | 0 | 1 | 1 | 5 |
| peps2d | 10 | 0 | 0 | 0 | 10 |
| peps3d | 1 | 0 | 0 | 3 | 4 |
| mera | 6 | 0 | 0 | 0 | 6 |
| mcm | 4 | 0 | 0 | 0 | 4 |

Peer comparisons (84 total): WIN=74, LOSS=3, TIE=6, UNKNOWN=1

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
| `mps_brick4_n200` | mps | native | performance | `sf_core` | **WIN** | `aer` 8.61× (WIN); `quimb` 116.38× (WIN); `tenpy` 666.64× (WIN); `itensor` 124.72× (WIN) |
| `mps_brick12_n200` | mps | native | performance | `sf_core` | **LOSS** | `aer` 0.79× (LOSS); `itensor` 4.28× (WIN) |
| `mps_brick4_n1000` | mps | native | performance | `sf_core` | **WIN** | `aer` 8.19× (WIN) |
| `mps_qft_n50` | mps | native | performance | `sf_core` | **WIN** | `aer` 13.74× (WIN) |
| `mps_qft_n100` | mps | native | performance | `sf_core` | **WIN** | `aer` 12.86× (WIN) |
| `mps_qft_n200` | mps | native | performance | `sf_core` | **WIN** | `aer` 12.77× (WIN) |
| `mps_additive_brick4_n120` | mps | native_additive | performance | `sf_additive` | **WIN** | `quimb` 10.39× (WIN) |
| `mps_bond_tvd_n16_chi2` | mps | native_bond_sweep | accuracy_sweep | `sf_core` | **WIN** | `sf_additive` 1.75× (WIN); `aer` 11.25× (WIN); `quimb` 6.14× (WIN); `tenpy` 36.83× (WIN); `itensor` 6.17× (WIN) |
| `mps_bond_tvd_n16_chi4` | mps | native_bond_sweep | performance | `sf_core` | **WIN** | `sf_additive` 1.46× (WIN); `aer` 9.70× (WIN); `quimb` 5.44× (WIN); `tenpy` 31.96× (WIN); `itensor` 4.95× (WIN) |
| `mps_bond_tvd_n16_chi8` | mps | native_bond_sweep | performance | `sf_core` | **TIE** | `sf_additive` 1.18× (TIE); `aer` 9.97× (WIN); `quimb` 5.60× (WIN); `tenpy` 30.25× (WIN); `itensor` 5.44× (WIN) |
| `mps_bond_exp_n200_chi8` | mps | native_bond_sweep | accuracy_sweep | `sf_core` | **WIN** | `aer` 1.55× (WIN); `itensor` 18.88× (WIN) |
| `mps_bond_exp_n200_chi16` | mps | native_bond_sweep | accuracy_sweep | `sf_core` | **TIE** | `aer` 1.02× (TIE); `itensor` 7.30× (WIN) |
| `mps_bond_exp_n200_chi32` | mps | native_bond_sweep | accuracy_sweep | `sf_core` | **LOSS** | `aer` 0.75× (LOSS); `itensor` 3.55× (WIN) |
| `mps_bond_exp_n200_chi64` | mps | native_bond_sweep | accuracy_sweep | `sf_core` | **LOSS** | `aer` 0.80× (LOSS); `itensor` 3.88× (WIN) |
| `mpo_heis_build_n64` | mpo | specialized | performance | `sf_additive` | **WIN** | `quimb` 1.91× (WIN); `tenpy` 273.93× (WIN) |
| `mpo_heis_expect_n64` | mpo | specialized | performance | `sf_additive` | **WIN** | `quimb` 9.89× (WIN); `tenpy` 38.96× (WIN) |
| `mpo_heis_apply_n32` | mpo | specialized | performance | `sf_additive` | **WIN** | `quimb` 2.83× (WIN); `tenpy` 24.98× (WIN) |
| `mpo_generic_heis_build_n32` | mpo | generic_builder | performance | `sf_additive` | **TIE** | `quimb` 175.52× (WIN); `itensor` 1.13× (TIE) |
| `mpo_generic_heis_expect_n32` | mpo | generic_builder | performance | `sf_additive` | **TIE** | `quimb` 14.30× (WIN); `itensor` 1.09× (TIE) |
| `mpo_generic_heis_apply_n24` | mpo | generic_builder | performance | `sf_additive` | **WIN** | `quimb` 4.69× (WIN); `itensor` 1.47× (WIN) |
| `mpo_generic_tfim_build_n32` | mpo | generic_builder | performance | `sf_additive` | **TIE** | `quimb` 126.11× (WIN); `itensor` 0.88× (TIE) |
| `ttn_gate_brick4_n16` | ttn | native | performance | `sf_additive` | **WIN** | `itensor_ttn` 3.14× (WIN) |
| `ttn_from_dense_brick4_n16` | ttn | native | performance | `sf_additive` | **UNKNOWN** | `itensor_ttn` —× (UNKNOWN) |
| `ttn_contract_n16` | ttn | native | performance | `sf_additive` | **WIN** | `itensor_ttn` 2.17× (WIN) |
| `ttn_expect_z0_n16` | ttn | native | performance | `sf_additive` | **TIE** | `itensor_ttn` 0.93× (TIE) |
| `generic_ttn_contract_n12` | ttn | generic_contraction | performance | `sf_generic` | **WIN** | `quimb_generic` 1.86× (WIN); `tensornetwork` 4.27× (WIN) |
| `peps2d_grid_norm_3x3` | peps2d | native | performance | `sf_additive` | **WIN** | `quimb` 2.03× (WIN) |
| `peps2d_grid_expect_z_3x3` | peps2d | native | performance | `sf_additive` | **WIN** | `quimb` 21.39× (WIN) |
| `peps2d_grid_norm_4x4` | peps2d | native | performance | `sf_additive` | **WIN** | `quimb` 2.85× (WIN) |
| `peps2d_grid_expect_z_4x4` | peps2d | native | performance | `sf_additive` | **WIN** | `quimb` 4.08× (WIN) |
| `peps2d_circuit_2x2_l4` | peps2d | native | performance | `sf_additive` | **WIN** | `quimb` 2.10× (WIN) |
| `peps2d_circuit_3x3_l4_chi2` | peps2d | native_bond_sweep | accuracy_sweep | `sf_additive` | **WIN** | `quimb` 3.61× (WIN) |
| `peps2d_circuit_3x3_l4_chi4` | peps2d | native_bond_sweep | accuracy_sweep | `sf_additive` | **WIN** | `quimb` 3.02× (WIN) |
| `peps2d_circuit_3x3_l4_chi8` | peps2d | native_bond_sweep | performance | `sf_additive` | **WIN** | `quimb` 3.06× (WIN) |
| `peps2d_circuit_4x4_l3_chi8` | peps2d | native_bond_sweep | accuracy_sweep | `sf_additive` | **WIN** | `quimb` 2.99× (WIN) |
| `generic_peps_contract_3x3` | peps2d | generic_contraction | performance | `sf_generic` | **WIN** | `quimb_generic` 2.19× (WIN); `tensornetwork` 4.26× (WIN) |
| `peps3d_random_norm_2x2x2` | peps3d | solo | solo | `sf_additive` | **UNKNOWN** | solo (no peer engine) |
| `peps3d_random_dense_2x2x2` | peps3d | solo | solo | `sf_additive` | **UNKNOWN** | solo (no peer engine) |
| `peps3d_random_expect_z0_2x2x2` | peps3d | solo | solo | `sf_additive` | **UNKNOWN** | solo (no peer engine) |
| `generic_peps3d_contract_2x2x2` | peps3d | generic_contraction | performance | `sf_generic` | **WIN** | `quimb_generic` 1.89× (WIN); `tensornetwork` 9.69× (WIN) |
| `mera_build_n8_d2` | mera | native | performance | `sf_additive` | **WIN** | `quimb` 3.28× (WIN) |
| `mera_norm_n8_d2` | mera | native | performance | `sf_additive` | **WIN** | `quimb` 18.84× (WIN) |
| `mera_expect_z0_n8_d2` | mera | native | performance | `sf_additive` | **WIN** | `quimb` 20.30× (WIN) |
| `mera_dense_n16_d2` | mera | native | performance | `sf_additive` | **WIN** | `quimb` 1.62× (WIN) |
| `mera_expect_z0_n16_d2` | mera | native | performance | `sf_additive` | **WIN** | `quimb` 2.12× (WIN) |
| `generic_mera_contract_n8` | mera | generic_contraction | performance | `sf_generic` | **WIN** | `quimb_generic` 1.87× (WIN); `tensornetwork` 4.75× (WIN) |
| `mcm_teleport_m4` | mcm | native_mcm | performance | `sf_core` | **WIN** | `aer` 68.38× (WIN); `pennylane` 242.46× (WIN); `cirq` 122.88× (WIN) |
| `mcm_repcode_d3` | mcm | native_mcm | performance | `sf_core` | **WIN** | `aer` 57.87× (WIN); `pennylane` 198.81× (WIN); `cirq` 136.49× (WIN) |
| `mcm_mbqc_n17` | mcm | native_mcm | performance | `sf_core` | **WIN** | `aer` 56.15× (WIN); `pennylane` 118.12× (WIN); `cirq` 5.93× (WIN) |
| `mcm_teleport_mps_n120_m40` | mcm | native_mcm_mps | performance | `sf_core` | **WIN** | `aer` 4.63× (WIN) |

Speedup× is `peer_time / focus_time` from paired block medians (>1 means Superfermion is faster).

## Family: MPS (native, additive Python, bond/TVD sweeps)

### `mps_brick4_n200` — MPS brick4 circuit <Z0 Zlast>, n=200, bond 64

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_circuit_expectation` · Lane: `native` · Kind: `performance` · Engines: `sf_core`, `aer`, `quimb`, `tenpy`, `itensor`
- Timed scope / notes: Timed: fresh \|0> MPS + apply all prepared gates at bond<=64 + expectation of Z0*Z199 (native query included).

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 4.077 | 3.658 | 3.754 | 43.6 | PASS |  | — (focus) | WIN |
| `aer` | no | ok | ok | 34.551 | 31.315 | 32.984 | 74.8 | PASS |  | 8.61× (8.61 / 8.61) | WIN |
| `quimb` | no | ok | ok | 448.446 | 424.385 | 437.285 | 158.8 | PASS |  | 116.38× (111.59 / 116.64) | WIN |
| `tenpy` | no | ok | ok | 2530.070 | 2462.324 | 2494.840 | 114.2 | PASS |  | 666.64× (628.74 / 675.97) | WIN |
| `itensor` | no | ok | ok | 475.578 | 467.861 | 468.288 | 1054.5 | PASS |  | 124.72× (117.95 / 128.45) | WIN |

- vs `aer`: **WIN** — pooled speedup 8.612 >= 1.25, session medians 8.607/8.612 >= 1.0, focus/peer peak RSS ratio 0.583 <= 2.0; block speedups S1 ['7.44', '9.78'] / S2 ['7.82', '9.41']; focus/peer peak RSS median = 0.58×
- vs `quimb`: **WIN** — pooled speedup 116.378 >= 1.25, session medians 111.589/116.635 >= 1.0, focus/peer peak RSS ratio 0.275 <= 2.0; block speedups S1 ['97.55', '125.63'] / S2 ['107.12', '126.15']; focus/peer peak RSS median = 0.27×
- vs `tenpy`: **WIN** — pooled speedup 666.643 >= 1.25, session medians 628.737/675.968 >= 1.0, focus/peer peak RSS ratio 0.382 <= 2.0; block speedups S1 ['556.86', '700.61'] / S2 ['632.67', '719.26']; focus/peer peak RSS median = 0.38×
- vs `itensor`: **WIN** — pooled speedup 124.717 >= 1.25, session medians 117.952/128.453 >= 1.0, focus/peer peak RSS ratio 0.041 <= 2.0; block speedups S1 ['106.49', '129.42'] / S2 ['120.01', '136.89']; focus/peer peak RSS median = 0.04×

### `mps_brick12_n200` — MPS brick12 stress circuit <Z0 Zlast>, n=200, bond 64

- **Verdict: LOSS** — loses to aer by the pooled speedup rule
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_circuit_expectation` · Lane: `native` · Kind: `performance` · Engines: `sf_core`, `aer`, `itensor`
- Timed scope / notes: quimb and tenpy not measured here (preliminary probes exceeded session budget); documented as not measured.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 555.723 | 564.073 | 560.258 | 72.9 | PASS |  | — (focus) | LOSS |
| `aer` | no | ok | ok | 442.754 | 447.809 | 445.896 | 88.7 | PASS |  | 0.79× (0.80 / 0.79) | LOSS |
| `itensor` | no | ok | ok | 2268.061 | 2496.330 | 2413.232 | 1237.5 | PASS |  | 4.28× (4.08 / 4.43) | WIN |

- vs `aer`: **LOSS** — pooled paired-block median speedup 0.794 <= 0.8 (focus >=25% slower); block speedups S1 ['0.79', '0.81'] / S2 ['0.79', '0.80']; focus/peer peak RSS median = 0.82×
- vs `itensor`: **WIN** — pooled speedup 4.282 >= 1.25, session medians 4.079/4.427 >= 1.0, focus/peer peak RSS ratio 0.059 <= 2.0; block speedups S1 ['4.37', '3.79'] / S2 ['4.19', '4.66']; focus/peer peak RSS median = 0.06×

### `mps_brick4_n1000` — MPS brick4 width ladder <Z0 Zlast>, n=1000, bond 64

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_circuit_expectation` · Lane: `native` · Kind: `performance` · Engines: `sf_core`, `aer`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 18.832 | 18.008 | 18.472 | 49.7 | PASS |  | — (focus) | WIN |
| `aer` | no | ok | ok | 149.877 | 150.873 | 149.877 | 88.2 | PASS |  | 8.19× (7.96 / 8.37) | WIN |

- vs `aer`: **WIN** — pooled speedup 8.195 >= 1.25, session medians 7.963/8.375 >= 1.0, focus/peer peak RSS ratio 0.564 <= 2.0; block speedups S1 ['7.81', '8.12'] / S2 ['8.48', '8.27']; focus/peer peak RSS median = 0.56×

### `mps_qft_n50` — MPS QFT <Z0>, <Z0 Zlast>, n=50, bond 64

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_circuit_expectation` · Lane: `native` · Kind: `performance` · Engines: `sf_core`, `aer`
- Timed scope / notes: QFT\|0> has uniform amplitudes; exact single-qubit and two-qubit endpoint Z expectations are 0. Checks bound truncation bias.
- Accuracy target: `sf_core`: zz=0 (PASS vs abs_le 0.01); `aer`: zz=-3.69779e-32 (PASS vs abs_le 0.01)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 6.775 | 6.758 | 6.767 | 43.6 | PASS | PASS | — (focus) | WIN |
| `aer` | no | ok | ok | 93.829 | 91.599 | 93.522 | 75.6 | PASS | PASS | 13.74× (13.85 / 13.55) | WIN |

- vs `aer`: **WIN** — pooled speedup 13.739 >= 1.25, session medians 13.850/13.552 >= 1.0, focus/peer peak RSS ratio 0.576 <= 2.0; block speedups S1 ['13.65', '14.05'] / S2 ['13.83', '13.28']; focus/peer peak RSS median = 0.58×

### `mps_qft_n100` — MPS QFT <Z0>, <Z0 Zlast>, n=100, bond 64

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_circuit_expectation` · Lane: `native` · Kind: `performance` · Engines: `sf_core`, `aer`
- Timed scope / notes: QFT\|0> has uniform amplitudes; exact single-qubit and two-qubit endpoint Z expectations are 0. Checks bound truncation bias.
- Accuracy target: `sf_core`: zz=0 (PASS vs abs_le 0.01); `aer`: zz=-1.47911e-31 (PASS vs abs_le 0.01)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 28.844 | 29.257 | 29.048 | 48.8 | PASS | PASS | — (focus) | WIN |
| `aer` | no | ok | ok | 371.365 | 373.203 | 373.090 | 84.8 | PASS | PASS | 12.86× (12.88 / 12.76) | WIN |

- vs `aer`: **WIN** — pooled speedup 12.863 >= 1.25, session medians 12.875/12.758 >= 1.0, focus/peer peak RSS ratio 0.575 <= 2.0; block speedups S1 ['12.94', '12.81'] / S2 ['12.60', '12.92']; focus/peer peak RSS median = 0.57×

### `mps_qft_n200` — MPS QFT <Z0>, <Z0 Zlast>, n=200, bond 64

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_circuit_expectation` · Lane: `native` · Kind: `performance` · Engines: `sf_core`, `aer`
- Timed scope / notes: QFT\|0> has uniform amplitudes; exact single-qubit and two-qubit endpoint Z expectations are 0. Checks bound truncation bias.
- Accuracy target: `sf_core`: zz=0 (PASS vs abs_le 0.01); `aer`: zz=-1.72563e-31 (PASS vs abs_le 0.01)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 121.041 | 119.562 | 121.041 | 70.2 | PASS | PASS | — (focus) | WIN |
| `aer` | no | ok | ok | 1545.795 | 1549.732 | 1549.732 | 122.3 | PASS | PASS | 12.77× (12.77 / 12.97) | WIN |

- vs `aer`: **WIN** — pooled speedup 12.772 >= 1.25, session medians 12.772/12.974 >= 1.0, focus/peer peak RSS ratio 0.574 <= 2.0; block speedups S1 ['12.69', '12.86'] / S2 ['12.58', '13.37']; focus/peer peak RSS median = 0.57×

### `mps_additive_brick4_n120` — Additive Python MPS brick4 <Z0 Zlast>, n=120, bond 64

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mps` · Op: `mps_circuit_expectation` · Lane: `native_additive` · Kind: `performance` · Engines: `sf_additive`, `quimb`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 25.122 | 23.996 | 23.996 | 43.8 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 249.294 | 249.428 | 249.294 | 156.8 | PASS |  | 10.39× (9.96 / 10.39) | WIN |

- vs `quimb`: **WIN** — pooled speedup 10.393 >= 1.25, session medians 9.962/10.393 >= 1.0, focus/peer peak RSS ratio 0.279 <= 2.0; block speedups S1 ['9.36', '10.56'] / S2 ['10.56', '10.22']; focus/peer peak RSS median = 0.28×

### `mps_bond_tvd_n16_chi2` — MPS brick4 n=16 dense TVD vs exact at chi=2

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_bond_tvd` · Lane: `native_bond_sweep` · Kind: `accuracy_sweep` · Engines: `sf_core`, `sf_additive`, `aer`, `quimb`, `tenpy`, `itensor`
- Timed scope / notes: Timed: fresh \|0> state + capped gate applications + extraction of all 2^16 amplitudes + TVD vs precomputed exact probabilities. chi=2 is an accuracy-characterization cap (physically lossy): frameworks differ in whether truncation is renormalized (SF/quimb keep norm_sq=0.992288, aer/tenpy ~1), TVD is computed on normalized probabilities; chi=4/8 are exact at brick depth 4 (max rank 4 per cut) and require norm_sq=1 within 1e-5.
- Accuracy target: `sf_core`: tvd=0.0407689 (FAIL vs le 0.001); `sf_additive`: tvd=0.0407689 (FAIL vs le 0.001); `aer`: tvd=0.0407567 (FAIL vs le 0.001); `quimb`: tvd=0.0407689 (FAIL vs le 0.001); `tenpy`: tvd=0.0407663 (FAIL vs le 0.001); `itensor`: tvd=0.0407689 (FAIL vs le 0.001)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 4.851 | 4.816 | 4.816 | 46.3 | PASS | FAIL | — (focus) | WIN |
| `sf_additive` | no | ok | ok | 8.443 | 8.414 | 8.414 | 46.7 | PASS | FAIL | 1.75× (1.78 / 1.75) | WIN |
| `aer` | no | ok | ok | 55.126 | 54.100 | 54.626 | 86.7 | PASS | FAIL | 11.25× (11.53 / 11.25) | WIN |
| `quimb` | no | ok | ok | 30.262 | 29.585 | 29.585 | 159.2 | PASS | FAIL | 6.14× (6.38 / 6.14) | WIN |
| `tenpy` | no | ok | ok | 180.837 | 177.351 | 177.576 | 115.8 | PASS | FAIL | 36.83× (37.97 / 36.83) | WIN |
| `itensor` | no | ok | ok | 28.282 | 29.595 | 28.282 | 1138.0 | PASS | FAIL | 6.17× (6.05 / 6.21) | WIN |

- vs `sf_additive`: **WIN** — pooled speedup 1.749 >= 1.25, session medians 1.778/1.749 >= 1.0, focus/peer peak RSS ratio 0.990 <= 2.0; block speedups S1 ['2.10', '1.45'] / S2 ['1.68', '1.81']; focus/peer peak RSS median = 0.99×
- vs `aer`: **WIN** — pooled speedup 11.248 >= 1.25, session medians 11.527/11.248 >= 1.0, focus/peer peak RSS ratio 0.534 <= 2.0; block speedups S1 ['12.93', '10.13'] / S2 ['10.81', '11.69']; focus/peer peak RSS median = 0.53×
- vs `quimb`: **WIN** — pooled speedup 6.144 >= 1.25, session medians 6.378/6.144 >= 1.0, focus/peer peak RSS ratio 0.291 <= 2.0; block speedups S1 ['7.58', '5.18'] / S2 ['6.11', '6.18']; focus/peer peak RSS median = 0.29×
- vs `tenpy`: **WIN** — pooled speedup 36.834 >= 1.25, session medians 37.969/36.834 >= 1.0, focus/peer peak RSS ratio 0.400 <= 2.0; block speedups S1 ['43.91', '32.02'] / S2 ['36.57', '37.10']; focus/peer peak RSS median = 0.40×
- vs `itensor`: **WIN** — pooled speedup 6.175 >= 1.25, session medians 6.054/6.205 >= 1.0, focus/peer peak RSS ratio 0.041 <= 2.0; block speedups S1 ['7.99', '4.12'] / S2 ['4.36', '8.05']; focus/peer peak RSS median = 0.04×

### `mps_bond_tvd_n16_chi4` — MPS brick4 n=16 dense TVD vs exact at chi=4

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_bond_tvd` · Lane: `native_bond_sweep` · Kind: `performance` · Engines: `sf_core`, `sf_additive`, `aer`, `quimb`, `tenpy`, `itensor`
- Timed scope / notes: Timed: fresh \|0> state + capped gate applications + extraction of all 2^16 amplitudes + TVD vs precomputed exact probabilities. chi=2 is an accuracy-characterization cap (physically lossy): frameworks differ in whether truncation is renormalized (SF/quimb keep norm_sq=0.992288, aer/tenpy ~1), TVD is computed on normalized probabilities; chi=4/8 are exact at brick depth 4 (max rank 4 per cut) and require norm_sq=1 within 1e-5.
- Accuracy target: `sf_core`: tvd=1.08897e-15 (PASS vs le 0.001); `sf_additive`: tvd=1.13653e-15 (PASS vs le 0.001); `aer`: tvd=4.86382e-11 (PASS vs le 0.001); `quimb`: tvd=1.09396e-15 (PASS vs le 0.001); `tenpy`: tvd=1.04986e-15 (PASS vs le 0.001); `itensor`: tvd=1.08408e-15 (PASS vs le 0.001)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 5.214 | 6.026 | 5.682 | 46.4 | PASS | PASS | — (focus) | WIN |
| `sf_additive` | no | ok | ok | 7.938 | 8.095 | 8.017 | 46.5 | PASS | PASS | 1.46× (1.44 / 1.49) | WIN |
| `aer` | no | ok | ok | 53.843 | 54.630 | 54.130 | 86.1 | PASS | PASS | 9.70× (10.33 / 9.07) | WIN |
| `quimb` | no | ok | ok | 30.898 | 31.275 | 31.086 | 159.4 | PASS | PASS | 5.44× (6.11 / 4.96) | WIN |
| `tenpy` | no | ok | ok | 176.677 | 180.182 | 177.451 | 115.5 | PASS | PASS | 31.96× (34.18 / 29.22) | WIN |
| `itensor` | no | ok | ok | 27.817 | 28.322 | 28.070 | 1097.5 | PASS | PASS | 4.95× (4.70 / 5.20) | WIN |

- vs `sf_additive`: **WIN** — pooled speedup 1.462 >= 1.25, session medians 1.436/1.487 >= 1.0, focus/peer peak RSS ratio 0.997 <= 2.0; block speedups S1 ['1.64', '1.44', '1.34'] / S2 ['1.26', '1.49', '1.50']; focus/peer peak RSS median = 1.00×
- vs `aer`: **WIN** — pooled speedup 9.696 >= 1.25, session medians 10.327/9.065 >= 1.0, focus/peer peak RSS ratio 0.538 <= 2.0; block speedups S1 ['10.33', '10.76', '8.80'] / S2 ['8.44', '10.71', '9.07']; focus/peer peak RSS median = 0.54×
- vs `quimb`: **WIN** — pooled speedup 5.438 >= 1.25, session medians 6.109/4.964 >= 1.0, focus/peer peak RSS ratio 0.291 <= 2.0; block speedups S1 ['6.15', '6.11', '4.57'] / S2 ['4.96', '5.91', '4.95']; focus/peer peak RSS median = 0.29×
- vs `tenpy`: **WIN** — pooled speedup 31.959 >= 1.25, session medians 34.182/29.225 >= 1.0, focus/peer peak RSS ratio 0.401 <= 2.0; block speedups S1 ['34.18', '34.76', '29.84'] / S2 ['28.60', '34.08', '29.22']; focus/peer peak RSS median = 0.40×
- vs `itensor`: **WIN** — pooled speedup 4.950 >= 1.25, session medians 4.698/5.203 >= 1.0, focus/peer peak RSS ratio 0.042 <= 2.0; block speedups S1 ['4.42', '5.71', '4.70'] / S2 ['5.38', '5.20', '4.14']; focus/peer peak RSS median = 0.04×

### `mps_bond_tvd_n16_chi8` — MPS brick4 n=16 dense TVD vs exact at chi=8

- **Verdict: TIE** — within +/-25% of parity (or mixed session signs) vs sf_additive
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_bond_tvd` · Lane: `native_bond_sweep` · Kind: `performance` · Engines: `sf_core`, `sf_additive`, `aer`, `quimb`, `tenpy`, `itensor`
- Timed scope / notes: Timed: fresh \|0> state + capped gate applications + extraction of all 2^16 amplitudes + TVD vs precomputed exact probabilities. chi=2 is an accuracy-characterization cap (physically lossy): frameworks differ in whether truncation is renormalized (SF/quimb keep norm_sq=0.992288, aer/tenpy ~1), TVD is computed on normalized probabilities; chi=4/8 are exact at brick depth 4 (max rank 4 per cut) and require norm_sq=1 within 1e-5.
- Accuracy target: `sf_core`: tvd=1.08897e-15 (PASS vs le 0.001); `sf_additive`: tvd=9.54036e-16 (PASS vs le 0.001); `aer`: tvd=4.86382e-11 (PASS vs le 0.001); `quimb`: tvd=9.4168e-16 (PASS vs le 0.001); `tenpy`: tvd=1.04986e-15 (PASS vs le 0.001); `itensor`: tvd=1.08408e-15 (PASS vs le 0.001)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 5.666 | 5.988 | 5.827 | 46.3 | PASS | PASS | — (focus) | TIE |
| `sf_additive` | no | ok | ok | 7.034 | 6.772 | 6.903 | 46.6 | PASS | PASS | 1.18× (1.28 / 1.16) | TIE |
| `aer` | no | ok | ok | 58.298 | 55.476 | 56.468 | 86.2 | PASS | PASS | 9.97× (10.28 / 9.60) | WIN |
| `quimb` | no | ok | ok | 31.383 | 30.222 | 30.945 | 159.6 | PASS | PASS | 5.60× (5.56 / 5.64) | WIN |
| `tenpy` | no | ok | ok | 175.630 | 173.314 | 174.101 | 116.0 | PASS | PASS | 30.25× (31.40 / 28.94) | WIN |
| `itensor` | no | ok | ok | 26.832 | 28.329 | 27.580 | 1135.2 | PASS | PASS | 5.44× (5.25 / 5.62) | WIN |

- vs `sf_additive`: **TIE** — pooled paired-block median speedup 1.178 within +/-25% of parity (0.8..1.25); block speedups S1 ['1.33', '1.17', '1.28'] / S2 ['1.19', '1.08', '1.16']; focus/peer peak RSS median = 0.99×
- vs `aer`: **WIN** — pooled speedup 9.970 >= 1.25, session medians 10.280/9.596 >= 1.0, focus/peer peak RSS ratio 0.537 <= 2.0; block speedups S1 ['10.30', '9.66', '10.28'] / S2 ['9.60', '8.84', '10.90']; focus/peer peak RSS median = 0.54×
- vs `quimb`: **WIN** — pooled speedup 5.599 >= 1.25, session medians 5.561/5.636 >= 1.0, focus/peer peak RSS ratio 0.290 <= 2.0; block speedups S1 ['5.56', '5.06', '6.15'] / S2 ['5.64', '4.82', '6.08']; focus/peer peak RSS median = 0.29×
- vs `tenpy`: **WIN** — pooled speedup 30.253 >= 1.25, session medians 31.399/28.944 >= 1.0, focus/peer peak RSS ratio 0.399 <= 2.0; block speedups S1 ['31.40', '29.11', '33.01'] / S2 ['28.94', '27.88', '34.84']; focus/peer peak RSS median = 0.40×
- vs `itensor`: **WIN** — pooled speedup 5.440 >= 1.25, session medians 5.255/5.624 >= 1.0, focus/peer peak RSS ratio 0.041 <= 2.0; block speedups S1 ['4.06', '5.65', '5.25'] / S2 ['3.80', '5.62', '5.87']; focus/peer peak RSS median = 0.04×

### `mps_bond_exp_n200_chi8` — MPS brick12 n=200 <Z0 Zlast> bond sweep chi=8

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_bond_expectation` · Lane: `native_bond_sweep` · Kind: `accuracy_sweep` · Engines: `sf_core`, `aer`, `itensor`
- Timed scope / notes: Accuracy-vs-cap sweep on a bond-64-converged reference; check is a finiteness/bound sanity gate, accuracy_target drives time-to-target table.
- Accuracy target: `sf_core`: zz=0.132839 (FAIL vs abs_diff_le 1e-06); `aer`: zz=0.133375 (FAIL vs abs_diff_le 1e-06); `itensor`: zz=0.133374 (FAIL vs abs_diff_le 1e-06)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 83.177 | 78.402 | 81.513 | 47.3 | PASS | FAIL | — (focus) | WIN |
| `aer` | no | ok | ok | 128.605 | 125.373 | 126.983 | 81.2 | PASS | FAIL | 1.55× (1.55 / 1.60) | WIN |
| `itensor` | no | ok | ok | 1540.936 | 1537.501 | 1539.159 | 1100.3 | PASS | FAIL | 18.88× (18.53 / 19.62) | WIN |

- vs `aer`: **WIN** — pooled speedup 1.549 >= 1.25, session medians 1.546/1.601 >= 1.0, focus/peer peak RSS ratio 0.583 <= 2.0; block speedups S1 ['1.54', '1.56'] / S2 ['1.54', '1.66']; focus/peer peak RSS median = 0.58×
- vs `itensor`: **WIN** — pooled speedup 18.881 >= 1.25, session medians 18.527/19.623 >= 1.0, focus/peer peak RSS ratio 0.043 <= 2.0; block speedups S1 ['18.63', '18.42'] / S2 ['19.13', '20.11']; focus/peer peak RSS median = 0.04×

### `mps_bond_exp_n200_chi16` — MPS brick12 n=200 <Z0 Zlast> bond sweep chi=16

- **Verdict: TIE** — within +/-25% of parity (or mixed session signs) vs aer
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_bond_expectation` · Lane: `native_bond_sweep` · Kind: `accuracy_sweep` · Engines: `sf_core`, `aer`, `itensor`
- Timed scope / notes: Accuracy-vs-cap sweep on a bond-64-converged reference; check is a finiteness/bound sanity gate, accuracy_target drives time-to-target table.
- Accuracy target: `sf_core`: zz=0.133362 (PASS vs abs_diff_le 1e-06); `aer`: zz=0.133363 (PASS vs abs_diff_le 1e-06); `itensor`: zz=0.133363 (PASS vs abs_diff_le 1e-06)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 255.182 | 243.134 | 246.703 | 49.7 | PASS | PASS | — (focus) | TIE |
| `aer` | no | ok | ok | 256.624 | 249.329 | 254.153 | 83.9 | PASS | PASS | 1.02× (1.01 / 1.03) | TIE |
| `itensor` | no | ok | ok | 1816.683 | 1797.555 | 1813.157 | 1206.8 | PASS | PASS | 7.30× (7.13 / 7.39) | WIN |

- vs `aer`: **TIE** — pooled paired-block median speedup 1.021 within +/-25% of parity (0.8..1.25); block speedups S1 ['0.99', '1.03'] / S2 ['1.02', '1.03']; focus/peer peak RSS median = 0.59×
- vs `itensor`: **WIN** — pooled speedup 7.300 >= 1.25, session medians 7.126/7.394 >= 1.0, focus/peer peak RSS ratio 0.041 <= 2.0; block speedups S1 ['6.85', '7.40'] / S2 ['7.59', '7.20']; focus/peer peak RSS median = 0.04×

### `mps_bond_exp_n200_chi32` — MPS brick12 n=200 <Z0 Zlast> bond sweep chi=32

- **Verdict: LOSS** — loses to aer by the pooled speedup rule
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_bond_expectation` · Lane: `native_bond_sweep` · Kind: `accuracy_sweep` · Engines: `sf_core`, `aer`, `itensor`
- Timed scope / notes: Accuracy-vs-cap sweep on a bond-64-converged reference; check is a finiteness/bound sanity gate, accuracy_target drives time-to-target table.
- Accuracy target: `sf_core`: zz=0.133363 (PASS vs abs_diff_le 1e-06); `aer`: zz=0.133363 (PASS vs abs_diff_le 1e-06); `itensor`: zz=0.133363 (PASS vs abs_diff_le 1e-06)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 629.581 | 582.827 | 592.290 | 55.7 | PASS | PASS | — (focus) | LOSS |
| `aer` | no | ok | ok | 442.802 | 441.593 | 441.593 | 89.6 | PASS | PASS | 0.75× (0.71 / 0.76) | LOSS |
| `itensor` | no | ok | ok | 2047.101 | 2152.260 | 2079.710 | 1286.1 | PASS | PASS | 3.55× (3.27 / 3.69) | WIN |

- vs `aer`: **LOSS** — pooled paired-block median speedup 0.752 <= 0.8 (focus >=25% slower); block speedups S1 ['0.75', '0.66'] / S2 ['0.75', '0.76']; focus/peer peak RSS median = 0.62×
- vs `itensor`: **WIN** — pooled speedup 3.545 >= 1.25, session medians 3.265/3.692 >= 1.0, focus/peer peak RSS ratio 0.043 <= 2.0; block speedups S1 ['3.52', '3.01'] / S2 ['3.82', '3.57']; focus/peer peak RSS median = 0.04×

### `mps_bond_exp_n200_chi64` — MPS brick12 n=200 <Z0 Zlast> bond sweep chi=64

- **Verdict: LOSS** — loses to aer by the pooled speedup rule
- Focus engine: `sf_core` · Family: `mps` · Op: `mps_bond_expectation` · Lane: `native_bond_sweep` · Kind: `accuracy_sweep` · Engines: `sf_core`, `aer`, `itensor`
- Timed scope / notes: Accuracy-vs-cap sweep on a bond-64-converged reference; check is a finiteness/bound sanity gate, accuracy_target drives time-to-target table.
- Accuracy target: `sf_core`: zz=0.133363 (PASS vs abs_diff_le 1e-06); `aer`: zz=0.133363 (PASS vs abs_diff_le 1e-06); `itensor`: zz=0.133363 (PASS vs abs_diff_le 1e-06)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 560.583 | 553.824 | 560.349 | 73.2 | PASS | PASS | — (focus) | LOSS |
| `aer` | no | ok | ok | 446.371 | 441.447 | 446.371 | 88.4 | PASS | PASS | 0.80× (0.80 / 0.80) | LOSS |
| `itensor` | no | ok | ok | 2161.788 | 2159.778 | 2161.788 | 1252.5 | PASS | PASS | 3.88× (3.86 / 3.90) | WIN |

- vs `aer`: **LOSS** — pooled paired-block median speedup 0.796 <= 0.8 (focus >=25% slower); block speedups S1 ['0.79', '0.81'] / S2 ['0.76', '0.84']; focus/peer peak RSS median = 0.83×
- vs `itensor`: **WIN** — pooled speedup 3.877 >= 1.25, session medians 3.856/3.898 >= 1.0, focus/peer peak RSS ratio 0.058 <= 2.0; block speedups S1 ['3.95', '3.76'] / S2 ['3.99', '3.81']; focus/peer peak RSS median = 0.06×

## Family: MPO (specialized and generic builders)

### `mpo_heis_build_n64` — Specialized Heisenberg MPO build, n=64

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mpo` · Op: `mpo_build` · Lane: `specialized` · Kind: `performance` · Engines: `sf_additive`, `quimb`, `tenpy`
- Timed scope / notes: Timed: native specialized builder call only. Metric: <0...0\|H\|0...0> computed outside the timer.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 0.510 | 0.671 | 0.549 | 42.6 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 1.207 | 1.040 | 1.040 | 149.0 | PASS |  | 1.91× (2.36 / 1.58) | WIN |
| `tenpy` | no | ok | ok | 149.119 | 151.605 | 150.850 | 111.9 | PASS |  | 273.93× (292.47 / 230.08) | WIN |

- vs `quimb`: **WIN** — pooled speedup 1.907 >= 1.25, session medians 2.361/1.583 >= 1.0, focus/peer peak RSS ratio 0.286 <= 2.0; block speedups S1 ['2.74', '1.98'] / S2 ['1.83', '1.33']; focus/peer peak RSS median = 0.29×
- vs `tenpy`: **WIN** — pooled speedup 273.932 >= 1.25, session medians 292.472/230.084 >= 1.0, focus/peer peak RSS ratio 0.381 <= 2.0; block speedups S1 ['286.21', '298.73'] / S2 ['261.65', '198.52']; focus/peer peak RSS median = 0.38×

### `mpo_heis_expect_n64` — Specialized Heisenberg MPO expectation on \|0...0>, n=64

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mpo` · Op: `mpo_expect` · Lane: `specialized` · Kind: `performance` · Engines: `sf_additive`, `quimb`, `tenpy`
- Timed scope / notes: Prepared MPO and product state outside timer; timed expectation query only.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 1.365 | 1.379 | 1.379 | 42.4 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 13.158 | 13.636 | 13.463 | 148.9 | PASS |  | 9.89× (9.66 / 9.89) | WIN |
| `tenpy` | no | ok | ok | 52.615 | 53.729 | 53.465 | 111.0 | PASS |  | 38.96× (38.58 / 38.96) | WIN |

- vs `quimb`: **WIN** — pooled speedup 9.889 >= 1.25, session medians 9.665/9.889 >= 1.0, focus/peer peak RSS ratio 0.285 <= 2.0; block speedups S1 ['9.04', '10.29'] / S2 ['10.07', '9.71']; focus/peer peak RSS median = 0.28×
- vs `tenpy`: **WIN** — pooled speedup 38.965 >= 1.25, session medians 38.579/38.965 >= 1.0, focus/peer peak RSS ratio 0.382 <= 2.0; block speedups S1 ['37.68', '39.48'] / S2 ['39.45', '38.48']; focus/peer peak RSS median = 0.38×

### `mpo_heis_apply_n32` — Specialized Heisenberg MPO apply+compress cap 32, n=32

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mpo` · Op: `mpo_apply` · Lane: `specialized` · Kind: `performance` · Engines: `sf_additive`, `quimb`, `tenpy`
- Timed scope / notes: Timed: fresh \|0...0> MPS + apply MPO + truncate to bond<=32 cutoff<=1e-14. Metric: <0...0\|H\|0...0> overlap of result.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 4.055 | 3.956 | 4.028 | 43.0 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 11.037 | 11.697 | 11.400 | 153.6 | PASS |  | 2.83× (2.72 / 2.96) | WIN |
| `tenpy` | no | ok | ok | 99.607 | 100.305 | 100.305 | 111.1 | PASS |  | 24.98× (24.57 / 25.36) | WIN |

- vs `quimb`: **WIN** — pooled speedup 2.830 >= 1.25, session medians 2.722/2.959 >= 1.0, focus/peer peak RSS ratio 0.280 <= 2.0; block speedups S1 ['2.87', '2.58'] / S2 ['3.12', '2.79']; focus/peer peak RSS median = 0.28×
- vs `tenpy`: **WIN** — pooled speedup 24.977 >= 1.25, session medians 24.565/25.365 >= 1.0, focus/peer peak RSS ratio 0.387 <= 2.0; block speedups S1 ['25.21', '23.93'] / S2 ['25.98', '24.75']; focus/peer peak RSS median = 0.39×

### `mpo_generic_heis_build_n32` — Generic Pauli-sum Heisenberg MPO build, n=32

- **Verdict: TIE** — within +/-25% of parity (or mixed session signs) vs itensor
- Focus engine: `sf_additive` · Family: `mpo` · Op: `mpo_build` · Lane: `generic_builder` · Kind: `performance` · Engines: `sf_additive`, `quimb`, `itensor`
- Timed scope / notes: SF MPO.from_pauli_terms (TT-SVD) vs quimb direct-sum MPO_product_operator vs ITensor OpSum->MPO. Timed: construction only; metric computed outside timer.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 4.743 | 5.334 | 5.095 | 43.5 | PASS |  | — (focus) | TIE |
| `quimb` | no | ok | ok | 843.364 | 897.525 | 852.716 | 185.6 | PASS |  | 175.52× (177.97 / 168.07) | WIN |
| `itensor` | no | ok | ok | 5.750 | 6.001 | 5.972 | 1015.2 | PASS |  | 1.13× (1.22 / 1.13) | TIE |

- vs `quimb`: **WIN** — pooled speedup 175.518 >= 1.25, session medians 177.971/168.065 >= 1.0, focus/peer peak RSS ratio 0.234 <= 2.0; block speedups S1 ['174.96', '180.98'] / S2 ['176.08', '160.05']; focus/peer peak RSS median = 0.23×
- vs `itensor`: **TIE** — pooled paired-block median speedup 1.134 within +/-25% of parity (0.8..1.25); block speedups S1 ['1.11', '1.33'] / S2 ['1.09', '1.16']; focus/peer peak RSS median = 0.04×

### `mpo_generic_heis_expect_n32` — Generic Pauli-sum Heisenberg MPO expectation, n=32

- **Verdict: TIE** — within +/-25% of parity (or mixed session signs) vs itensor
- Focus engine: `sf_additive` · Family: `mpo` · Op: `mpo_expect` · Lane: `generic_builder` · Kind: `performance` · Engines: `sf_additive`, `quimb`, `itensor`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 0.707 | 1.159 | 0.735 | 43.4 | PASS |  | — (focus) | TIE |
| `quimb` | no | ok | ok | 11.054 | 10.646 | 10.701 | 181.9 | PASS |  | 14.30× (15.69 / 10.54) | WIN |
| `itensor` | no | ok | ok | 0.825 | 0.783 | 0.783 | 1018.0 | PASS |  | 1.09× (1.16 / 0.79) | TIE |

- vs `quimb`: **WIN** — pooled speedup 14.296 >= 1.25, session medians 15.690/10.537 >= 1.0, focus/peer peak RSS ratio 0.239 <= 2.0; block speedups S1 ['14.36', '17.02'] / S2 ['14.23', '6.84']; focus/peer peak RSS median = 0.24×
- vs `itensor`: **TIE** — pooled paired-block median speedup 1.087 within +/-25% of parity (0.8..1.25); block speedups S1 ['1.24', '1.08'] / S2 ['1.09', '0.48']; focus/peer peak RSS median = 0.04×

### `mpo_generic_heis_apply_n24` — Generic Pauli-sum Heisenberg MPO apply+compress cap 32, n=24

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mpo` · Op: `mpo_apply` · Lane: `generic_builder` · Kind: `performance` · Engines: `sf_additive`, `quimb`, `itensor`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 2.721 | 2.700 | 2.700 | 43.5 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 12.702 | 12.663 | 12.702 | 164.0 | PASS |  | 4.69× (4.69 / 4.70) | WIN |
| `itensor` | no | ok | ok | 3.722 | 3.956 | 3.956 | 1029.1 | PASS |  | 1.47× (1.38 / 1.47) | WIN |

- vs `quimb`: **WIN** — pooled speedup 4.687 >= 1.25, session medians 4.686/4.702 >= 1.0, focus/peer peak RSS ratio 0.265 <= 2.0; block speedups S1 ['4.40', '4.97'] / S2 ['4.40', '5.00']; focus/peer peak RSS median = 0.27×
- vs `itensor`: **WIN** — pooled speedup 1.469 >= 1.25, session medians 1.383/1.469 >= 1.0, focus/peer peak RSS ratio 0.042 <= 2.0; block speedups S1 ['1.15', '1.62'] / S2 ['1.38', '1.56']; focus/peer peak RSS median = 0.04×

### `mpo_generic_tfim_build_n32` — Generic Pauli-sum TFIM MPO build, n=32

- **Verdict: TIE** — within +/-25% of parity (or mixed session signs) vs itensor
- Focus engine: `sf_additive` · Family: `mpo` · Op: `mpo_build` · Lane: `generic_builder` · Kind: `performance` · Engines: `sf_additive`, `quimb`, `itensor`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 4.685 | 4.020 | 4.377 | 43.3 | PASS |  | — (focus) | TIE |
| `quimb` | no | ok | ok | 587.971 | 464.788 | 524.590 | 164.6 | PASS |  | 126.11× (129.86 / 121.24) | WIN |
| `itensor` | no | ok | ok | 4.009 | 3.441 | 3.848 | 1010.8 | PASS |  | 0.88× (0.88 / 0.88) | TIE |

- vs `quimb`: **WIN** — pooled speedup 126.107 >= 1.25, session medians 129.858/121.238 >= 1.0, focus/peer peak RSS ratio 0.263 <= 2.0; block speedups S1 ['154.39', '105.33'] / S2 ['95.59', '146.89']; focus/peer peak RSS median = 0.26×
- vs `itensor`: **TIE** — pooled paired-block median speedup 0.883 within +/-25% of parity (0.8..1.25); block speedups S1 ['1.05', '0.72'] / S2 ['0.76', '1.01']; focus/peer peak RSS median = 0.04×

## Family: TTN (native and generic contraction)

### `ttn_gate_brick4_n16` — Native TTN brick4 gate circuit, n=16, bond<=16

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `ttn` · Op: `ttn_gate` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `itensor_ttn`
- Timed scope / notes: Timed: fresh product TTN + apply all gates with bond cap 16. Metric: <Z0> query outside timer.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 10.341 | 9.964 | 9.965 | 43.6 | PASS |  | — (focus) | WIN |
| `itensor_ttn` | no | ok | ok | 32.903 | 31.807 | 32.226 | 1084.8 | PASS |  | 3.14× (3.14 / 3.16) | WIN |

- vs `itensor_ttn`: **WIN** — pooled speedup 3.136 >= 1.25, session medians 3.136/3.157 >= 1.0, focus/peer peak RSS ratio 0.040 <= 2.0; block speedups S1 ['3.63', '2.64'] / S2 ['3.76', '2.55']; focus/peer peak RSS median = 0.04×

### `ttn_from_dense_brick4_n16` — Native TTN from dense exact n=16 state, bond<=16

- **Verdict: UNKNOWN** — peer comparison(s) unknown/unmeasured: itensor_ttn
- Focus engine: `sf_additive` · Family: `ttn` · Op: `ttn_from_dense` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `itensor_ttn`
- Timed scope / notes: ITensorNetworks 0.22.0 dense TTN constructor is known broken and is reported as not_offered.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 26.150 | 25.610 | 25.755 | 52.5 | PASS |  | — (focus) | UNKNOWN |
| `itensor_ttn` | no | not_offered | not_offered | — | — | — | 1049.9 | FAIL |  | — | UNKNOWN |

- vs `itensor_ttn`: **UNKNOWN** — peer itensor_ttn not ok in both sessions (statuses {'session1': 'not_offered', 'session2': 'not_offered'}); block speedups S1 ['—', '—'] / S2 ['—', '—']; focus/peer peak RSS median = 0.05×
- Non-ok `itensor_ttn` session1: `not_offered` — validate: NotOffered: NotOffered("ITensorNetworks 0.22.0 dense TTN constructor is broken upstream; not offered")
- Non-ok `itensor_ttn` session2: `not_offered` — validate: NotOffered: NotOffered("ITensorNetworks 0.22.0 dense TTN constructor is broken upstream; not offered")

### `ttn_contract_n16` — Native TTN contract to dense statevector, n=16, bond<=16

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `ttn` · Op: `ttn_contract` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `itensor_ttn`
- Timed scope / notes: Prepared TTN outside timer; timed full contraction to little-endian statevector.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 1.753 | 1.276 | 1.441 | 53.0 | PASS |  | — (focus) | WIN |
| `itensor_ttn` | no | ok | ok | 3.793 | 2.881 | 3.416 | 1140.0 | PASS |  | 2.17× (2.17 / 2.27) | WIN |

- vs `itensor_ttn`: **WIN** — pooled speedup 2.173 >= 1.25, session medians 2.173/2.267 >= 1.0, focus/peer peak RSS ratio 0.047 <= 2.0; block speedups S1 ['2.26', '2.08'] / S2 ['2.63', '1.91']; focus/peer peak RSS median = 0.05×

### `ttn_expect_z0_n16` — Native TTN <Z0> query, n=16, bond<=16

- **Verdict: TIE** — within +/-25% of parity (or mixed session signs) vs itensor_ttn
- Focus engine: `sf_additive` · Family: `ttn` · Op: `ttn_expect` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `itensor_ttn`
- Timed scope / notes: Prepared TTN outside timer; timed Z0 expectation query (ITensor copy outside timer because expect mutates).

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 4.840 | 5.185 | 4.876 | 52.0 | PASS |  | — (focus) | TIE |
| `itensor_ttn` | no | ok | ok | 4.585 | 4.420 | 4.553 | 1069.4 | PASS |  | 0.93× (0.95 / 0.86) | TIE |

- vs `itensor_ttn`: **TIE** — pooled paired-block median speedup 0.934 within +/-25% of parity (0.8..1.25); block speedups S1 ['1.03', '0.86'] / S2 ['0.72', '1.01']; focus/peer peak RSS median = 0.05×

### `generic_ttn_contract_n12` — Generic labeled tensor-network contraction: TTN n=12

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_generic` · Family: `ttn` · Op: `generic_contract` · Lane: `generic_contraction` · Kind: `performance` · Engines: `sf_generic`, `quimb_generic`, `tensornetwork`
- Timed scope / notes: Timed: construct framework tensors/edges from prepared labeled arrays + contract to full output statevector.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_generic` | yes | ok | ok | 0.514 | 0.501 | 0.507 | 43.0 | PASS |  | — (focus) | WIN |
| `quimb_generic` | no | ok | ok | 1.226 | 0.905 | 0.944 | 147.9 | PASS |  | 1.86× (2.38 / 1.81) | WIN |
| `tensornetwork` | no | ok | ok | 1.946 | 2.382 | 2.173 | 65.4 | PASS |  | 4.27× (3.79 / 4.76) | WIN |

- vs `quimb_generic`: **WIN** — pooled speedup 1.862 >= 1.25, session medians 2.384/1.808 >= 1.0, focus/peer peak RSS ratio 0.291 <= 2.0; block speedups S1 ['2.87', '1.90'] / S2 ['1.83', '1.79']; focus/peer peak RSS median = 0.29×
- vs `tensornetwork`: **WIN** — pooled speedup 4.267 >= 1.25, session medians 3.789/4.760 >= 1.0, focus/peer peak RSS ratio 0.657 <= 2.0; block speedups S1 ['3.83', '3.75'] / S2 ['4.70', '4.82']; focus/peer peak RSS median = 0.66×

## Family: PEPS 2D (native grids, circuits, generic contraction)

### `peps2d_grid_norm_3x3` — Identical random PEPS grid 3x3 d=2: norm

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `peps2d` · Op: `peps_grid_norm` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: Same grid arrays loaded by both engines; timed norm query on a fresh wrapper object prepared outside timer. quimb contraction max_bond=16.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 0.500 | 0.663 | 0.505 | 42.6 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 1.089 | 1.306 | 1.089 | 147.3 | PASS |  | 2.03× (2.19 / 1.96) | WIN |

- vs `quimb`: **WIN** — pooled speedup 2.030 >= 1.25, session medians 2.187/1.961 >= 1.0, focus/peer peak RSS ratio 0.289 <= 2.0; block speedups S1 ['2.31', '2.07'] / S2 ['1.93', '1.99']; focus/peer peak RSS median = 0.29×

### `peps2d_grid_expect_z_3x3` — Identical random PEPS grid 3x3 d=2: normalized <Z_center>

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `peps2d` · Op: `peps_grid_expect` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: quimb local_expectation max_bond=16, optimize=auto (validated exact at d=2 in preliminary probes).

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 0.997 | 0.952 | 0.952 | 42.7 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 18.530 | 20.363 | 19.478 | 148.8 | PASS |  | 21.39× (19.49 / 21.39) | WIN |

- vs `quimb`: **WIN** — pooled speedup 21.392 >= 1.25, session medians 19.488/21.392 >= 1.0, focus/peer peak RSS ratio 0.287 <= 2.0; block speedups S1 ['24.06', '14.92'] / S2 ['21.46', '21.32']; focus/peer peak RSS median = 0.29×

### `peps2d_grid_norm_4x4` — Identical random PEPS grid 4x4 d=2: norm

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `peps2d` · Op: `peps_grid_norm` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 1.420 | 1.149 | 1.291 | 42.7 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 4.333 | 2.746 | 3.526 | 150.0 | PASS |  | 2.85× (3.14 / 2.51) | WIN |

- vs `quimb`: **WIN** — pooled speedup 2.852 >= 1.25, session medians 3.135/2.512 >= 1.0, focus/peer peak RSS ratio 0.285 <= 2.0; block speedups S1 ['2.63', '3.64'] / S2 ['1.95', '3.07']; focus/peer peak RSS median = 0.28×

### `peps2d_grid_expect_z_4x4` — Identical random PEPS grid 4x4 d=2: normalized <Z_center>

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `peps2d` · Op: `peps_grid_expect` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 1.680 | 2.265 | 1.826 | 42.8 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 7.594 | 7.543 | 7.594 | 149.1 | PASS |  | 4.08× (4.53 / 3.39) | WIN |

- vs `quimb`: **WIN** — pooled speedup 4.079 >= 1.25, session medians 4.527/3.391 >= 1.0, focus/peer peak RSS ratio 0.287 <= 2.0; block speedups S1 ['4.39', '4.66'] / S2 ['3.77', '3.01']; focus/peer peak RSS median = 0.29×

### `peps2d_circuit_2x2_l4` — PEPS 2x2 grid circuit (4 layers) statevector, cap 16

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `peps2d` · Op: `peps_circuit` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: Timed: fresh product PEPS + apply prepared grid gates with bond cap + to_statevector extraction; TVD/fidelity computed outside timer.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 2.145 | 2.770 | 2.455 | 43.1 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 4.967 | 5.315 | 5.229 | 150.4 | PASS |  | 2.10× (2.31 / 1.92) | WIN |

- vs `quimb`: **WIN** — pooled speedup 2.096 >= 1.25, session medians 2.314/1.919 >= 1.0, focus/peer peak RSS ratio 0.287 <= 2.0; block speedups S1 ['2.39', '2.24'] / S2 ['1.88', '1.95']; focus/peer peak RSS median = 0.29×

### `peps2d_circuit_3x3_l4_chi2` — PEPS 3x3 grid circuit (4 layers) statevector, cap 2

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `peps2d` · Op: `peps_circuit` · Lane: `native_bond_sweep` · Kind: `accuracy_sweep` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: chi=2 cap is physically lossy (norm and TVD differ between engines); chi=4/8 are exact on this 3x3 depth-4 circuit.
- Accuracy target: `sf_additive`: tvd=0.166773 (FAIL vs le 0.001); `quimb`: tvd=0.0778754 (FAIL vs le 0.001)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 5.292 | 6.103 | 5.538 | 43.3 | PASS | FAIL | — (focus) | WIN |
| `quimb` | no | ok | ok | 19.366 | 20.753 | 20.116 | 155.5 | PASS | FAIL | 3.61× (3.67 / 3.43) | WIN |

- vs `quimb`: **WIN** — pooled speedup 3.611 >= 1.25, session medians 3.667/3.427 >= 1.0, focus/peer peak RSS ratio 0.279 <= 2.0; block speedups S1 ['3.48', '3.85'] / S2 ['3.11', '3.74']; focus/peer peak RSS median = 0.28×

### `peps2d_circuit_3x3_l4_chi4` — PEPS 3x3 grid circuit (4 layers) statevector, cap 4

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `peps2d` · Op: `peps_circuit` · Lane: `native_bond_sweep` · Kind: `accuracy_sweep` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: chi=2 cap is physically lossy (norm and TVD differ between engines); chi=4/8 are exact on this 3x3 depth-4 circuit.
- Accuracy target: `sf_additive`: tvd=3.02772e-15 (PASS vs le 0.001); `quimb`: tvd=4.66892e-15 (PASS vs le 0.001)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 6.729 | 6.620 | 6.729 | 43.8 | PASS | PASS | — (focus) | WIN |
| `quimb` | no | ok | ok | 19.756 | 20.822 | 20.164 | 155.5 | PASS | PASS | 3.02× (2.94 / 3.15) | WIN |

- vs `quimb`: **WIN** — pooled speedup 3.017 >= 1.25, session medians 2.937/3.151 >= 1.0, focus/peer peak RSS ratio 0.282 <= 2.0; block speedups S1 ['2.99', '2.88'] / S2 ['3.04', '3.26']; focus/peer peak RSS median = 0.28×

### `peps2d_circuit_3x3_l4_chi8` — PEPS 3x3 grid circuit (4 layers) statevector, cap 8

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `peps2d` · Op: `peps_circuit` · Lane: `native_bond_sweep` · Kind: `performance` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: Timed: fresh product PEPS + prepared grid gates with bond cap + statevector extraction.
- Accuracy target: `sf_additive`: tvd=3.02772e-15 (PASS vs le 0.001); `quimb`: tvd=4.66892e-15 (PASS vs le 0.001)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 6.745 | 6.837 | 6.837 | 43.8 | PASS | PASS | — (focus) | WIN |
| `quimb` | no | ok | ok | 20.384 | 20.901 | 20.668 | 155.7 | PASS | PASS | 3.06× (3.03 / 3.06) | WIN |

- vs `quimb`: **WIN** — pooled speedup 3.058 >= 1.25, session medians 3.026/3.058 >= 1.0, focus/peer peak RSS ratio 0.281 <= 2.0; block speedups S1 ['2.92', '3.13'] / S2 ['3.02', '3.10']; focus/peer peak RSS median = 0.28×

### `peps2d_circuit_4x4_l3_chi8` — PEPS 4x4 grid circuit (3 layers) statevector, cap 8

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `peps2d` · Op: `peps_circuit` · Lane: `native_bond_sweep` · Kind: `accuracy_sweep` · Engines: `sf_additive`, `quimb`
- Accuracy target: `sf_additive`: tvd=1.07381e-15 (PASS vs le 0.001); `quimb`: tvd=1.13677e-15 (PASS vs le 0.001)

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 12.313 | 12.058 | 12.297 | 47.8 | PASS | PASS | — (focus) | WIN |
| `quimb` | no | ok | ok | 36.740 | 36.815 | 36.815 | 162.4 | PASS | PASS | 2.99× (2.99 / 3.06) | WIN |

- vs `quimb`: **WIN** — pooled speedup 2.986 >= 1.25, session medians 2.986/3.063 >= 1.0, focus/peer peak RSS ratio 0.294 <= 2.0; block speedups S1 ['2.94', '3.03'] / S2 ['2.90', '3.23']; focus/peer peak RSS median = 0.29×

### `generic_peps_contract_3x3` — Generic labeled tensor-network contraction: PEPS 3x3 d=2

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_generic` · Family: `peps2d` · Op: `generic_contract` · Lane: `generic_contraction` · Kind: `performance` · Engines: `sf_generic`, `quimb_generic`, `tensornetwork`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_generic` | yes | ok | ok | 0.453 | 0.310 | 0.310 | 42.6 | PASS |  | — (focus) | WIN |
| `quimb_generic` | no | ok | ok | 0.618 | 0.814 | 0.618 | 147.2 | PASS |  | 2.19× (1.74 / 2.58) | WIN |
| `tensornetwork` | no | ok | ok | 1.216 | 1.309 | 1.252 | 64.7 | PASS |  | 4.26× (3.65 / 4.26) | WIN |

- vs `quimb_generic`: **WIN** — pooled speedup 2.194 >= 1.25, session medians 1.740/2.584 >= 1.0, focus/peer peak RSS ratio 0.290 <= 2.0; block speedups S1 ['2.55', '0.93'] / S2 ['1.84', '3.33']; focus/peer peak RSS median = 0.29×
- vs `tensornetwork`: **WIN** — pooled speedup 4.258 >= 1.25, session medians 3.651/4.258 >= 1.0, focus/peer peak RSS ratio 0.659 <= 2.0; block speedups S1 ['5.73', '1.57'] / S2 ['5.10', '3.41']; focus/peer peak RSS median = 0.66×

## Family: PEPS 3D (solo native + generic contraction)

### `peps3d_random_norm_2x2x2` — PEPS3D random 2x2x2 d=2: norm (solo)

- **Verdict: UNKNOWN** — solo measurement (no peer engine)
- Focus engine: `sf_additive` · Family: `peps3d` · Op: `peps3d_norm` · Lane: `solo` · Kind: `solo` · Engines: `sf_additive`
- Timed scope / notes: Only Superfermion offers a native PEPS3D class in this matrix; no peer engine to compare.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 0.415 | 0.433 | 0.421 | 44.8 | PASS |  | — (focus) | UNKNOWN |


### `peps3d_random_dense_2x2x2` — PEPS3D random 2x2x2 d=2: to_statevector (solo)

- **Verdict: UNKNOWN** — solo measurement (no peer engine)
- Focus engine: `sf_additive` · Family: `peps3d` · Op: `peps3d_dense` · Lane: `solo` · Kind: `solo` · Engines: `sf_additive`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 0.213 | 0.206 | 0.208 | 44.7 | PASS |  | — (focus) | UNKNOWN |


### `peps3d_random_expect_z0_2x2x2` — PEPS3D random 2x2x2 d=2: <Z0> (solo)

- **Verdict: UNKNOWN** — solo measurement (no peer engine)
- Focus engine: `sf_additive` · Family: `peps3d` · Op: `peps3d_expect` · Lane: `solo` · Kind: `solo` · Engines: `sf_additive`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 0.880 | 0.905 | 0.884 | 44.9 | PASS |  | — (focus) | UNKNOWN |


### `generic_peps3d_contract_2x2x2` — Generic labeled tensor-network contraction: PEPS3D 2x2x2 d=2

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_generic` · Family: `peps3d` · Op: `generic_contract` · Lane: `generic_contraction` · Kind: `performance` · Engines: `sf_generic`, `quimb_generic`, `tensornetwork`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_generic` | yes | ok | ok | 0.407 | 0.390 | 0.390 | 42.7 | PASS |  | — (focus) | WIN |
| `quimb_generic` | no | ok | ok | 0.491 | 0.901 | 0.596 | 147.5 | PASS |  | 1.89× (1.35 / 2.28) | WIN |
| `tensornetwork` | no | ok | ok | 3.294 | 3.781 | 3.424 | 65.0 | PASS |  | 9.69× (9.32 / 9.69) | WIN |

- vs `quimb_generic`: **WIN** — pooled speedup 1.890 >= 1.25, session medians 1.347/2.275 >= 1.0, focus/peer peak RSS ratio 0.290 <= 2.0; block speedups S1 ['0.93', '1.77'] / S2 ['2.54', '2.01']; focus/peer peak RSS median = 0.29×
- vs `tensornetwork`: **WIN** — pooled speedup 9.687 >= 1.25, session medians 9.323/9.687 >= 1.0, focus/peer peak RSS ratio 0.657 <= 2.0; block speedups S1 ['5.66', '12.98'] / S2 ['9.66', '9.72']; focus/peer peak RSS median = 0.66×

## Family: MERA (native, solo/dense, generic contraction)

### `mera_build_n8_d2` — MERA random constructor n=8 bond=2 (native RNG, not instance-matched)

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mera` · Op: `mera_build` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: Each engine builds its own normalized random MERA from seed 5 (different RNG streams); norm^2 sanity check only.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 0.936 | 1.221 | 0.936 | 45.8 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 3.494 | 2.855 | 3.072 | 148.0 | PASS |  | 3.28× (3.73 / 2.51) | WIN |

- vs `quimb`: **WIN** — pooled speedup 3.281 >= 1.25, session medians 3.734/2.508 >= 1.0, focus/peer peak RSS ratio 0.309 <= 2.0; block speedups S1 ['3.32', '4.14'] / S2 ['3.24', '1.78']; focus/peer peak RSS median = 0.31×

### `mera_norm_n8_d2` — MERA norm n=8 bond=2 (native RNG instances)

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mera` · Op: `mera_norm` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: Fresh native MERA constructed outside timer per sample; timed norm query.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 0.096 | 0.113 | 0.096 | 45.8 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 2.019 | 1.776 | 1.800 | 148.0 | PASS |  | 18.84× (21.12 / 16.14) | WIN |

- vs `quimb`: **WIN** — pooled speedup 18.844 >= 1.25, session medians 21.118/16.139 >= 1.0, focus/peer peak RSS ratio 0.310 <= 2.0; block speedups S1 ['18.61', '23.62'] / S2 ['19.07', '13.20']; focus/peer peak RSS median = 0.31×

### `mera_expect_z0_n8_d2` — MERA <Z0> n=8 bond=2 (native RNG instances)

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mera` · Op: `mera_expect` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: Different random instances across engines; correctness gate compares native expectation with that engine's own dense statevector expectation.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 0.130 | 0.136 | 0.133 | 45.9 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 2.630 | 2.881 | 2.672 | 149.1 | PASS |  | 20.30× (20.30 / 21.14) | WIN |

- vs `quimb`: **WIN** — pooled speedup 20.299 >= 1.25, session medians 20.299/21.144 >= 1.0, focus/peer peak RSS ratio 0.308 <= 2.0; block speedups S1 ['20.64', '19.96'] / S2 ['19.69', '22.60']; focus/peer peak RSS median = 0.31×

### `mera_dense_n16_d2` — MERA dense statevector n=16 bond=2 (native RNG instances)

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mera` · Op: `mera_dense` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: Timed dense contraction; quimb to_dense and SF to_statevector (normalized to 1).

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 0.788 | 1.095 | 0.918 | 46.9 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 1.519 | 1.380 | 1.396 | 151.7 | PASS |  | 1.62× (1.93 / 1.27) | WIN |

- vs `quimb`: **WIN** — pooled speedup 1.621 >= 1.25, session medians 1.926/1.268 >= 1.0, focus/peer peak RSS ratio 0.309 <= 2.0; block speedups S1 ['1.97', '1.88'] / S2 ['1.36', '1.17']; focus/peer peak RSS median = 0.31×

### `mera_expect_z0_n16_d2` — MERA <Z0> n=16 bond=2 (native RNG instances)

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_additive` · Family: `mera` · Op: `mera_expect` · Lane: `native` · Kind: `performance` · Engines: `sf_additive`, `quimb`
- Timed scope / notes: SF additive expectation/norm at n=16 contracts the 120-distinct-index double-layer network via the integer-labeled general contraction planner (62-index string-subscript limit lifted); correctness gate compares against dense statevector expectation.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_additive` | yes | ok | ok | 3.867 | 4.227 | 3.872 | 48.9 | PASS |  | — (focus) | WIN |
| `quimb` | no | ok | ok | 7.121 | 7.287 | 7.259 | 153.5 | PASS |  | 2.12× (2.13 / 2.07) | WIN |

- vs `quimb`: **WIN** — pooled speedup 2.118 >= 1.25, session medians 2.126/2.067 >= 1.0, focus/peer peak RSS ratio 0.319 <= 2.0; block speedups S1 ['2.92', '1.33'] / S2 ['2.91', '1.23']; focus/peer peak RSS median = 0.32×

### `generic_mera_contract_n8` — Generic labeled tensor-network contraction: MERA n=8 d=2

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_generic` · Family: `mera` · Op: `generic_contract` · Lane: `generic_contraction` · Kind: `performance` · Engines: `sf_generic`, `quimb_generic`, `tensornetwork`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_generic` | yes | ok | ok | 0.329 | 0.404 | 0.354 | 42.7 | PASS |  | — (focus) | WIN |
| `quimb_generic` | no | ok | ok | 0.679 | 0.701 | 0.701 | 147.7 | PASS |  | 1.87× (2.07 / 1.74) | WIN |
| `tensornetwork` | no | ok | ok | 1.625 | 1.814 | 1.652 | 64.9 | PASS |  | 4.75× (4.94 / 4.48) | WIN |

- vs `quimb_generic`: **WIN** — pooled speedup 1.866 >= 1.25, session medians 2.070/1.744 >= 1.0, focus/peer peak RSS ratio 0.289 <= 2.0; block speedups S1 ['2.27', '1.87'] / S2 ['1.86', '1.62']; focus/peer peak RSS median = 0.29×
- vs `tensornetwork`: **WIN** — pooled speedup 4.747 >= 1.25, session medians 4.939/4.481 >= 1.0, focus/peer peak RSS ratio 0.658 <= 2.0; block speedups S1 ['4.94', '4.94'] / S2 ['4.41', '4.56']; focus/peer peak RSS median = 0.66×

## Family: Mid-circuit measurement / feed-forward

### `mcm_teleport_m4` — MCM teleportation chain m=4 (n=12), 50 shots

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mcm` · Op: `mcm` · Lane: `native_mcm` · Kind: `performance` · Engines: `sf_core`, `aer`, `pennylane`, `cirq`
- Timed scope / notes: Timed includes fresh circuit/qnode construction + execution + sampling/counts retrieval per sample; bit check outside timer.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 1.434 | 2.197 | 1.797 | 41.7 | PASS |  | — (focus) | WIN |
| `aer` | no | ok | ok | 97.970 | 149.503 | 125.781 | 72.4 | PASS |  | 68.38× (68.38 / 68.27) | WIN |
| `pennylane` | no | ok | ok | 337.489 | 540.415 | 429.274 | 330.2 | PASS |  | 242.46× (235.60 / 245.88) | WIN |
| `cirq` | no | ok | ok | 168.860 | 271.964 | 217.040 | 198.2 | PASS |  | 122.88× (118.22 / 124.02) | WIN |

- vs `aer`: **WIN** — pooled speedup 68.381 >= 1.25, session medians 68.381/68.265 >= 1.0, focus/peer peak RSS ratio 0.576 <= 2.0; block speedups S1 ['69.54', '67.22'] / S2 ['72.07', '64.46']; focus/peer peak RSS median = 0.58×
- vs `pennylane`: **WIN** — pooled speedup 242.462 >= 1.25, session medians 235.597/245.885 >= 1.0, focus/peer peak RSS ratio 0.126 <= 2.0; block speedups S1 ['240.15', '231.04'] / S2 ['244.77', '247.00']; focus/peer peak RSS median = 0.13×
- vs `cirq`: **WIN** — pooled speedup 122.880 >= 1.25, session medians 118.222/124.020 >= 1.0, focus/peer peak RSS ratio 0.211 <= 2.0; block speedups S1 ['125.89', '110.55'] / S2 ['128.17', '119.87']; focus/peer peak RSS median = 0.21×

### `mcm_repcode_d3` — MCM repetition code d=3, 4 error patterns, 50 shots each

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mcm` · Op: `mcm` · Lane: `native_mcm` · Kind: `performance` · Engines: `sf_core`, `aer`, `pennylane`, `cirq`
- Timed scope / notes: Timed sum over 4 error patterns (none, X0, X1, X2): each build+run+counts retrieval included.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 5.042 | 4.981 | 5.042 | 41.7 | PASS |  | — (focus) | WIN |
| `aer` | no | ok | ok | 291.544 | 288.345 | 290.833 | 72.7 | PASS |  | 57.87× (57.87 / 58.00) | WIN |
| `pennylane` | no | ok | ok | 1001.390 | 1004.792 | 1002.848 | 330.4 | PASS |  | 198.81× (198.81 / 202.36) | WIN |
| `cirq` | no | ok | ok | 687.481 | 681.222 | 684.843 | 198.4 | PASS |  | 136.49× (136.49 / 137.20) | WIN |

- vs `aer`: **WIN** — pooled speedup 57.869 >= 1.25, session medians 57.869/57.997 >= 1.0, focus/peer peak RSS ratio 0.575 <= 2.0; block speedups S1 ['56.08', '59.65'] / S2 ['55.80', '60.19']; focus/peer peak RSS median = 0.57×
- vs `pennylane`: **WIN** — pooled speedup 198.812 >= 1.25, session medians 198.812/202.356 >= 1.0, focus/peer peak RSS ratio 0.126 <= 2.0; block speedups S1 ['190.99', '206.63'] / S2 ['189.51', '215.20']; focus/peer peak RSS median = 0.13×
- vs `cirq`: **WIN** — pooled speedup 136.489 >= 1.25, session medians 136.489/137.199 >= 1.0, focus/peer peak RSS ratio 0.210 <= 2.0; block speedups S1 ['131.13', '141.85'] / S2 ['128.35', '146.05']; focus/peer peak RSS median = 0.21×

### `mcm_mbqc_n17` — MCM one-way MBQC wire N=17, 50 shots

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mcm` · Op: `mcm` · Lane: `native_mcm` · Kind: `performance` · Engines: `sf_core`, `aer`, `pennylane`, `cirq`

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 88.418 | 79.305 | 81.066 | 46.0 | PASS |  | — (focus) | WIN |
| `aer` | no | ok | ok | 4669.278 | 4544.837 | 4592.475 | 74.7 | PASS |  | 56.15× (52.97 / 57.31) | WIN |
| `pennylane` | no | ok | ok | 9663.461 | 10035.831 | 10035.831 | 338.4 | PASS |  | 118.12× (109.26 / 126.55) | WIN |
| `cirq` | no | ok | ok | 489.007 | 483.188 | 483.188 | 203.9 | PASS |  | 5.93× (5.55 / 6.09) | WIN |

- vs `aer`: **WIN** — pooled speedup 56.145 >= 1.25, session medians 52.972/57.308 >= 1.0, focus/peer peak RSS ratio 0.617 <= 2.0; block speedups S1 ['55.51', '50.43'] / S2 ['57.84', '56.78']; focus/peer peak RSS median = 0.62×
- vs `pennylane`: **WIN** — pooled speedup 118.118 >= 1.25, session medians 109.255/126.547 >= 1.0, focus/peer peak RSS ratio 0.136 <= 2.0; block speedups S1 ['108.67', '109.84'] / S2 ['126.70', '126.40']; focus/peer peak RSS median = 0.14×
- vs `cirq`: **WIN** — pooled speedup 5.929 >= 1.25, session medians 5.546/6.093 >= 1.0, focus/peer peak RSS ratio 0.226 <= 2.0; block speedups S1 ['5.78', '5.31'] / S2 ['6.11', '6.08']; focus/peer peak RSS median = 0.23×

### `mcm_teleport_mps_n120_m40` — MCM teleportation chain m=40 (n=120), MPS bond 64, 64 shots

- **Verdict: WIN** — beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0
- Focus engine: `sf_core` · Family: `mcm` · Op: `mcm` · Lane: `native_mcm_mps` · Kind: `performance` · Engines: `sf_core`, `aer`
- Timed scope / notes: SF native MPS MCM vs Aer matrix_product_state max_bond_dimension=64; full construction+run+counts inside timer.

| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | Pooled speedup vs focus (S1 / S2) | Peer verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| `sf_core` | yes | ok | ok | 25.069 | 24.875 | 24.943 | 42.3 | PASS |  | — (focus) | WIN |
| `aer` | no | ok | ok | 117.172 | 113.367 | 114.830 | 77.1 | PASS |  | 4.63× (4.68 / 4.56) | WIN |

- vs `aer`: **WIN** — pooled speedup 4.632 >= 1.25, session medians 4.679/4.564 >= 1.0, focus/peer peak RSS ratio 0.548 <= 2.0; block speedups S1 ['4.55', '4.81'] / S2 ['4.41', '4.72']; focus/peer peak RSS median = 0.55×

## Accuracy targets and time-to-target

Bond-cap sweep rows (`kind=accuracy_sweep`) characterize accuracy at intermediate caps; where the cap is physically lossy the per-row notes document the relaxed state-retention check, while exact rows still require norm_sq=1 within 1e-5. Sweep rows remain in the headline verdict counts under the same pre-registered rule, and their timings are the same two-session ABBA paired-block medians as performance rows.

### Group `mps/mps_circuit_expectation` — target: `zz` abs_le 0.01

| Row | Engine | Metric value | Target | Both sessions ok | Pooled median (ms) |
|---|---|---:|---|---|---:|
| `mps_qft_n50` | `sf_core` | 0 | PASS | yes | 6.767 |
| `mps_qft_n50` | `aer` | -3.69779e-32 | PASS | yes | 93.522 |
| `mps_qft_n100` | `sf_core` | 0 | PASS | yes | 29.048 |
| `mps_qft_n100` | `aer` | -1.47911e-31 | PASS | yes | 373.090 |
| `mps_qft_n200` | `sf_core` | 0 | PASS | yes | 121.041 |
| `mps_qft_n200` | `aer` | -1.72563e-31 | PASS | yes | 1549.732 |

First passing row per engine (time-to-target):

| Engine | First passing row | Metric value | Pooled median (ms) |
|---|---|---:|---:|
| `sf_core` | `mps_qft_n50` | 0 | 6.767 |
| `aer` | `mps_qft_n50` | -3.69779e-32 | 93.522 |

### Group `mps/mps_bond_tvd` — target: `tvd` le 0.001

| Row | Engine | Metric value | Target | Both sessions ok | Pooled median (ms) |
|---|---|---:|---|---|---:|
| `mps_bond_tvd_n16_chi2` | `sf_core` | 0.0407689 | FAIL | yes | 4.816 |
| `mps_bond_tvd_n16_chi2` | `sf_additive` | 0.0407689 | FAIL | yes | 8.414 |
| `mps_bond_tvd_n16_chi2` | `aer` | 0.0407567 | FAIL | yes | 54.626 |
| `mps_bond_tvd_n16_chi2` | `quimb` | 0.0407689 | FAIL | yes | 29.585 |
| `mps_bond_tvd_n16_chi2` | `tenpy` | 0.0407663 | FAIL | yes | 177.576 |
| `mps_bond_tvd_n16_chi2` | `itensor` | 0.0407689 | FAIL | yes | 28.282 |
| `mps_bond_tvd_n16_chi4` | `sf_core` | 1.08897e-15 | PASS | yes | 5.682 |
| `mps_bond_tvd_n16_chi4` | `sf_additive` | 1.13653e-15 | PASS | yes | 8.017 |
| `mps_bond_tvd_n16_chi4` | `aer` | 4.86382e-11 | PASS | yes | 54.130 |
| `mps_bond_tvd_n16_chi4` | `quimb` | 1.09396e-15 | PASS | yes | 31.086 |
| `mps_bond_tvd_n16_chi4` | `tenpy` | 1.04986e-15 | PASS | yes | 177.451 |
| `mps_bond_tvd_n16_chi4` | `itensor` | 1.08408e-15 | PASS | yes | 28.070 |
| `mps_bond_tvd_n16_chi8` | `sf_core` | 1.08897e-15 | PASS | yes | 5.827 |
| `mps_bond_tvd_n16_chi8` | `sf_additive` | 9.54036e-16 | PASS | yes | 6.903 |
| `mps_bond_tvd_n16_chi8` | `aer` | 4.86382e-11 | PASS | yes | 56.468 |
| `mps_bond_tvd_n16_chi8` | `quimb` | 9.4168e-16 | PASS | yes | 30.945 |
| `mps_bond_tvd_n16_chi8` | `tenpy` | 1.04986e-15 | PASS | yes | 174.101 |
| `mps_bond_tvd_n16_chi8` | `itensor` | 1.08408e-15 | PASS | yes | 27.580 |

First passing row per engine (time-to-target):

| Engine | First passing row | Metric value | Pooled median (ms) |
|---|---|---:|---:|
| `sf_core` | `mps_bond_tvd_n16_chi4` | 1.08897e-15 | 5.682 |
| `sf_additive` | `mps_bond_tvd_n16_chi4` | 1.13653e-15 | 8.017 |
| `aer` | `mps_bond_tvd_n16_chi4` | 4.86382e-11 | 54.130 |
| `quimb` | `mps_bond_tvd_n16_chi4` | 1.09396e-15 | 31.086 |
| `tenpy` | `mps_bond_tvd_n16_chi4` | 1.04986e-15 | 177.451 |
| `itensor` | `mps_bond_tvd_n16_chi4` | 1.08408e-15 | 28.070 |

### Group `mps/mps_bond_expectation` — target: `zz` abs_diff_le 1e-06 (ref 0.1333625232309793)

| Row | Engine | Metric value | Target | Both sessions ok | Pooled median (ms) |
|---|---|---:|---|---|---:|
| `mps_bond_exp_n200_chi8` | `sf_core` | 0.132839 | FAIL | yes | 81.513 |
| `mps_bond_exp_n200_chi8` | `aer` | 0.133375 | FAIL | yes | 126.983 |
| `mps_bond_exp_n200_chi8` | `itensor` | 0.133374 | FAIL | yes | 1539.159 |
| `mps_bond_exp_n200_chi16` | `sf_core` | 0.133362 | PASS | yes | 246.703 |
| `mps_bond_exp_n200_chi16` | `aer` | 0.133363 | PASS | yes | 254.153 |
| `mps_bond_exp_n200_chi16` | `itensor` | 0.133363 | PASS | yes | 1813.157 |
| `mps_bond_exp_n200_chi32` | `sf_core` | 0.133363 | PASS | yes | 592.290 |
| `mps_bond_exp_n200_chi32` | `aer` | 0.133363 | PASS | yes | 441.593 |
| `mps_bond_exp_n200_chi32` | `itensor` | 0.133363 | PASS | yes | 2079.710 |
| `mps_bond_exp_n200_chi64` | `sf_core` | 0.133363 | PASS | yes | 560.349 |
| `mps_bond_exp_n200_chi64` | `aer` | 0.133363 | PASS | yes | 446.371 |
| `mps_bond_exp_n200_chi64` | `itensor` | 0.133363 | PASS | yes | 2161.788 |

First passing row per engine (time-to-target):

| Engine | First passing row | Metric value | Pooled median (ms) |
|---|---|---:|---:|
| `sf_core` | `mps_bond_exp_n200_chi16` | 0.133362 | 246.703 |
| `aer` | `mps_bond_exp_n200_chi16` | 0.133363 | 254.153 |
| `itensor` | `mps_bond_exp_n200_chi16` | 0.133363 | 1813.157 |

### Group `peps2d/peps_circuit` — target: `tvd` le 0.001

| Row | Engine | Metric value | Target | Both sessions ok | Pooled median (ms) |
|---|---|---:|---|---|---:|
| `peps2d_circuit_3x3_l4_chi2` | `sf_additive` | 0.166773 | FAIL | yes | 5.538 |
| `peps2d_circuit_3x3_l4_chi2` | `quimb` | 0.0778754 | FAIL | yes | 20.116 |
| `peps2d_circuit_3x3_l4_chi4` | `sf_additive` | 3.02772e-15 | PASS | yes | 6.729 |
| `peps2d_circuit_3x3_l4_chi4` | `quimb` | 4.66892e-15 | PASS | yes | 20.164 |
| `peps2d_circuit_3x3_l4_chi8` | `sf_additive` | 3.02772e-15 | PASS | yes | 6.837 |
| `peps2d_circuit_3x3_l4_chi8` | `quimb` | 4.66892e-15 | PASS | yes | 20.668 |
| `peps2d_circuit_4x4_l3_chi8` | `sf_additive` | 1.07381e-15 | PASS | yes | 12.297 |
| `peps2d_circuit_4x4_l3_chi8` | `quimb` | 1.13677e-15 | PASS | yes | 36.815 |

First passing row per engine (time-to-target):

| Engine | First passing row | Metric value | Pooled median (ms) |
|---|---|---:|---:|
| `sf_additive` | `peps2d_circuit_3x3_l4_chi4` | 3.02772e-15 | 6.729 |
| `quimb` | `peps2d_circuit_3x3_l4_chi4` | 4.66892e-15 | 20.164 |

## Generic labeled contraction lane

| Row | Network | Focus | Focus pooled median (ms) | Peer speedups | Verdict |
|---|---|---|---:|---|---|
| `generic_ttn_contract_n12` | ttn/generic_ttn12 | `sf_generic` | 0.507 | `quimb_generic` 1.86× (WIN); `tensornetwork` 4.27× (WIN) | **WIN** |
| `generic_peps_contract_3x3` | peps2d/generic_peps3x3 | `sf_generic` | 0.310 | `quimb_generic` 2.19× (WIN); `tensornetwork` 4.26× (WIN) | **WIN** |
| `generic_peps3d_contract_2x2x2` | peps3d/generic_peps3d | `sf_generic` | 0.390 | `quimb_generic` 1.89× (WIN); `tensornetwork` 9.69× (WIN) | **WIN** |
| `generic_mera_contract_n8` | mera/generic_mera8 | `sf_generic` | 0.354 | `quimb_generic` 1.87× (WIN); `tensornetwork` 4.75× (WIN) | **WIN** |

## Solo measurements (not wins)

| Row | Focus | Pooled median (ms) | Peak RSS median (MB) | Correctness | Note |
|---|---|---:|---:|---|---|
| `peps3d_random_norm_2x2x2` | `sf_additive` | 0.421 | 44.8 | PASS | Only Superfermion offers a native PEPS3D class in this matrix; no peer engine to compare. |
| `peps3d_random_dense_2x2x2` | `sf_additive` | 0.208 | 44.7 | PASS |  |
| `peps3d_random_expect_z0_2x2x2` | `sf_additive` | 0.884 | 44.9 | PASS |  |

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
cd <path-to-superfermion-repo>\benchmarks\tensor_networks_head_to_head
D:\sf_bench_venv\Scripts\python.exe prepare_inputs.py
D:\sf_bench_venv\Scripts\python.exe run_head_to_head.py --session all
D:\sf_bench_venv\Scripts\python.exe report.py
```

Raw records: `results/session1.jsonl`, `results/session2.jsonl`, metas `results/session{1,2}_meta.json`, validation `results/validation_report.json`, scorecard `results/scorecard.json`.

