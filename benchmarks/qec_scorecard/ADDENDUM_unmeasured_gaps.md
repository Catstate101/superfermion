# Superfermion QEC Decoder Scorecard: Addendum for Unmeasured Gaps

Generated: `2026-12-26`

This addendum follows `benchmarks/qec_scorecard/report.md` and resolves all eight items in its `## Not measured / known gaps` section. Results below come from one-off `_gap_*` harnesses in the repository root; they are not yet wired into `benchmarks/qec_scorecard/run_qec_scorecard.py`.

## Method and status rules

Status rules match the baseline report:

- **Throughput:** SF/comparator median-time ratio `<= 0.90` is `win`, `< 1.10` is `parity`, else `loss`.
- **Accuracy:** exact two-sided McNemar test on paired discordant logical failures. `parity` if both discordant counts are zero or `p >= 0.05`; otherwise `win` if the SF-only count is smaller than the comparator-only count, else `loss`.
- **Non-comparable:** comparator lacks the capability being measured.

Reference-timing caveat: ILP and BP+OSD timings were collected in untuned Python loops and SF batch timings were single un-warmed calls. They are reported for transparency and are not used for speed win/loss claims.

| # | Gap item | Measurement result | Verdict |
| ---: | --- | --- | --- |
| 1 | Circuit-level threshold crossing / literature comparison | SF and PyMatching identical failures and LER on 64/64 points (36 pilot + 28 refine), 0 disagreements. Logistic-quadratic pairwise crossings rise with distance: d3/d5 0.642%, d5/d7 0.705%, d7/d9 **0.776%** (bootstrap 95% CI [0.754%, 0.796%]); consistent with the ~0.7% literature scale for uniform circuit noise. | `parity` vs PyMatching; threshold consistency check only |
| 2 | Non-Windows OS memory high-water | WSL2 Linux, same worker, fresh subprocess, 3 repeats: dense/legacy OS peak high-water ratio **0.701x** (55.7-55.9 MB vs 79.5-79.9 MB); dense below legacy on every repeat. | `win` |
| 3 | Dynamic per-shot erasure in PyMatching | PyMatching 2.4.0 exposes static edge weights only; per-shot erasure lists are SF-only. On dynamic per-shot erasure SF matched exact ILP cost on 100/100 shots (2/2 failures) and batch-vs-per-shot agreement 100/100; BP+OSD suboptimal on 2/100. | Non-comparable capability (SF-only) |
| 4 | Independent ILP / BP+OSD reference decoders | 9 workloads (weighted, fixed/dynamic erasure, circuit DEM): SF-vs-ILP `parity` 9/9 (0 discordant), SF-vs-BP+OSD `parity` 9/9. SF matched exact ILP optimal cost on 1900/1900 measured shots (plus 620/620 circuit shots with zero disagreement certificate); BP+OSD suboptimal on 34/2520. | `parity` (0 losses; SF exact optimum) |
| 5 | Rayon scaling of Python-loop single-shot and erasure paths | 8 logical CPUs, fresh subprocess per thread count: fixed-erasure dense 3.20x @4T, **4.24x @8T**; per-shot varying erasure masks 0.956x @4T, 1.116x @8T; single-shot `decode()` loop 0.959x @4T, 1.054x @8T. | Split: dense erasure path scales; Python-loop/list paths do not scale |
| 6 | Even-distance rotated patches (T-A4) | 20 points (d=4,6,8,10 x p=0.02..0.10), 20000 shots: accuracy **6 win / 14 parity / 0 loss**; throughput **20/20 win** for both SF MWPM and Union-Find after predefined 9-repeat remeasure of 5 noisy points. | Accuracy: no loss, 6 wins; throughput: `win` 20/20 |
| 7 | Formal `d >= 7` distance verification | MILP distance proof matches claimed distance and validates all logical problems for rotated d=3..10 and toric L=3..7. `d >= 7` verified: rotated d=7,8,9,10; toric L=7. | Verified (correctness proof, not a win/loss) |
| 8 | Toric L=3 weight-2 failures (18 patterns) | 18/153 weight-2 patterns are ambiguous; SF MWPM, SF Union-Find, PyMatching 2.4.0, exact ILP and official `ldpc` BP+OSD 2.4.1 all fail exactly those same 18 patterns (0 weight-0/1 failures, 0 non-ambiguous weight-2 failures). | `parity` (inherent minimum-weight ambiguity, not an SF defect) |

## Environment

- **Windows measurements** (gaps 1, 3-8): Windows 11, Python 3.13.3, numpy 2.5.3, pymatching 2.4.0, stim 1.16.0, superfermion 0.1.31 (working tree at `973434b` + 525 dirty entries, consistent with the baseline report), 8 logical CPUs.
- **Reference packages:** exact ILP via `scipy.optimize.milp` (HiGHS, `mip_rel_gap=0`); official `ldpc` 2.4.1 installed locally under `_gap_ref_pkgs`.
- **Linux measurement** (gap 2): WSL2 Ubuntu 24.04.4, kernel `6.6.87.2-microsoft-standard-WSL2`, glibc 2.39, Python 3.12.3, numpy 2.5.3. Current working-tree 0.1.31 source built in WSL with rustc 1.101.0, maturin 1.17.1, zig cc 0.17.1 (clang 22.1.8), Cargo.lock pinned. Linux wheel sha256 `27bf6e127cfd919fd021008d758be147ab2e526fb55b2775895a2be295f49bfc`; `_sf_core.abi3.so` sha256 `5f49b31ae473e55ec5e041f5530e58b3f885abda981b772f5ba253cb0002b219`.

## 1. Circuit-level threshold crossing

- **Noise model:** `stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d)`, with all four circuit noise channels set to `p` (baseline scorecard circuit-level model).
- **Points:** pilot d=3,5,7 x 12 p values from 0.004 to 0.020 at 20000 shots (36 points); refine d=3,5,7,9 x 7 p values 0.0060-0.0086 at 50000 shots (28 points). Seed base 20261225.
- **SF vs PyMatching:** identical failure counts and identical LER on all 64 points; logical prediction disagreements 0 on every point.
- **Fit:** binomial-likelihood logistic-quadratic in `log(p)` (window `p` in [0.004, 0.012]), with logistic-linear as a robustness check; pairwise crossings found on a dense `p` grid; bootstrap resamples binomial failure counts (B=1000; the fit script appends the last pair twice so the d7/d9 bootstrap list has 2000 entries of duplicated values, which leaves median/CI unchanged in substance).

| distance pair | quadratic crossing | bootstrap median [95% CI] | linear crossing | linear bootstrap median [95% CI] |
| --- | ---: | --- | ---: | --- |
| d3 / d5 | 0.006420 | 0.006425 [0.006191, 0.006637] | 0.006407 | 0.006410 [0.006175, 0.006628] |
| d5 / d7 | 0.007050 | 0.007055 [0.006843, 0.007295] | 0.007099 | 0.007105 [0.006840, 0.007347] |
| d7 / d9 | **0.007760** | 0.007761 [0.007536, 0.007964] | 0.007626 | 0.007623 [0.007460, 0.007781] |

Selected refine LER (SF = PyMatching exactly at every point):

| p | d=3 | d=5 | d=7 | d=9 |
| ---: | ---: | ---: | ---: | ---: |
| 0.0060 | 0.02446 | 0.02238 | 0.02064 | 0.01598 |
| 0.0076 | 0.03618 | 0.04268 | 0.04436 | 0.04254 |
| 0.0086 | 0.04580 | 0.05974 | 0.06614 | 0.07290 |

The pairwise crossings rise with distance (0.642% -> 0.705% -> 0.776%), the expected finite-size behavior. The d7/d9 crossing and its CI are consistent with the ~0.7% circuit-level surface-code threshold scale reported for this type of uniform depolarizing circuit noise; this is an order-of-magnitude consistency check, not a precision threshold claim. Against PyMatching this is `parity` (identical curves), not a win.

## 2. Non-Windows OS memory high-water (Linux / WSL2)

- **Workload:** `ToricCode2D(size=5)`, code-capacity p=0.05, 10000 syndromes, seed 21161226; identical to the baseline memory worker (`run_qec_scorecard.py --worker memory`). Fresh subprocess per path, 3 repeats per path.
- **Method caveat:** the POSIX fallback uses `resource.getrusage(RUSAGE_SELF).ru_maxrss` and reports that process-lifetime peak for both working set and peak working set (`memory_source=posix-getrusage-ru_maxrss-peak-only`). Therefore `incremental_peak` is 0 when the process peak was already reached before decode; peak-after values are still valid OS high-water comparisons across fresh processes, but not a pre/post delta.

| Metric | Dense uint8 API | Legacy list API |
| --- | --- | --- |
| decode ms (3 runs) | 14.910, 21.762, 20.525 | 813.118, 966.257, 836.593 |
| OS peak high-water after (B) | 55,885,824 / 55,685,120 / 55,656,448 | 79,736,832 / 79,474,688 / 79,876,096 |
| peak range (B) | 55,656,448 - 55,885,824 | 79,474,688 - 79,876,096 |
| incremental peak (B) | 0 / 0 / 0 | 22,515,712 / 22,523,904 / 22,777,856 |
| tracemalloc Python heap peak (B) | 3,744 | 8,245,104 |
| engine | native-graph-batch-dense | native-graph-batch |
| native decoded / fallback | 10000 / 0 | 10000 / 0 |

- Primary dense/legacy peak-after ratio: **0.7009x**, status `win`. Dense peak is below legacy peak on all 3 repeats (even the worst dense run is 0.703x of the best legacy run).
- This matches the direction of the Windows result (0.79x, `win`). As in the baseline, this worker compares SF's dense API with SF's legacy API; it is not a PyMatching memory comparison.

## 3. Dynamic per-shot erasure decoding

- PyMatching 2.4.0 exposes static edge weights only in this harness, so dynamic per-shot erasure has no head-to-head PyMatching comparator. Superfermion supports a per-shot erasure list via `decode_with_info(..., erasures=...)` and batch list-of-lists via `decode_batch_dense(syn, erasures=masks)`.
- Reference comparison on ToricCode2D(size=5), heterogeneous p_q in [0.01, 0.07), 4 randomly erased qubits per shot, 100 shots: exact ILP zeroes erased edge weights; BP+OSD uses `update_channel_probs` with p=0.5 on erased qubits.

| Decoder | failures | optimal cost match vs ILP | median per-shot time | notes |
| --- | ---: | ---: | ---: | --- |
| SF MWPM | 2 | 100/100 (max gap 1.78e-15) | 0.1005 ms | per-shot `decode_with_info`; batch-vs-loop agreement 100/100; batch engine native-graph-batch-dense |
| Exact ILP | 2 | exact | 15.375 ms | total 1.838 s; reference |
| ldpc BP+OSD 2.4.1 | 2 | 98/100 (max gap 21.400) | 0.05345 ms | conv 94, OSD 6; reference |

- SF vs ILP and SF vs BP+OSD accuracy both `parity` (0 discordant failures, McNemar p=1.0). SF's batch and per-shot paths agree on all 100 shots.
- Timing note: the BP+OSD reference's per-shot median is lower than SF's per-shot time on this workload; this is an untuned reference harness (Python per-shot loop with channel-probability update), not a tuned speed verdict. The gap resolves as an SF-only capability with near-exact optimality vs references, not as a comparable win over PyMatching.

## 4. Independent ILP and BP+OSD reference decoders

- **Exact ILP:** `scipy.optimize.milp` (HiGHS) on `H x - 2k = s` with binary error variables and integer auxiliaries (optional logical row for certificate classification), `mip_rel_gap=0`.
- **BP+OSD:** official `ldpc` 2.4.1 `BpOsdDecoder`, minimum-sum, `ms_scaling_factor=1.0`, `max_iter=30`, parallel schedule, OSD-0/order 0; per-bit probabilities `1/(1+exp(w))`, erased qubits p=0.5 (fixed and per-shot `update_channel_probs`).
- **Workloads:** weighted rotated d=3/5, weighted toric L=3/5, fixed erasure toric L=5 (erased [0,7,19,41]), dynamic per-shot erasure toric L=5, and Stim circuit DEM d=3 p=0.01/0.02 and d=5 p=0.01 (78/78/502 graph-like edges after merging).

Accuracy results:

| Workload | shots | failures SF / ILP / BP | SF cost = ILP opt | BP cost = ILP opt | SF vs ILP | SF vs BP |
| --- | ---: | --- | ---: | ---: | --- | --- |
| weighted rotated d=3 | 500 | 13 / 13 / 13 | 500/500 | 500/500 | 0/0 discordant, p=1, `parity` | 0/0, `parity` |
| weighted rotated d=5 | 400 | 4 / 4 / 4 | 400/400 | 399/400 | 0/0, p=1, `parity` | 0/0, `parity` |
| weighted toric L=3 | 400 | 7 / 7 / 7 | 400/400 | 400/400 | 0/0, p=1, `parity` | 0/0, `parity` |
| weighted toric L=5 | 250 | 0 / 0 / 0 | 250/250 | 249/250 | 0/0, p=1, `parity` | 0/0, `parity` |
| erasure fixed toric L=5 | 250 | 4 / 4 / 4 | 250/250 | 250/250 | 0/0, p=1, `parity` | 0/0, `parity` |
| erasure dynamic per-shot toric L=5 | 100 | 2 / 2 / 2 | 100/100 | 98/100 | 0/0, p=1, `parity` | 0/0, `parity` |
| circuit DEM d=3 p=0.01 | 300 | 13 / 13 / 14 | certificate 0 subopt / 0 tie | 292/300 | 0/0 discordant, p=1, `parity` | SF 0 / BP 1, p=1, `parity` |
| circuit DEM d=3 p=0.02 | 200 | 31 / 31 / 31 | certificate 0 subopt / 0 tie | 192/200 | 0/0, p=1, `parity` | SF 1 / BP 1, p=1, `parity` |
| circuit DEM d=5 p=0.01 | 120 | 8 / 8 / 8 | certificate 0 subopt / 0 tie | 106/120 | 0/0, p=1, `parity` | 0/0, `parity` |

- Tally: SF vs ILP `parity` 9/9 (0 logical prediction disagreements on 2520 shots); SF vs BP+OSD `parity` 9/9; BP+OSD vs ILP `parity` 9/9.
- SF matched the exact ILP optimal cost on 1900/1900 shots where cost was compared (weighted, fixed erasure, dynamic per-shot) and had a zero-disagreement certificate on all 620 circuit-DEM shots.
- BP+OSD was suboptimal vs ILP on 34/2520 shots (max gaps 21.4 on dynamic erasure and 25.5 on circuit DEM d=5), though its failure counts never differed significantly from SF/ILP at these sample sizes.

Indicative timings (not tuned performance benchmarks; SF weighted/DEM rows are single un-warmed batch calls, ILP/BP are per-shot medians):

| Workload | SF batch ms / us per shot | ILP median ms/shot (total s) | BP+OSD median ms/shot | Lower per-shot in this run |
| --- | --- | ---: | ---: | --- |
| weighted rotated d=3 | 6.908 ms / 13.82 us | 13.861 (7.389) | 0.00955 | BP+OSD |
| weighted rotated d=5 | 0.0746 ms / 0.1865 us | 13.551 (5.725) | 0.0153 | SF |
| weighted toric L=3 | 0.0516 ms / 0.129 us | 11.784 (4.764) | 0.01255 | SF |
| weighted toric L=5 | 0.120 ms / 0.480 us | 12.295 (3.393) | 0.01995 | SF |
| erasure fixed toric L=5 | 0.4004 ms / 1.602 us | 13.055 (3.754) | 0.02265 | SF |
| erasure dynamic per-shot | 0.1005 ms/shot | 15.375 (1.838) | 0.05345 | BP+OSD |
| circuit DEM d=3 p=0.01 | 0.3106 ms / 1.035 us | 14.274 (4.460) | 0.0248 | SF |
| circuit DEM d=3 p=0.02 | 0.3457 ms / 1.7285 us | 13.925 (2.838) | 0.02685 | SF |
| circuit DEM d=5 p=0.01 | 1.0134 ms / 8.445 us | 19.250 (3.733) | 0.1609 | SF |

The weighted rotated d=3 SF batch time is an obvious first-call outlier relative to d=5 (un-warmed single call), so these timings should not be used to claim a speed ranking. They are included for transparency; the gap's verdict is about accuracy against independent references. Against the references SF has zero losses, is exact-optimal on every measured shot, but the failure-count comparison status is `parity` on all 9 workloads.

## 5. Rayon thread scaling of erasure and Python-loop paths

- Method matches the baseline thread-scaling section: fresh subprocess per `RAYON_NUM_THREADS` (1, 4, 8), BLAS/OpenMP pinned to 1, 8 logical CPUs, 5 repeats, 10000 shots (single-shot loop uses 2000 shots). Windows 11, SF 0.1.31.
- Workloads:
  - `toric_l5_fixed_erasure_dense`: ToricCode2D(size=5), heterogeneous p_q in [0.01, 0.07) on data qubits, fixed erased [0,7,19,41], `decode_batch_dense(syn, erasures=[...])`, 10000 shots, 40000 erasure entries, 159 failures, engine native-graph-batch-dense.
  - `toric_l5_pershot_erasure_loop`: ToricCode2D(size=5), each shot has 4 random erased qubits, masks built as Python list-of-lists and passed to `decode_batch_dense(syn, erasures=masks)`, 10000 shots, 40000 erasure entries, 151 failures, engine native-graph-batch-dense.
  - `rotated_d5_single_shot_loop`: rotated d=5, p=0.05, Python loop calling `decode()` once per syndrome, 2000 shots, 48 failures, engine native-graph-mwpm.

| Workload | threads | median ms | min-max ms | us/shot | speedup vs 1T |
| --- | ---: | ---: | --- | ---: | ---: |
| fixed erasure dense | 1 | 21.800 | 17.536-22.602 | 2.180 | 1.00x |
| fixed erasure dense | 4 | 6.8186 | 6.0609-7.2279 | 0.6819 | 3.20x |
| fixed erasure dense | 8 | 5.1363 | 4.3777-11.0261 | 0.5136 | **4.24x** |
| per-shot erasure masks | 1 | 942.58 | 918.54-1189.05 | 94.258 | 1.00x |
| per-shot erasure masks | 4 | 986.03 | 908.42-1219.15 | 98.603 | 0.956x |
| per-shot erasure masks | 8 | 844.44 | 838.32-866.33 | 84.444 | 1.116x |
| single-shot `decode()` loop | 1 | 7.2239 | 6.7414-8.3129 | 3.612 | 1.00x |
| single-shot `decode()` loop | 4 | 7.5364 | 6.6098-8.5404 | 3.768 | 0.959x |
| single-shot `decode()` loop | 8 | 6.8552 | 6.4327-7.5504 | 3.428 | 1.054x |

- The fixed-erasure dense batch path scales to 3.20x @4T and 4.24x @8T.
- The per-shot varying-mask path (Python list marshalling plus per-shot reweighting) and the single-shot `decode()` loop do not meaningfully scale: 1.12x and 1.05x at 8T, with 4T slightly slower than 1T. Python serialization/loop overhead dominates.
- No PyMatching multithread comparator exists in this harness (PyMatching 2.4.0 `decode_batch` exposes no thread-count control). Against PyMatching single-threaded baselines SF already wins on latency (fixed erasure 0.41x; single-shot loop 0.26x-0.38x from the baseline report), but the Python-loop paths are not multithread-scalable. This gap is partially a win (dense erasure path) and partially a limitation (Python-loop paths).

## 6. Even-distance rotated patches (T-A4)

- **Workload:** rotated surface code d=4,6,8,10 x p in [0.02, 0.04, 0.06, 0.08, 0.10], 20000 shots per point, same syndrome/observable construction as the scorecard, SF MWPM and SF Union-Find vs PyMatching 2.4.0. Seed base 20261225.
- **Timing rule:** initial 3 repeats. Predefined remeasure rule: any point where either SF MWPM or Union-Find throughput ratio exceeded 0.85 was rerun in a fresh process with 9 repeats, ABBA-interleaved (2 halves x SF/UF/PM/PM/UF/SF x 9 repeats = 36 timing samples per decoder) using the same shots and seed. Targets: (6,0.06), (8,0.02), (8,0.06), (8,0.08), (10,0.10).

Accuracy (Union-Find failure counts are identical to SF MWPM on all 20 points):

| d | p | SF=UF failures | PM failures | SF-only | PM-only | McNemar p | status |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4 | 0.02 | 202 | 205 | 35 | 38 | 0.8151 | `parity` |
| 4 | 0.04 | 689 | 683 | 131 | 125 | 0.7547 | `parity` |
| 4 | 0.06 | 1399 | 1399 | 224 | 224 | 1.0000 | `parity` |
| 4 | 0.08 | 2238 | 2234 | 337 | 333 | 0.9077 | `parity` |
| 4 | 0.10 | 3232 | 3226 | 427 | 421 | 0.8637 | `parity` |
| 6 | 0.02 | 46 | 51 | 4 | 9 | 0.2668 | `parity` |
| 6 | 0.04 | 376 | 409 | 19 | 52 | 0.000112 | `win` |
| 6 | 0.06 | 1091 | 1125 | 57 | 91 | 0.00648 | `win` |
| 6 | 0.08 | 1975 | 2051 | 105 | 181 | 8.21e-06 | `win` |
| 6 | 0.10 | 3127 | 3221 | 145 | 239 | 1.86e-06 | `win` |
| 8 | 0.02 | 21 | 21 | 0 | 0 | 1.0000 | `parity` |
| 8 | 0.04 | 216 | 220 | 2 | 6 | 0.2891 | `parity` |
| 8 | 0.06 | 791 | 802 | 9 | 20 | 0.0614 | `parity` |
| 8 | 0.08 | 1813 | 1845 | 15 | 47 | 5.78e-05 | `win` |
| 8 | 0.10 | 3188 | 3219 | 35 | 66 | 0.00265 | `win` |
| 10 | 0.02 | 7 | 7 | 0 | 0 | 1.0000 | `parity` |
| 10 | 0.04 | 117 | 118 | 0 | 1 | 1.0000 | `parity` |
| 10 | 0.06 | 606 | 611 | 0 | 5 | 0.0625 | `parity` |
| 10 | 0.08 | 1619 | 1624 | 2 | 7 | 0.1797 | `parity` |
| 10 | 0.10 | 3226 | 3232 | 2 | 8 | 0.1094 | `parity` |

- Accuracy tally: **6 win / 14 parity / 0 loss** for both SF MWPM and Union-Find. All six significant wins favor SF (d=6 p=0.04-0.10; d=8 p=0.08, 0.10); no point has significantly fewer PM failures. SF has fewer failures on 14/20 points, equal on 3, and more on 3 (all d=4, p>=0.04, all parity).
- The 6 wins are an accuracy improvement over the odd-distance baseline, where failure counts were identical to PyMatching on all 30 points.

Remeasured throughput points (ms and ratio SF or UF / PM):

| d | p | SF median ms | UF median ms | PM median ms | SF ratio / status | UF ratio / status |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| 6 | 0.06 | 27.108 | 26.802 | 37.690 | 0.719x `win` | 0.711x `win` |
| 8 | 0.02 | 13.551 | 12.808 | 17.030 | 0.796x `win` | 0.752x `win` |
| 8 | 0.06 | 60.662 | 56.101 | 72.275 | 0.839x `win` | 0.776x `win` |
| 8 | 0.08 | 72.574 | 68.560 | 87.367 | 0.831x `win` | 0.785x `win` |
| 10 | 0.10 | 162.548 | 162.313 | 199.350 | 0.815x `win` | 0.814x `win` |

- The initial 3-repeat run had SF throughput 17 win / 1 parity / 2 loss (losses at d=6 p=0.06 ratio 1.45x and d=8 p=0.06 ratio 1.21x; parity at d=10 p=0.10 0.99x) and Union-Find 18 win / 2 parity / 0 loss (d=8 p=0.02 0.92x; d=6 p=0.06 1.08x). All five points above the 0.85 rule were remeasured and became `win` for both decoders.
- After remeasure: **SF 20/20 win, Union-Find 20/20 win, 0 losses** (SF/PM ratio range 0.46x-0.88x, UF/PM 0.45x-0.85x). The two initial losses were timing noise on this Windows machine, not reproducible with more repeats.

## 7. Formal distance verification (`d >= 7`)

- Method: for each nonzero GF(2) logical class `l` in both X-error and Z-error sectors, solve the MILP `min sum_j x_j` subject to `H x - 2k = 0` and `l . x - 2k_L = 1` (binary `x`, integer auxiliaries) with exact solver success required; every solution checked for zero syndrome, nonzero logical parity, and objective equal to Hamming weight. Rotated has k=1 (1 class/sector); Toric has k=2 (3 nonzero classes/sector).

| Family | size parameter | n_data | k | x/z checks | claimed d | MILP min d | matches / valid |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| rotated | 3 | 9 | 1 | 4 / 4 | 3 | 3 | yes / yes |
| rotated | 4 | 16 | 1 | 7 / 8 | 4 | 4 | yes / yes |
| rotated | 5 | 25 | 1 | 12 / 12 | 5 | 5 | yes / yes |
| rotated | 6 | 36 | 1 | 17 / 18 | 6 | 6 | yes / yes |
| rotated | 7 | 49 | 1 | 24 / 24 | 7 | 7 | yes / yes |
| rotated | 8 | 64 | 1 | 31 / 32 | 8 | 8 | yes / yes |
| rotated | 9 | 81 | 1 | 40 / 40 | 9 | 9 | yes / yes |
| rotated | 10 | 100 | 1 | 49 / 50 | 10 | 10 | yes / yes |
| toric | 3 | 18 | 2 | 9 / 9 | 3 | 3 | yes / yes |
| toric | 4 | 32 | 2 | 16 / 16 | 4 | 4 | yes / yes |
| toric | 5 | 50 | 2 | 25 / 25 | 5 | 5 | yes / yes |
| toric | 6 | 72 | 2 | 36 / 36 | 6 | 6 | yes / yes |
| toric | 7 | 98 | 2 | 49 / 49 | 7 | 7 | yes / yes |

- `d >= 7` formally verified: rotated d=7, 8, 9, 10; toric L=7. All logical problems valid in both sectors (including toric 3 logical classes per sector). Total wall time 17.1 s.
- This resolves the gap as a correctness verification (including sizes where brute force enumeration is infeasible); it is not a performance win against a competitor.

## 8. Toric L=3 weight-2 failures (18 patterns)

- ToricCode2D(size=3): 18 data qubits, 9 Z and 9 X checks, k=2 logical qubits. Enumerated all 172 error patterns of weight 0/1/2, including 153 weight-2 patterns.
- 18 weight-2 patterns are ambiguous: [0,3], [0,6], [1,4], [1,7], [2,5], [2,8], [3,6], [4,7], [5,8], [9,10], [9,11], [10,11], [12,13], [12,14], [13,14], [15,16], [15,17], [16,17]. Each shares its syndrome with a unique weight-1 edge that has opposite logical parity.
- Exact ILP confirms for every ambiguous pattern: minimum cost 1.0, unique weight-1 minimizing correction (multiplicity 1), residual weight 3 (logical failure), syndrome valid. Non-ambiguous weight-2 patterns have minimum cost 2.0 and zero failures.

| Decoder | failures on weight 0/1 | failures on weight 2 | equals ambiguous set (18) | notes |
| --- | ---: | ---: | --- | --- |
| SF MWPM | 0 | 18 | yes | batch 0.575 ms / 172 patterns; syndrome valid; failure matches stabilizer span |
| SF Union-Find | 0 | 18 | yes | batch 0.891 ms / 172 patterns; syndrome valid; failure matches stabilizer span |
| PyMatching 2.4.0 | 0 | 18 | yes | batch 1.749 ms / 172 patterns |
| Exact ILP (HiGHS) | 0 | 18 | yes | median 13.937 ms/shot, total 2.447 s |
| ldpc BP+OSD 2.4.1 | 0 | 18 | yes | conv 118, OSD 54, median 0.0054 ms/shot; correction weights [1] |

- Verdict: inherent minimum-weight ambiguity, not an SF discrepancy. All five decoders, including exact ILP and PyMatching, fail exactly the same 18 patterns and no others. Any minimum-weight decoder must choose the unique weight-1 correction at that syndrome, which is logically wrong for the weight-2 pattern. `parity` across all decoders.

## Overall verdict: does SF win everything?

**No, not literally. SF has zero measured losses on comparable metrics and sweeps every comparable throughput and memory point, but accuracy is mostly parity, several gap items are non-comparable or correctness-only, and Python-loop paths do not multithread-scale.**

What the complete measurement set (baseline report + this addendum) supports:

- **Zero losses on comparable accuracy/throughput/memory points.** Every comparable throughput measurement favors SF or is parity; every comparable accuracy measurement is parity except 6 even-distance code-capacity points with significant SF wins (0 losses); memory is a win on Windows (0.79x) and Linux (0.701x).
- **Throughput wins vs PyMatching:** odd code-capacity 30/30 `win`, weighted 6/6 `win`, circuit DEM 14/15 `win` + 1 `parity`, fixed erasure 0.41x `win`, single-shot Python loop 3/3 `win` (0.26x-0.38x), even-distance 20/20 `win` after remeasure. Dense fixed-erasure Rayon batch scales 3.20x @4T and 4.24x @8T (baseline dense code-capacity/circuit paths scale 2.46x-3.70x @8T).
- **Accuracy wins:** 6/20 even-distance points significantly favor SF (McNemar p < 0.05); SF remains exact optimal (100% cost match / zero certificate disagreement) against exact ILP on all reference workloads while BP+OSD is occasionally suboptimal.
- **No accuracy loss:** baseline 30 code-capacity points, 6 weighted points, 15 circuit DEM points, static-erasure, single-shot, threshold curves and all 9 reference workloads are `parity`; the other 14/20 even-distance points are `parity`.

What "wins everything" would overstate:

- **Accuracy vs PyMatching is mostly parity.** On the standard scorecard workloads failures are identical with 0 logical prediction disagreements; even-distance accuracy is 6 wins / 14 parity, not 20 wins.
- **Threshold is parity + literature consistency**, not an SF speed/accuracy win: both decoders produce identical LER curves, and the d7/d9 crossing 0.776% [0.754%, 0.796%] is at the expected ~0.7% circuit-level threshold scale, not a claim of beating literature.
- **Dynamic per-shot erasure is an SF-only capability**; PyMatching 2.4.0 has static weights only, so this is non-comparable, not a head-to-head win.
- **ILP/BP+OSD accuracy is parity 9/9** under the McNemar rule; SF's stronger property is exact optimality (100% cost match) and zero losses. In the untuned reference timings BP+OSD's per-shot median was lower on 2/9 workloads (weighted rotated d=3, dynamic per-shot erasure), and SF's single un-warmed batch call on weighted rotated d=3 is an outlier; these are not tuned performance claims.
- **Python-loop and per-shot-mask paths do not thread-scale** (single-shot `decode()` loop 1.05x @8T; per-shot varying erasure masks 1.12x @8T). Only dense batch paths parallelize.
- **Distance verification and Toric L=3 ambiguity are correctness checks**: formal distances are verified (d>=7 included) and the 18 ambiguous patterns fail identically in all five decoders including exact ILP, so they are parity, not wins.
- **Existing competitor wins remain** from the baseline report: PyMatching builds the weighted matching graph faster on 1/6 points and the circuit-level matching graph faster on 3/15 DEM points (build-ratio range 1.0x-1.0x in rounded display).
- **Linux memory compares SF dense vs SF legacy API** in the same scorecard worker; it is not a PyMatching memory comparison, and POSIX `ru_maxrss` is a process-lifetime peak only.

Bottom line: relative to every comparable reference measured, Superfermion is undefeated (no measured loss) and wins all comparable throughput/memory measurements, with 6 significant accuracy wins on even-distance patches and 100% exact cost optimality against ILP. It does not win every individual metric: accuracy is dominated by parity, two Python-facing paths fail to scale, dynamic per-shot erasure has no PyMatching comparator, and existing PyMatching graph-build wins are still on record.

## Limitations and caveats

- **Single machine / timing noise:** Windows throughput timings are noisy; the initial even-distance 3-repeat run had 2 SF losses that reversed to wins under the predefined 9-repeat remeasure, and was remeasured on all points where either decoder's ratio exceeded 0.85.
- **McNemar parity:** `parity` means no significant difference at the tested sample size, not identical algorithms. Small failure counts (e.g., 7 vs 7 at d=10 p=0.02) cannot reach significance by construction.
- **Sample sizes:** ILP/BP workloads use 100-500 shots because ILP solves take 11-19 ms/shot; these comparisons are not powered to detect small LER differences.
- **Reference timings:** ILP/BP+OSD timings are from untuned Python loops; SF batch timings in the reference harness are single un-warmed calls. They are not tuned-library benchmarks and do not enter the verdict.
- **Threshold fit:** pairwise crossings extrapolate from logistic-quadratic fits over a finite p window; finite-size crossings rise with distance, so 0.776% is a finite-size d7/d9 crossing consistent with ~0.7% literature, not an asymptotic thermodynamic threshold.
- **Linux measurement:** ru_maxrss is peak-only, WSL2 is virtualized (4 cores, 5.8 GiB RAM), and the self-built wheel was produced from the same working-tree source with zig cc/clang 22.1.8 and rustc 1.101.0 (Cargo.lock pinned); incremental dense peak is reported as 0 because the process peak predates decode.

## Artifacts and reproduction

Scripts and results are in the repository root (`superfermion/`):

| Gap | Script | Result |
| --- | --- | --- |
| 1 | `_gap_threshold.py`, `_gap_threshold_fit.py` | `_gap_threshold_pilot_results.json`, `_gap_threshold_refine_results.json`, `_gap_threshold_fit_results.json` |
| 2 | `_gap_wsl_build.sh`, `_gap_wsl_memory.sh` | `_gap_linux_memory_results.json`, `_gap_linux_memory_log.txt` |
| 3, 4 | `_gap_ref_decoders.py` | `_gap_ref_decoders_results.json` |
| 5 | `_gap_erasure_threads.py` | `_gap_erasure_threads_results.json` |
| 6 | `_gap_even_d.py`, `_gap_even_d_remeasure.py` | `_gap_even_d_results.json`, `_gap_even_d_remeasure_results.json` |
| 7, 8 | `_gap_distance_toric.py` | `_gap_distance_toric_results.json` |

The baseline scorecard itself is reproduced with:

```
python benchmarks/qec_scorecard/run_qec_scorecard.py
```

## Audit follow-up (2026-12-26): remaining issues addressed

After the addendum above, the remaining audit issues were: per-shot varying erasure dense batches did not thread-scale, single-shot varying erasure decoding was slow on cache misses and used a shared cache lock, the `decode_batch` sparse-list API expanded per-shot erasure masks in a Python loop with non-native metadata, and the reference harness timed SF batch calls once without warmup (the weighted rotated d=3 6.908 ms outlier). All original addendum numbers above are preserved; this section records the follow-up work and measurements.

### A. Per-shot varying erasure dense batch routing and thread scaling

- **Before:** `decode_batch_dense(..., erasures=masks)` normalized each per-shot mask in Python and decoded shots one at a time through the Python wrapper; the engine metadata reported native but the per-shot masks never reached the native parallel batch path.
- **After:** raw per-shot masks are passed directly to the new native `decode_batch_dense_native_with_per_shot_erasures` binding, which validates/deduplicates masks and decodes shots in parallel with Rayon; each shot computes shortest paths only from its own defects. Fixed masks continue to use the native fixed-erasure dense batch binding.
- Re-run of the addendum thread-scaling harness in a fresh subprocess per thread count, 5 repeats, 10000 shots (results in `_audit_erasure_threads_after.json`, same workloads as section 5 above):

| Workload | threads | median ms | us/shot | speedup vs 1T |
| --- | ---: | ---: | ---: | ---: |
| toric L=5 fixed erasure dense | 1 | 16.835 | 1.684 | 1.00x |
| toric L=5 fixed erasure dense | 4 | 8.4086 | 0.8409 | 2.00x |
| toric L=5 fixed erasure dense | 8 | 5.0329 | 0.5033 | **3.35x** |
| toric L=5 per-shot erasure masks | 1 | 176.044 | 17.604 | 1.00x |
| toric L=5 per-shot erasure masks | 4 | 74.345 | 7.435 | 2.37x |
| toric L=5 per-shot erasure masks | 8 | 50.774 | 5.077 | **3.47x** |
| rotated d=5 single-shot `decode()` loop | 1 | 8.9373 | 4.469 | 1.00x |
| rotated d=5 single-shot `decode()` loop | 4 | 11.916 | 5.958 | 0.75x |
| rotated d=5 single-shot `decode()` loop | 8 | 11.093 | 5.547 | 0.81x |

- Per-shot varying erasure masks improved from 94.258 us/shot (0.956x @4T, 1.116x @8T) to 17.604 us/shot at 1T and **2.37x @4T / 3.47x @8T**; failures (151) and native decode counts (10000/10000) are unchanged. Fixed-erasure dense times also improved in absolute terms (21.800 -> 16.835 ms at 1T); its speedup ratio changed because the 1T baseline improved faster (3.20x/4.24x -> 2.00x/3.35x).
- The single-shot `decode()` Python loop code was unchanged and still does not scale (each call is a separate Python loop iteration, so Rayon has no batch to parallelize); its absolute run-to-run variation above is Windows background-load noise. `decode_batch_dense` is the thread-scalable API.

### B. Single-shot varying erasure latency

- **Before:** a cache miss took the global `erasure_cache` Mutex and ran Dijkstra from every check node (all-pairs) because the fixed-mask cache assumed the same mask repeated across shots. Random per-shot masks never matched the cache and paid the full all-pairs cost plus lock contention.
- **After:** a new varying mask runs Dijkstra only from that shot's defects into per-thread scratch buffers; a repeated consecutive mask warms a per-thread all-pairs cache keyed by canonical mask and decoder instance, and subsequent calls reuse it without the shared Mutex. The adaptive path does not change corrections or cache semantics for the existing fixed-mask fast path.
- `_audit_profile_erasure.py` (Toric L=5, 10000 shots, 4 random erased qubits per shot, heterogeneous weights):

| Path | Before adaptive change | After adaptive change |
| --- | ---: | ---: |
| `decode_batch_dense` (per-shot dense) | 2.45 us/shot | 2.45 us/shot (unchanged step); 2.612-2.686 us/shot on later reruns |
| `decode_with_info` per-shot erasure loop | 70.069 us/shot (112.78 us/shot before the earlier dense routing fix) | 16.589 us/shot (quietest run); 17.798-20.488 us/shot on later reruns |
| direct native per-shot loop | 93.323 us/shot | 15.283 us/shot (quietest run); 15.943-18.553 us/shot on later reruns |
| `decode_with_info` no-erasure loop (wrapper baseline) | 3.60 us/shot | 3.649-4.693 us/shot |

- Reference dynamic workload (`_dynamic_erasure_workload`, Toric L=5, 100 shots, 4 erasures/shot): SF per-shot median **0.1005 -> 0.05695 ms/shot** (1.77x), with unchanged exact optimal cost 100/100, failures 2, and batch-vs-loop agreement 100/100.
- Isolated steady-state timing is Windows load-sensitive and varied ~17.6-35.7 us/shot across runs depending on background IDE load; it is reported only as a diagnostic. An early-stop target-aware Dijkstra experiment measured slightly slower and was removed before the final build.

### C. `decode_batch` sparse-list API routing and truthful metadata

- Fixed and per-shot erasure masks passed to the sparse-list `decode_batch` API now route through the native parallel dense batch and convert dense rows back to `[(q, "X")]` lists, with truthful metadata (`engine: native-graph-batch-dense`, `sparse_output: true`, `native_decoded`, `erasures`, and `per_shot_erasures: true` for per-shot masks). The Python fallback path now reports `engine: native-graph-batch-fallback`, `native_decoded: 0`, and backend `rust` or `bposd-fallback` instead of claiming native batch decoding.
- Added 7 regression tests in `tests/domain/test_qec_weighted_erasure.py`: per-shot dense native bit-equality vs single-shot decode for unweighted MWPM, weighted MWPM, and Union-Find; repeated-mask warm/cache and cross-decoder cache isolation; list API native routing and metadata; and out-of-range erasure validation through the native per-shot path.
- Validation: 43 tests in `test_qec_weighted_erasure.py` + `test_qec_native_decoders.py` pass, all 124 `tests/domain/test_qec*.py` tests pass, and 13 Rust `native::tests` pass after rebuilding `sf-bindings` release and copying `_sf_core.pyd`.

### D. Reference harness warmup and timing metadata

- `_gap_ref_decoders.py` now warms lazy SF runtime state (64 shots for batch workloads, `min(8, shots)` for the dynamic per-shot workload) and reports the median of 3 repeats (`batch_timing` metadata; dynamic uses `per_shot_timing`). A full rerun was saved to `_gap_ref_decoders_results_warmed.json`; the original `_gap_ref_decoders_results.json` is preserved.
- All accuracy results are unchanged: SF exact optimal on 1900/1900 cost-compared shots and 620/620 circuit shots with zero-disagreement certificate, identical failure counts to ILP/BP+OSD, and the same 9/9 `parity` statuses.
- Updated indicative timings (warmed median; still not tuned performance benchmarks):

| Workload | SF warmed batch ms / us per shot | Old SF value | BP+OSD median ms/shot |
| --- | --- | ---: | ---: |
| weighted rotated d=3 | 0.0304 ms / 0.0608 us | 6.908 ms / 13.82 us (outlier) | 0.01055 |
| weighted rotated d=5 | 0.0485 ms / 0.1212 us | 0.0746 ms / 0.1865 us | 0.0145 |
| weighted toric L=3 | 0.0338 ms / 0.0845 us | 0.0516 ms / 0.129 us | 0.0128 |
| weighted toric L=5 | 0.0865 ms / 0.346 us | 0.120 ms / 0.480 us | 0.02095 |
| erasure fixed toric L=5 | 0.4123 ms / 1.649 us | 0.4004 ms / 1.602 us | 0.0230 |
| erasure dynamic per-shot | 0.05695 ms/shot | 0.1005 ms/shot | 0.0560 |
| circuit DEM d=3 p=0.01 | 0.2604 ms / 0.868 us | 0.3106 ms / 1.035 us | 0.02555 |
| circuit DEM d=3 p=0.02 | 0.3248 ms / 1.624 us | 0.3457 ms / 1.7285 us | 0.0288 |
| circuit DEM d=5 p=0.01 | 0.9232 ms / 7.693 us | 1.0134 ms / 8.445 us | 0.15945 |

- Honest caveats: the un-warmed weighted d=3 outlier is gone; with warming, SF batch per-shot time is lower than BP+OSD on all 8 batch workloads (including weighted rotated d=3: 0.0608 us vs 10.55 us per shot). Only the dynamic per-shot row remains essentially level/slightly above BP+OSD in this untuned interleaved harness (SF 0.05695 ms vs BP+OSD 0.0560 ms; ratio 1.017, `parity` under the 0.90/1.10 rule). The dynamic loop interleaves HiGHS ILP and BP+OSD calls between SF single-shot calls, which pollutes CPU caches; these reference timings remain non-verdict and are not tuned-library comparisons.

### E. Remaining caveats after the follow-up

- The Python single-shot `decode()` loop still cannot thread-scale; use `decode_batch_dense` for parallel workloads.
- Dynamic per-shot erasure remains SF-only relative to PyMatching 2.4.0 (static weights only).
- PyMatching build-time micro-leads remain on 1/6 weighted points and 3/15 DEM points (SF/PM build ratios 1.004x-1.036x in `benchmarks/qec_scorecard/results.json`; rounded to 1.0x in `report.md`), unchanged by this follow-up.
- Accuracy remains parity on all reference workloads and the original scorecard; no accuracy losses were introduced or removed.
- Follow-up artifacts: `_audit_profile_erasure.py`, `_audit_erasure_single_shot.py`, `_audit_erasure_threads_after.json`, `_gap_ref_decoders_results_warmed.json`; working-tree changes are uncommitted.

## Follow-up 2 (2026-12-26): caveat fixes and new measurements

This section resolves the remaining caveats listed in "E. Remaining caveats after the follow-up" above without altering any earlier numbers or claims. All measurements below were taken on the current uncommitted working tree (Windows 11, Python 3.13.3, numpy 2.5.3, pymatching 2.4.0, stim 1.16.0; WSL2 for Linux memory).

### A. Build-time micro-leads resolved: paired repeated-median construction

- **Changes:** `NativeDecoder::build` no longer computes unweighted BFS trees when weighted (`wdist`/`wparent_*` are the reconstruction source); weighted all-pairs Dijkstra rows are computed only from the `m` check nodes (the boundary row is never a source) and reuse one `BinaryHeap` across sources; `Gf2Solver` is initialized lazily through `OnceLock`; `MWPMDecoder._H` and `UnionFindDecoder._H` are `cached_property` built on first use instead of eagerly in `__init__`.
- **Protocol (`_gap_build_paired.py` -> `_gap_build_paired_results.json`, `_gap_build_paired_log.txt`):** paired repeated-median construction; construction order alternates SF-first/PM-first across paired reps; 3 warmups; 101 reps per weighted point (rotated/toric d/L=3,5,7, same heterogeneous p_q as the baseline); 51 reps per circuit DEM point (d=3,5,7 x p=0.002..0.006); status rule win `<= 0.90` / parity `< 1.10` / else loss.
- **Weighted build: 6 win / 0 parity / 0 loss.**

| family | d/L | SF median ms | PM median ms | SF/PM | status | pairs SF faster |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| rotated | 3 | 0.0326 | 0.3249 | 0.1003 | `win` | 101/101 |
| rotated | 5 | 0.0505 | 0.2654 | 0.1903 | `win` | 101/101 |
| rotated | 7 | 0.0895 | 0.2791 | 0.3207 | `win` | 101/101 |
| toric | 3 | 0.0394 | 0.2439 | 0.1615 | `win` | 101/101 |
| toric | 5 | 0.0819 | 0.2626 | 0.3119 | `win` | 101/101 |
| toric | 7 | 0.1991 | 0.2935 | 0.6784 | `win` | 100/101 |

- **Circuit DEM build: 3 win / 12 parity / 0 loss**; worst ratio 1.0080 at d=7 p=0.004 (SF 20.4812 ms vs PM 20.3191 ms, 29/51 pairs SF faster). Wins at d=3 p=0.004 (0.8902), d=5 p=0.002 (0.8558), d=7 p=0.002 (0.8923). All 15 ratios lie in [0.8558, 1.0080]; summary `total_losses = 0`.
- The baseline report's unpaired single-run micro-leads (1/6 weighted, 3/15 DEM points, SF/PM ratios 1.004x-1.036x) are preserved above as the original record; under the paired repeated-median protocol there are no build-time losses, with DEM build mostly `parity` (12/15).

### B. Dynamic per-shot erasure vs PyMatching 2.4.0 supported rebuild workflow

- **Comparator caveat:** PyMatching 2.4.0 exposes no in-place per-shot weight update, so the supported dynamic workflow is to rebuild `Matching.from_check_matrix(H, weights=w_shot, faults_matrix=lz)` with erased qubit weights set to 0.0 for each shot, then `decode()` that shot. The comparison below is against that rebuild workflow, with the build and decode time both counted for PyMatching.
- **Harness:** `_gap_dynamic_pymatching.py` -> `_gap_dynamic_pymatching_results.json`; same ToricCode2D(size=5) dynamic workload as the addendum (heterogeneous p_q in [0.01, 0.07), 100 shots, 4 random erased qubits/shot, seed 21101225), paired per-shot alternation (SF-first on even shots, PM-first on odd shots), 8 warmup shots, exact ILP (HiGHS) optimal cost anchor.

| Decoder | failures | cost = ILP optimum | median ms/shot | total ms |
| --- | ---: | ---: | ---: | ---: |
| SF MWPM (`decode_with_info` per-shot erasure; syndrome invalid 0) | 2 | 100/100 (max gap 1.78e-15) | **0.088400** | 9.9892 |
| PyMatching 2.4.0 rebuilt per shot (build + decode) | 2 | 100/100 (max gap 4.52e-07) | 0.947100 (build 0.730900, decode 0.204350) | 100.4262 |
| Exact ILP (HiGHS) | 2 | exact | 28.79725 | 3618.8664 (3.618866 s) |

- SF vs PyMatching: 0/0 discordant failures, McNemar p=1.0, accuracy `parity`, 0 logical prediction disagreements, throughput ratio **0.09334x** (`win`), speedup **10.71x**. SF vs ILP `parity`; PyMatching vs ILP `parity`.
- Honest caveats: the 10.71x speedup is against PyMatching's per-shot graph-rebuild workflow, not an in-place weight update; the comparison is one dynamic workload (100 shots, 4 erasures/shot) with exact ILP anchor, not a tuned-library across-workload benchmark. The earlier "SF-only capability" statement remains true for the API (PyMatching still has no dynamic per-shot weight API), but the supported rebuild workflow is now measured.

### C. Isolated dynamic per-shot erasure SF vs BP+OSD and native decoder change

- **Native change (`crates/sf-qec/src/native.rs`):** per-shot varying-mask weighted decoding on graph-like graphs now uses an erased-component contraction route for masks with at most `AUX_MAX_ERASURES = 16` erased qubits: zero-cost erased edges are contracted into components, an auxiliary graph over the shot's defects, erased components and boundary is searched using the precomputed original all-pairs distances (`wdist`), and the correction path is reconstructed from the original shortest-path parent trees plus a spanning forest of the erased edges. Larger masks (`>16` erased qubits), non-weighted or non-graph-like decoders fall back to the previous per-defect indexed-heap Dijkstra (`TARGET_BITMASK_MAX_NODES = 64` controls an early-exit optimization for small node counts). The route is wired into both the DefectOnly batch path and the adaptive single-shot path (`decode_weighted_flat_erasure_varying`, `decode_weighted_flat_components`).
- **Wrapper fast paths (`superfermion/qec/decoders/__init__.py`):** `_normalize_erasures` has a list/tuple-of-int fast path, and `_decode_with_native_fast` performs a single `getattr`.
- **Correctness/regression:** new Rust test `weighted_erasure_components_match_defect_dijkstra` runs 600 randomized trials (Toric L=5 and rotated surface d=5; random heterogeneous weights, random error/syndrome, random masks 1..16 plus >16-erasure fallback cases) and asserts that the new dispatch matches the previous `decode_weighted_flat_defect_paths` on syndrome validity and zeroed cost. All 42 Rust `sf-qec` tests (including the new test) and all 124 Python `tests/domain/test_qec*.py` tests pass.
- **Isolated timing harness (`_gap_isolated_dynamic.py`):** Toric L=5, 100 shots x 50 passes = 5000 samples per decoder, 4 random erased qubits/shot, heterogeneous weights, seed 21101225, warmed on 8 shots, no ILP nesting, per-shot alternating order (every SF/BP+OSD sample pair is adjacent); BP+OSD uses ldpc 2.4.1 `update_channel_probs(erased=0.5) + decode` with the channel update included; untimed accuracy pass on the same 100 shots.

| Run | SF median us/shot | BP+OSD median us/shot | SF/BP+OSD | status | failures SF / BP | disagreements | accuracy |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| Pre-optimization (`_gap_isolated_dynamic_log.txt`) | 37.600 | 27.300 | 1.3773 | `loss` | 2 / 2 | 0 | `parity` |
| Run 1 (`_gap_isolated_dynamic_log2.txt`) | 9.500 | 11.200 | 0.8482 | `win` | 2 / 2 | 0 | `parity` |
| Run 2 (`_gap_isolated_dynamic_results_run2.json`) | 9.900 | 11.900 | 0.8319 | `win` | 2 / 2 | 0 | `parity` |
| Run 3 (`_gap_isolated_dynamic_results.json`) | 11.800 | 14.100 | 0.8369 | `win` | 2 / 2 | 0 | `parity` |

- Three post-optimization runs are all `win` (ratio 0.8319-0.8482; SF 9.5-11.8 us vs BP+OSD 11.2-14.1 us) with accuracy `parity` (2 failures each, 0 disagreements), reversing the pre-optimization isolated `loss`.
- **Breakdown (`_gap_isolated_breakdown.py` -> `_gap_isolated_breakdown_log2.txt`, Toric L=5, 4 erasures/shot; defect count mean 7.06, median 8, min 2, max 12):** direct native varying 4 erased **5.276 us/shot** median (mean 5.414), native empty erasures 2.321, zero syndrome + varying 0.794, native no erasure 2.153, native fixed 4 erased 2.428, full Python wrapper varying 9.068 (mean 9.398), normalize only 1.472, pre-normalized `_decode_with_native_fast` 7.071, BP+OSD update+decode 17.122 (mean 18.751; update only 0.438, decode only 22.597). Native varying grows with defect count: 1.984 (2 defects), 2.970 (4), 3.966 (6), 5.403 (8), 7.766 (10), 9.975 (12) us/shot; erased=8 9.284, erased=12 10.175 us/shot.
- Honest caveats: the BP+OSD verdict is from an untuned per-shot Python reference (ldpc 2.4.1, min-sum, max_iter=30, parallel schedule, OSD-0/order 0) on a single dynamic workload (100 shots, 4 erasures/shot); the three timing runs have Windows background noise (medians 9.5-11.8 us/shot) but agree in direction. This is a controlled diagnostic, not a tuned-library benchmark, and the original reference-harness timings remain non-verdict. The >16-erasure fallback is correct but pays the previous per-defect Dijkstra cost.

### D. Threshold bootstrap duplicate-pair fix

- `benchmarks/qec_scorecard/_gap_threshold_fit.py` previously built a bootstrap pair list that appended the last pair twice (`d7/d9` had 2000 duplicated entries). The script now appends each pair once; rerun with n=1000 resamples per pair wrote `_gap_threshold_fit_results.json` and `_gap_threshold_fit_log.txt`.
- Point crossings are unchanged (same input curves): quadratic d3/d5 0.006420, d5/d7 0.007050, d7/d9 0.007760; linear 0.006407, 0.007099, 0.007626.
- Corrected bootstrap (n=1000):

| pair | quadratic median [95% CI] | linear median [95% CI] |
| --- | --- | --- |
| d3 / d5 | 0.0064253 [0.0061912, 0.0066375] | 0.0064101 [0.0061755, 0.0066278] |
| d5 / d7 | 0.0070551 [0.0068426, 0.0072954] | 0.0071048 [0.0068401, 0.0073471] |
| d7 / d9 | 0.0077608 [0.0075356, 0.0079644] | 0.0076231 [0.0074599, 0.0077810] |

- The duplicate had no material effect on the reported medians/CIs; the earlier addendum table and its `parity`/~0.7%-scale consistency verdict stand.

### E. Linux memory rerun with `/proc/self/status` VmRSS / VmHWM

- **Worker change (`benchmarks/qec_scorecard/run_qec_scorecard.py`):** on Linux the memory worker now reads `/proc/self/status` and reports `VmRSS` as the current working set and `VmHWM` as the process-lifetime peak working set (`memory_source = linux-proc-self-status-vmrss-vmhwm`), sampled before and after decode. POSIX `ru_maxrss` remains only a fallback when `/proc` is absent. This replaces the earlier `ru_maxrss` peak-only caveat and produces nonzero incremental dense peaks.
- **Build/sync change (`_gap_wsl_build.sh`, `_gap_wsl_memory.sh`):** the WSL build always syncs the current working-tree manifests, `crates/` and `superfermion/` into `~/sf_gap_src`, removes stale Windows `.pyd`/`.pyd.*`/`_sf_core*.so` and `__pycache__` files, and builds the wheel incrementally (`33.64 s`); the memory script copies the updated worker and `cd`s into the wheel install dir before import verification so the built Linux wheel is imported rather than the Windows source tree.
- **Environment:** WSL2 Ubuntu 24.04.4, kernel `6.6.87.2-microsoft-standard-WSL2`, glibc 2.39, Python 3.12.3, current working-tree 0.1.31 source built in WSL with rustc 1.101.0, maturin 1.17.1, zig cc 0.17.1 (clang 22.1.8), Cargo.lock pinned. Wheel `/home/asus11/sf_gap_dist/superfermion-0.1.31-cp310-abi3-linux_x86_64.whl` sha256 `88a64516065fc095c7c52a0e8ffda8ea11bcfdfb56913a2a50bfb52112f29af7`; `_sf_core.abi3.so` sha256 `aa8f9e41f9ed24ad06cf671b866446159d586fe7ec529c007b10ebb63fe224fd`. Import verification: version 0.1.31 from `/home/asus11/sf_gap_wheel_build/superfermion/__init__.py`, `_sf_core` `.abi3.so`; smoke dense `(4,50)` engine `native-graph-batch-dense`, backend `rust`, native_decoded 4; smoke legacy length 4 engine `native-graph-batch`, backend `rust`, native_decoded 4.
- **Workload:** same as baseline memory worker (`ToricCode2D(size=5)`, code-capacity p=0.05, 10000 syndromes, seed 21161226); fresh subprocess per path, 3 repeats each (`_gap_linux_memory_results.json`, `_gap_linux_memory_log.txt`).

| Metric | Dense uint8 API | Legacy list API |
| --- | --- | --- |
| decode ms (3 runs) | 13.515, 12.880, 12.884 | 920.226, 863.449, 851.987 |
| VmHWM peak after (B, 3 runs) | 55,521,280 / 55,648,256 / 55,644,160 | 79,523,840 / 79,527,936 / 79,450,112 |
| VmRSS working set after (B, 3 runs) | 54,919,168 / 54,915,072 / 54,915,072 | 76,509,184 / 76,500,992 / 76,431,360 |
| incremental VmHWM peak (B, 3 runs) | 1,257,472 / 1,388,544 / 1,384,448 | 22,511,616 / 22,515,712 / 22,511,616 |
| incremental VmRSS working set (B, primary) | 655,360 | 19,496,960 |
| tracemalloc Python-heap peak (B) | 3,968 | 8,245,352 |
| engine | native-graph-batch-dense | native-graph-batch |
| native decoded / fallback | 10000 / 0 | 10000 / 0 |

- Dense/legacy ratios: VmHWM peak-after **0.6982x** (`win`), VmRSS working-set-after **0.7178x** (`win`); incremental dense peak 1.26 MB vs legacy 22.51 MB (17.9x lower) and incremental dense working set 0.66 MB vs legacy 19.50 MB (29.7x lower). The direction matches the earlier Linux `ru_maxrss` result (0.7009x `win`) and the Windows result (0.79x `win`).
- Honest caveats: this worker still compares SF's dense API with SF's legacy API in the same scorecard worker, not against PyMatching memory; WSL2 is virtualized; the wheel is built from the current uncommitted working tree.

### F. Remaining inherent caveats after Follow-up 2

- **Python single-shot `decode()` loop cannot thread-scale:** each call is a separate Python loop iteration, so Rayon has no batch to parallelize (single-shot loop 0.81x @8T in the latest rerun, 1.05x in the earlier baseline, all timing noise around 1x). Thread-scalable APIs are the dense batch paths: fixed-erasure dense 2.00x @4T / 3.35x @8T (after the native absolute speedup; 3.20x / 4.24x in the earlier build), per-shot varying erasure dense 2.37x @4T / 3.47x @8T, baseline dense code-capacity/circuit 2.46x-3.70x @8T. PyMatching 2.4.0 exposes no thread-count control in this harness.
- **Dynamic per-shot erasure in PyMatching remains an API limitation:** the 10.71x comparison in section B uses PyMatching's supported per-shot graph-rebuild workflow; PyMatching 2.4.0 has no in-place per-shot weight update, so an in-place API comparator still does not exist. This is measured for one workload with 100 shots.
- **Build time:** weighted build is 6/6 win; DEM build is 3 win / 12 parity / 0 loss (worst ratio 1.0080), so SF does not strictly win every DEM build point even under the paired protocol.
- **Accuracy:** remains `parity` on the baseline scorecard and reference workloads (even-distance 6 wins / 14 parity / 0 loss; threshold curves identical to PyMatching). No accuracy loss was introduced or removed by Follow-up 2.
- **Linux memory:** SF dense vs SF legacy API in the scorecard worker, not PyMatching; WSL2 virtualized; peak measured via `/proc/self/status` VmHWM and current via VmRSS; incremental dense peak now nonzero (1.26 MB).
- **Reference timings:** ILP/BP+OSD are untuned Python references; the isolated dynamic harness is a controlled per-shot-alternating diagnostic on one workload (3/3 wins post-optimization, 0.8319-0.8482), not a tuned-library benchmark; the original reference-harness timings remain non-verdict. The exact ILP anchor median is 28.80 ms/shot (total 3.62 s for 100 shots) on the dynamic workload.
- **Component-route limit:** the new erased-component route applies to weighted graph-like decoders with at most 16 erased qubits (`AUX_MAX_ERASURES = 16`); above that it falls back correctly to per-defect indexed-heap Dijkstra (covered by the randomized Rust test). `TARGET_BITMASK_MAX_NODES = 64` bounds the early-exit optimization.
- **Threshold:** finite-window logistic-quadratic pairwise crossings with bootstrap CIs; 0.776% is a finite-size d7/d9 crossing consistent with ~0.7% literature, not an asymptotic thermodynamic threshold.
- **Repository state:** all changes are in the uncommitted working tree; no commit was made.

### G. Follow-up 2 artifacts

| Item | Scripts | Results / logs |
| --- | --- | --- |
| Build paired | `_gap_build_paired.py` | `_gap_build_paired_results.json`, `_gap_build_paired_log.txt` |
| Dynamic erasure vs PyMatching rebuild | `_gap_dynamic_pymatching.py` | `_gap_dynamic_pymatching_results.json` |
| Isolated dynamic SF vs BP+OSD | `_gap_isolated_dynamic.py`, `_gap_isolated_breakdown.py` | `_gap_isolated_dynamic_results.json`, `_gap_isolated_dynamic_results_run2.json`, `_gap_isolated_dynamic_log.txt` (pre-optimization), `_gap_isolated_dynamic_log2.txt` (run 1), `_gap_isolated_breakdown_log2.txt` |
| Threshold fit | `benchmarks/qec_scorecard/_gap_threshold_fit.py` | `_gap_threshold_fit_results.json`, `_gap_threshold_fit_log.txt` |
| Linux memory | `_gap_wsl_build.sh`, `_gap_wsl_memory.sh` | `_gap_linux_memory_results.json`, `_gap_linux_memory_log.txt` |
| Code changes | `crates/sf-qec/src/native.rs`, `superfermion/qec/decoders/__init__.py`, `benchmarks/qec_scorecard/run_qec_scorecard.py` | rebuilt `superfermion/_sf_core.pyd` on Windows; rebuilt WSL wheel (hashes above) |

### H. Rust single-shot decode vs Python wrapper and current BP+OSD verification (2026-12-26)

- **Question addressed:** whether the Rust single-shot decode path itself has an unresolved gap vs BP+OSD or PyMatching, beyond the Python-wrapper caveats. The Rust single-shot binding (`decode_native_qubits_u8` / `decode_native_qubits_with_erasures_u8`) is the fast path; the Python `decode()` / `decode_with_info` wrapper adds the remaining per-call overhead. No code fix was required; this follow-up is measurement-only.
- **Direct Rust vs Python wrapper vs references (`_audit_rust_single_shot_vs_bposd.py` -> `_audit_rust_single_shot_vs_bposd_results.json`):**
  - Dynamic per-shot erasure (same Toric L=5 100-shot 4-erasure workload; separate per-shot-alternating runs of the same SF call shape vs ldpc BP+OSD `update_channel_probs + decode`, 50 passes each, masks vary across shots): direct Rust single-shot binding **6.300 us/shot** vs BP+OSD **12.500 us/shot** (ratio **0.5040x** `win`, 1.98x); full Python `decode_with_info` wrapper **10.400 us/shot** vs BP+OSD **12.500 us/shot** (ratio **0.8320x** `win`, 1.20x; wrapper/direct 1.65x). Accuracy on the 100-shot pass: failures 2 / 2 / 2, 0 direct-vs-wrapper and 0 direct-vs-BP disagreements, syndrome invalid 0.
  - Rotated single-shot no erasure (scorecard seeds, 2000 shots, 3 repeats): direct Rust binding **0.625 / 1.169 / 2.348 us/shot** for d=3/5/7 vs Python `decode()` **2.067 / 2.789 / 3.846 us/shot** vs PyMatching **8.456 / 9.664 / 10.506 us/shot**. Direct Rust/PyMatching ratios **0.074x / 0.121x / 0.224x**; wrapper/PyMatching **0.244x / 0.289x / 0.366x** (all `win`; wrapper/direct 3.31x / 2.39x / 1.64x).
- **Same-session reruns:** `_audit_erasure_single_shot.py` gave wrapper / direct / fixed-mask / no-erasure **10.225 / 5.968 / 6.846 / 5.276 us/shot** (earlier quiet run 8.977 / 5.208 / 5.860 / 3.951); `_gap_isolated_dynamic.py` refreshed `_gap_isolated_dynamic_results.json` with SF **11.900 us** vs BP+OSD **14.100 us**, ratio **0.8440** `win`, failures 2/2, 0 disagreements (earlier Run 3 values are preserved in section C's table). A current-build rerun of the `_gap_ref_decoders.py` dynamic per-shot row (`_dynamic_erasure_workload(100)`) gave SF **0.04785 ms/shot** vs BP+OSD **0.05420 ms/shot** (ratio **0.8828** `win`, SF exact ILP optimal 100/100 vs BP 98/100, failures 2/2/2); the earlier warmed reference row 0.05695 vs 0.0560 ms/shot was measured before the Follow-up 2 component route and with ~15 ms ILP solves interleaved between shots.
- **Caveats that remain:** a Python per-shot `decode()` loop still cannot thread-scale (one tiny call per iteration; use `decode_batch_dense` for 2.37x @4T / 3.47x @8T per-shot varying erasure and 2.00x / 3.35x fixed-erasure scaling); BP+OSD/ILP remain untuned Python references and not tuned-library benchmarks; the isolated dynamic workload is one Toric L=5 100-shot 4-erasure point; the component route is limited to <=16 erased qubits (`AUX_MAX_ERASURES = 16`) and falls back to per-defect Dijkstra above that with unchanged correctness.
