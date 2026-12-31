"""Superfermion QEC decoder scorecard benchmark.

Compares the native Rust MWPM/Union-Find decoders in ``superfermion.qec`` with
PyMatching on identical rotated-surface-code code-capacity instances, at scale,
and measures the dense uint8 batch API against the legacy list batch path.

The scorecard also covers weighted matching (T-A1), circuit-level Stim DEM
decoding (T-A3), erasure decoding (T-A6), Python-loop single-shot latency,
Rayon multi-thread scaling and OS-level memory high-water marks (T-A5).

Run from the repository root::

    python benchmarks/qec_scorecard/run_qec_scorecard.py

Outputs ``results.json`` and ``report.md`` next to this script.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

# Pin single-threaded execution before importing native extensions so the
# comparison is like-for-like on one CPU thread.
for _var in (
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import pymatching  # noqa: E402
except Exception as _exc:  # pragma: no cover - optional reference decoder
    pymatching = None
    _PYMATCHING_IMPORT_ERROR = _exc
else:
    _PYMATCHING_IMPORT_ERROR = None

try:
    import stim  # noqa: E402
except Exception as _exc:  # pragma: no cover - optional ecosystem reference
    stim = None
    _STIM_IMPORT_ERROR = _exc
else:
    _STIM_IMPORT_ERROR = None

from superfermion.qec import (  # noqa: E402
    DetectorErrorModelDecoder,
    MWPMDecoder,
    RotatedSurfaceCode,
    ToricCode2D,
    UnionFindDecoder,
)

Z_95 = 1.959963984540054


def wilson_interval(failures: int, shots: int, z: float = Z_95) -> list[float]:
    """Two-sided Wilson score interval for a binomial proportion."""
    if shots <= 0:
        return [0.0, 0.0]
    p = failures / shots
    denom = 1.0 + z * z / shots
    centre = (p + z * z / (2.0 * shots)) / denom
    half = (
        z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * shots)) / shots) / denom
    )
    return [max(0.0, centre - half), min(1.0, centre + half)]


def mcnemar_exact(sf_only: int, pm_only: int) -> float:
    """Exact two-sided McNemar p-value on discordant paired outcomes."""
    total = sf_only + pm_only
    if total == 0:
        return 1.0
    smaller = min(sf_only, pm_only)
    tail = sum(math.comb(total, k) for k in range(smaller + 1)) / (2**total)
    return min(1.0, 2.0 * tail)


def apply_checks(vectors: np.ndarray, rows: list[list[int]]) -> np.ndarray:
    """Compute check parities ``vectors @ H.T mod 2`` for sparse row supports."""
    out = np.zeros((vectors.shape[0], len(rows)), dtype=np.uint8)
    for i, support in enumerate(rows):
        if not support:
            continue
        acc = vectors[:, int(support[0])].copy()
        for q in support[1:]:
            acc ^= vectors[:, int(q)]
        out[:, i] = acc
    return out


def apply_logical(vectors: np.ndarray, support: list[int]) -> np.ndarray:
    if not support:
        return np.zeros(vectors.shape[0], dtype=np.uint8)
    acc = vectors[:, int(support[0])].copy()
    for q in support[1:]:
        acc ^= vectors[:, int(q)]
    return acc.astype(np.uint8)


def build_rotated_instance(distance: int):
    code = RotatedSurfaceCode(distance=distance)
    _x_checks, z_checks = code.stabilizers()
    n_data = code.n_data
    _x_logicals, z_logicals = code.logical_operators()
    lz_support = [int(q) for q in z_logicals[0]]
    hz = np.zeros((len(z_checks), n_data), dtype=np.uint8)
    for i, support in enumerate(z_checks):
        for q in support:
            hz[i, int(q)] = 1
    return n_data, z_checks, hz, lz_support


def summarize_times(times_ms: list[float], shots: int) -> dict:
    ordered = sorted(times_ms)
    median = float(np.median(ordered))
    return {
        "repeats": len(ordered),
        "median_ms": median,
        "min_ms": float(ordered[0]),
        "max_ms": float(ordered[-1]),
        "us_per_shot": median * 1000.0 / shots if shots else 0.0,
        "all_ms": [float(t) for t in times_ms],
    }


def benchmark_decode(decode_fn, syndromes: np.ndarray, repeats: int, warmup: int):
    warmup_shots = min(warmup, syndromes.shape[0])
    if warmup_shots > 0:
        decode_fn(syndromes[:warmup_shots])
    times_ms = []
    output = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        output = decode_fn(syndromes)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return output, times_ms


def benchmark_build_interleaved(factories, repeats: int, warmup: int = 1):
    """Time fresh constructor calls round-robin after warm-up."""
    names = list(factories)
    if not names:
        return {}
    for _ in range(max(0, int(warmup))):
        for name in names:
            factories[name]()
    times_ms = {name: [] for name in names}
    last = {}
    for repeat in range(max(1, int(repeats))):
        offset = repeat % len(names)
        order = names[offset:] + names[:offset]
        for name in order:
            t0 = time.perf_counter()
            obj = factories[name]()
            times_ms[name].append((time.perf_counter() - t0) * 1000.0)
            last[name] = obj
    return {
        name: (last[name], summarize_times(times_ms[name], 0))
        for name in names
    }


def accuracy_status(sf_only: int, pm_only: int, p_value: float) -> str:
    if sf_only == 0 and pm_only == 0:
        return "parity"
    if p_value >= 0.05:
        return "parity"
    return "win" if sf_only < pm_only else "loss"


def throughput_status(sf_ms: float, pm_ms: float) -> str:
    if pm_ms <= 0:
        return "not_comparable"
    ratio = sf_ms / pm_ms
    if ratio <= 0.9:
        return "win"
    if ratio < 1.1:
        return "parity"
    return "loss"


def _aggregate_status(statuses: list[str]) -> str:
    if not statuses:
        return "not_comparable"
    wins = statuses.count("win")
    losses = statuses.count("loss")
    if wins > losses:
        return "win"
    if losses > wins:
        return "loss"
    return "parity"


def _parse_code_workloads(spec: str) -> list[tuple[str, int]]:
    workloads: list[tuple[str, int]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        family, _, distance = item.partition(":")
        family = family.strip().lower()
        if family not in ("rotated", "toric"):
            raise ValueError(
                f"unknown code family {family!r}; expected 'rotated' or 'toric'"
            )
        workloads.append((family, int(distance)))
    if not workloads:
        raise ValueError("at least one code workload is required")
    return workloads


def _build_code_instance(family: str, distance: int):
    if family == "rotated":
        code = RotatedSurfaceCode(distance=distance)
    elif family == "toric":
        code = ToricCode2D(size=distance)
    else:
        raise ValueError(f"unknown code family: {family!r}")
    _x_checks, z_checks = code.stabilizers()
    _x_logicals, z_logicals = code.logical_operators()
    n_data = int(code.n_data)
    lz_support = [int(q) for q in z_logicals[0]]
    hz = np.zeros((len(z_checks), n_data), dtype=np.uint8)
    for i, support in enumerate(z_checks):
        for q in support:
            hz[i, int(q)] = 1
    return n_data, z_checks, hz, lz_support


def run_weighted_head_to_head(cfg) -> dict:
    """Weighted matching vs weighted PyMatching on heterogeneous noise."""
    if pymatching is None:
        raise RuntimeError(
            f"PyMatching is required for the weighted scorecard: "
            f"{_PYMATCHING_IMPORT_ERROR}"
        )
    rows = []
    shots = cfg.weighted_shots
    for family, distance in cfg.weighted_workloads:
        n_data, z_checks, hz, lz_support = _build_code_instance(
            family, distance
        )
        seed = (
            cfg.seed
            + 710000
            + (0 if family == "rotated" else 100000)
            + distance * 1000
        )
        p_rng = np.random.default_rng(seed)
        probs = 0.01 + 0.06 * p_rng.random(n_data)
        weights = np.log((1.0 - probs) / probs)
        rng = np.random.default_rng(seed + 1)
        errs = (
            rng.random((shots, n_data), dtype=np.float32) < probs
        ).astype(np.uint8)
        syndromes = np.ascontiguousarray(
            apply_checks(errs, z_checks), dtype=np.uint8
        )
        logical_error = apply_logical(errs, lz_support)
        defect_counts = syndromes.sum(axis=1)
        lz = np.zeros(n_data, dtype=np.uint8)
        lz[lz_support] = 1

        built = benchmark_build_interleaved(
            {
                "sf": lambda: MWPMDecoder(
                    n_data, z_checks, weights=weights
                ),
                "pymatching": lambda: pymatching.Matching.from_check_matrix(
                    hz, weights=weights, faults_matrix=lz.reshape(1, -1)
                ),
            },
            cfg.build_repeats,
            cfg.build_warmup,
        )
        mwpm, sf_build = built["sf"]
        pm, pm_build = built["pymatching"]
        sf_build_ms = sf_build["median_ms"]
        pm_build_ms = pm_build["median_ms"]

        sf_corr, sf_times = benchmark_decode(
            mwpm.decode_batch_dense, syndromes, cfg.repeats, cfg.warmup
        )
        sf_info = dict(mwpm.last_info)
        pm_out, pm_times = benchmark_decode(
            pm.decode_batch, syndromes, cfg.repeats, cfg.warmup
        )

        sf_pred = apply_logical(sf_corr, lz_support)
        pm_pred = np.asarray(pm_out[:, 0], dtype=np.uint8)
        sf_invalid = int(
            np.count_nonzero(
                np.any(apply_checks(sf_corr, z_checks) != syndromes, axis=1)
            )
        )
        sf_fail_mask = sf_pred != logical_error
        pm_fail_mask = pm_pred != logical_error
        sf_failures = int(np.count_nonzero(sf_fail_mask))
        pm_failures = int(np.count_nonzero(pm_fail_mask))
        sf_only = int(np.count_nonzero(sf_fail_mask & ~pm_fail_mask))
        pm_only = int(np.count_nonzero(pm_fail_mask & ~sf_fail_mask))
        mcnemar_p = mcnemar_exact(sf_only, pm_only)
        disagree = int(np.count_nonzero(sf_pred != pm_pred))
        sf_timing = summarize_times(sf_times, shots)
        pm_timing = summarize_times(pm_times, shots)
        row = {
            "code": family,
            "distance": distance,
            "seed": seed,
            "shots": shots,
            "n_data": n_data,
            "n_checks": len(z_checks),
            "weights_min": float(weights.min()),
            "weights_max": float(weights.max()),
            "weights_mean": float(weights.mean()),
            "mean_defects": float(defect_counts.mean()),
            "max_defects": int(defect_counts.max()),
            "decoders": {
                "sf_mwpm_weighted": {
                    "failures": sf_failures,
                    "ler": sf_failures / shots,
                    "wilson_95": wilson_interval(sf_failures, shots),
                    "syndrome_invalid": sf_invalid,
                    "engine": sf_info.get("engine"),
                    "native_decoded": sf_info.get("native_decoded"),
                    "fallback_shots": shots
                    - int(sf_info.get("native_decoded") or 0),
                    "timing": sf_timing,
                    "build_ms": sf_build_ms,
                    "build_timing": sf_build,
                },
                "pymatching_weighted": {
                    "failures": pm_failures,
                    "ler": pm_failures / shots,
                    "wilson_95": wilson_interval(pm_failures, shots),
                    "timing": pm_timing,
                    "build_ms": pm_build_ms,
                    "build_timing": pm_build,
                },
            },
            "comparison": {
                "failures_equal": sf_failures == pm_failures,
                "discordant_sf_only": sf_only,
                "discordant_pm_only": pm_only,
                "mcnemar_exact_p": mcnemar_p,
                "accuracy_status": accuracy_status(sf_only, pm_only, mcnemar_p),
                "logical_prediction_agreements": shots - disagree,
                "logical_prediction_disagreements": disagree,
                "throughput_ratio_sf_over_pm": sf_timing["median_ms"]
                / pm_timing["median_ms"],
                "throughput_status": throughput_status(
                    sf_timing["median_ms"], pm_timing["median_ms"]
                ),
            },
        }
        rows.append(row)
        print(
            f"[weighted] {family} d/L={distance} sf_fail={sf_failures} "
            f"pm_fail={pm_failures} disagree={disagree} "
            f"sf_ms={sf_timing['median_ms']:.3f} "
            f"pm_ms={pm_timing['median_ms']:.3f}",
            flush=True,
        )
        del errs, syndromes, logical_error, sf_corr, pm_out, pm_pred
        gc.collect()
    return {
        "noise_model": (
            "heterogeneous per-qubit error probabilities "
            "p_q = 0.01 + 0.06 * U(0, 1); edge weights ln((1 - p_q) / p_q)"
        ),
        "build_repeats": cfg.build_repeats,
        "build_warmup": cfg.build_warmup,
        "rows": rows,
    }


def run_circuit_level(cfg) -> dict:
    """Circuit-level memory experiments with Stim DEM decoding."""
    if stim is None:
        raise RuntimeError(
            f"Stim is required for the circuit-level scorecard: "
            f"{_STIM_IMPORT_ERROR}"
        )
    if pymatching is None:
        raise RuntimeError(
            f"PyMatching is required for the circuit-level scorecard: "
            f"{_PYMATCHING_IMPORT_ERROR}"
        )
    noise_channels = [
        "after_clifford_depolarization",
        "before_round_data_depolarization",
        "before_measure_flip_probability",
        "after_reset_flip_probability",
    ]
    rows = []
    shots = cfg.circuit_shots
    for distance in cfg.circuit_distances:
        for p in cfg.circuit_ps:
            seed = (
                cfg.seed
                + 730000
                + distance * 10000
                + int(round(p * 1_000_000))
            )
            noise = {
                "after_clifford_depolarization": p,
                "before_round_data_depolarization": p,
                "before_measure_flip_probability": p,
                "after_reset_flip_probability": p,
            }
            circuit = stim.Circuit.generated(
                "surface_code:rotated_memory_z",
                distance=distance,
                rounds=distance,
                **noise,
            )
            dem = circuit.detector_error_model(decompose_errors=True)
            built = benchmark_build_interleaved(
                {
                    "sf": lambda: DetectorErrorModelDecoder(dem),
                    "pymatching": (
                        lambda: pymatching.Matching.from_detector_error_model(
                            dem
                        )
                    ),
                },
                cfg.build_repeats,
                cfg.build_warmup,
            )
            sf, sf_build = built["sf"]
            pm, pm_build = built["pymatching"]
            sf_build_ms = sf_build["median_ms"]
            pm_build_ms = pm_build["median_ms"]
            dem_stats = dict(sf.stats)

            sampler = circuit.compile_detector_sampler(seed=seed)
            dets, obs = sampler.sample(
                shots=shots, separate_observables=True
            )
            dets_u8 = np.ascontiguousarray(dets, dtype=np.uint8)
            truth = np.asarray(obs[:, 0], dtype=np.uint8)
            defect_counts = dets_u8.sum(axis=1)

            sf_out, sf_times = benchmark_decode(
                sf.decode_batch_dense, dets_u8, cfg.repeats, cfg.warmup
            )
            sf_info = dict(sf.last_info)
            pm_out, pm_times = benchmark_decode(
                pm.decode_batch, dets_u8, cfg.repeats, cfg.warmup
            )

            sf_pred = np.asarray(sf_out[:, 0], dtype=np.uint8)
            pm_pred = np.asarray(pm_out[:, 0], dtype=np.uint8)
            sf_fail_mask = sf_pred != truth
            pm_fail_mask = pm_pred != truth
            sf_failures = int(np.count_nonzero(sf_fail_mask))
            pm_failures = int(np.count_nonzero(pm_fail_mask))
            sf_only = int(np.count_nonzero(sf_fail_mask & ~pm_fail_mask))
            pm_only = int(np.count_nonzero(pm_fail_mask & ~sf_fail_mask))
            mcnemar_p = mcnemar_exact(sf_only, pm_only)
            disagree = int(np.count_nonzero(sf_pred != pm_pred))
            sf_timing = summarize_times(sf_times, shots)
            pm_timing = summarize_times(pm_times, shots)
            sf_failed_count = len(sf_info.get("failed_shots") or [])
            row = {
                "distance": distance,
                "rounds": distance,
                "p": p,
                "seed": seed,
                "shots": shots,
                "n_detectors": int(sf.n_detectors),
                "n_observables": int(sf.n_observables),
                "dem_stats": dem_stats,
                "mean_defects": float(defect_counts.mean()),
                "max_defects": int(defect_counts.max()),
                "decoders": {
                    "sf_dem_mwpm": {
                        "failures": sf_failures,
                        "ler": sf_failures / shots,
                        "wilson_95": wilson_interval(sf_failures, shots),
                        "failed_shots": sf_failed_count,
                        "engine": sf_info.get("engine"),
                        "native_decoded": sf_info.get("native_decoded"),
                        "fallback_shots": shots
                        - int(sf_info.get("native_decoded") or 0),
                        "timing": sf_timing,
                        "build_ms": sf_build_ms,
                        "build_timing": sf_build,
                    },
                    "pymatching": {
                        "failures": pm_failures,
                        "ler": pm_failures / shots,
                        "wilson_95": wilson_interval(pm_failures, shots),
                        "timing": pm_timing,
                        "build_ms": pm_build_ms,
                        "build_timing": pm_build,
                    },
                },
                "comparison": {
                    "failures_equal": sf_failures == pm_failures,
                    "discordant_sf_only": sf_only,
                    "discordant_pm_only": pm_only,
                    "mcnemar_exact_p": mcnemar_p,
                    "accuracy_status": accuracy_status(
                        sf_only, pm_only, mcnemar_p
                    ),
                    "logical_prediction_agreements": shots - disagree,
                    "logical_prediction_disagreements": disagree,
                    "throughput_ratio_sf_over_pm": sf_timing["median_ms"]
                    / pm_timing["median_ms"],
                    "throughput_status": throughput_status(
                        sf_timing["median_ms"], pm_timing["median_ms"]
                    ),
                },
            }
            rows.append(row)
            print(
                f"[circuit] d={distance} p={p:.4f} sf_fail={sf_failures} "
                f"pm_fail={pm_failures} disagree={disagree} "
                f"sf_ms={sf_timing['median_ms']:.1f} "
                f"pm_ms={pm_timing['median_ms']:.1f}",
                flush=True,
            )
            del dets, dets_u8, obs, sf_out, pm_out, sf_pred, pm_pred
            gc.collect()

    by_distance = []
    for distance in cfg.circuit_distances:
        drows = [r for r in rows if r["distance"] == distance]
        total_shots = sum(r["shots"] for r in drows)
        sf_failures = sum(
            r["decoders"]["sf_dem_mwpm"]["failures"] for r in drows
        )
        pm_failures = sum(r["decoders"]["pymatching"]["failures"] for r in drows)
        by_distance.append(
            {
                "distance": distance,
                "rounds": distance,
                "ps": [r["p"] for r in drows],
                "shots_total": total_shots,
                "sf_dem_mwpm": {
                    "failures": sf_failures,
                    "ler": sf_failures / total_shots if total_shots else 0.0,
                    "wilson_95": wilson_interval(sf_failures, total_shots),
                },
                "pymatching": {
                    "failures": pm_failures,
                    "ler": pm_failures / total_shots if total_shots else 0.0,
                    "wilson_95": wilson_interval(pm_failures, total_shots),
                },
            }
        )
    return {
        "noise_model": (
            "stim surface_code:rotated_memory_z, rounds=distance, all four "
            "circuit noise channels set to p"
        ),
        "noise_channels": noise_channels,
        "decompose_errors": True,
        "shots_per_point": shots,
        "shots_per_distance": shots * len(cfg.circuit_ps),
        "build_repeats": cfg.build_repeats,
        "build_warmup": cfg.build_warmup,
        "threshold_statement": (
            "All reported numbers are measured on the stated circuit noise "
            "model with the listed shot budget; no literature threshold value "
            "is claimed or used as evidence. Literature thresholds depend on "
            "the noise parametrization and are not comparable without matching "
            "it exactly."
        ),
        "rows": rows,
        "by_distance": by_distance,
    }


def run_erasure_benchmark(cfg) -> dict:
    """Erasure decoding on Toric L=5 vs static zero-weight PyMatching."""
    if pymatching is None:
        raise RuntimeError(
            f"PyMatching is required for the erasure scorecard: "
            f"{_PYMATCHING_IMPORT_ERROR}"
        )
    n_data, z_checks, hz, lz_support = _build_code_instance("toric", 5)
    shots = cfg.erasure_shots
    seed = cfg.seed + 740000
    p_rng = np.random.default_rng(seed)
    probs = 0.01 + 0.06 * p_rng.random(n_data)
    weights = np.log((1.0 - probs) / probs)
    rng = np.random.default_rng(seed + 1)
    errs = (
        rng.random((shots, n_data), dtype=np.float32) < probs
    ).astype(np.uint8)
    erased = [0, 7, 19, 41]
    erasure_error_probability = 0.5
    errs[:, erased] = (
        rng.random((shots, len(erased)), dtype=np.float32)
        < erasure_error_probability
    ).astype(np.uint8)
    syndromes = np.ascontiguousarray(
        apply_checks(errs, z_checks), dtype=np.uint8
    )
    logical_error = apply_logical(errs, lz_support)
    defect_counts = syndromes.sum(axis=1)
    weights_erased = weights.copy()
    weights_erased[erased] = 0.0
    lz = np.zeros(n_data, dtype=np.uint8)
    lz[lz_support] = 1

    built = benchmark_build_interleaved(
        {
            "sf": lambda: MWPMDecoder(n_data, z_checks, weights=weights),
            "pymatching_erased": (
                lambda: pymatching.Matching.from_check_matrix(
                    hz, weights=weights_erased, faults_matrix=lz.reshape(1, -1)
                )
            ),
            "pymatching_plain": (
                lambda: pymatching.Matching.from_check_matrix(
                    hz, weights=weights, faults_matrix=lz.reshape(1, -1)
                )
            ),
        },
        cfg.build_repeats,
        cfg.build_warmup,
    )
    sf, sf_build = built["sf"]
    pm_erased, pm_erased_build = built["pymatching_erased"]
    pm_plain, pm_plain_build = built["pymatching_plain"]
    sf_build_ms = sf_build["median_ms"]
    pm_erased_build_ms = pm_erased_build["median_ms"]
    pm_plain_build_ms = pm_plain_build["median_ms"]

    sf_corr_er, sf_er_times = benchmark_decode(
        lambda arr: sf.decode_batch_dense(arr, erasures=erased),
        syndromes,
        cfg.repeats,
        cfg.warmup,
    )
    sf_er_info = dict(sf.last_info)
    sf_corr_plain, sf_plain_times = benchmark_decode(
        sf.decode_batch_dense, syndromes, cfg.repeats, cfg.warmup
    )
    sf_plain_info = dict(sf.last_info)
    pm_er_out, pm_er_times = benchmark_decode(
        pm_erased.decode_batch, syndromes, cfg.repeats, cfg.warmup
    )
    pm_plain_out, pm_plain_times = benchmark_decode(
        pm_plain.decode_batch, syndromes, cfg.repeats, cfg.warmup
    )

    sf_pred_er = apply_logical(sf_corr_er, lz_support)
    sf_pred_plain = apply_logical(sf_corr_plain, lz_support)
    pm_pred_er = np.asarray(pm_er_out[:, 0], dtype=np.uint8)
    pm_pred_plain = np.asarray(pm_plain_out[:, 0], dtype=np.uint8)
    er_invalid = int(
        np.count_nonzero(
            np.any(
                apply_checks(sf_corr_er, z_checks) != syndromes, axis=1
            )
        )
    )
    plain_invalid = int(
        np.count_nonzero(
            np.any(
                apply_checks(sf_corr_plain, z_checks) != syndromes, axis=1
            )
        )
    )
    sf_er_fail = sf_pred_er != logical_error
    pm_er_fail = pm_pred_er != logical_error
    sf_plain_fail = sf_pred_plain != logical_error
    pm_plain_fail = pm_pred_plain != logical_error
    sf_er_failures = int(np.count_nonzero(sf_er_fail))
    pm_er_failures = int(np.count_nonzero(pm_er_fail))
    sf_plain_failures = int(np.count_nonzero(sf_plain_fail))
    pm_plain_failures = int(np.count_nonzero(pm_plain_fail))
    sf_only = int(np.count_nonzero(sf_er_fail & ~pm_er_fail))
    pm_only = int(np.count_nonzero(pm_er_fail & ~sf_er_fail))
    mcnemar_p = mcnemar_exact(sf_only, pm_only)
    disagree = int(np.count_nonzero(sf_pred_er != pm_pred_er))
    sf_er_timing = summarize_times(sf_er_times, shots)
    sf_plain_timing = summarize_times(sf_plain_times, shots)
    pm_er_timing = summarize_times(pm_er_times, shots)
    pm_plain_timing = summarize_times(pm_plain_times, shots)
    result = {
        "workload": (
            "ToricCode2D(size=5), heterogeneous p_q in [0.01, 0.07) on "
            f"unerased qubits; known-location erasures at qubits {erased} "
            f"({len(erased)}/{n_data} = {len(erased) / n_data:.1%}) with "
            f"maximally mixed X error P(X)={erasure_error_probability:g} on "
            "erased qubits"
        ),
        "n_data": n_data,
        "n_checks": len(z_checks),
        "shots": shots,
        "seed": seed,
        "build_repeats": cfg.build_repeats,
        "build_warmup": cfg.build_warmup,
        "erased_qubits": erased,
        "erasure_error_probability": erasure_error_probability,
        "weights": "ln((1 - p_q) / p_q)",
        "mean_defects": float(defect_counts.mean()),
        "max_defects": int(defect_counts.max()),
        "comparison_semantics": (
            "SF native weighted MWPM uses a per-call erasure list (erased "
            "qubit edges become zero-cost); PyMatching 2.4.0 exposes only "
            "static edge weights, so it is built once with zero-weight edges "
            "on the same erased qubits. Dynamic per-shot erasure lists are "
            "SF-only and not comparable against this PyMatching version. "
            "No-erasure rows are context only (same syndromes, erasure "
            "locations not used)."
        ),
        "sf_mwpm_erasure": {
            "failures": sf_er_failures,
            "ler": sf_er_failures / shots,
            "wilson_95": wilson_interval(sf_er_failures, shots),
            "syndrome_invalid": er_invalid,
            "engine": sf_er_info.get("engine"),
            "native_decoded": sf_er_info.get("native_decoded"),
            "fallback_shots": shots
            - int(sf_er_info.get("native_decoded") or 0),
            "erasures": sf_er_info.get("erasures"),
            "timing": sf_er_timing,
            "build_ms": sf_build_ms,
            "build_timing": sf_build,
        },
        "sf_mwpm_no_erasure": {
            "failures": sf_plain_failures,
            "ler": sf_plain_failures / shots,
            "wilson_95": wilson_interval(sf_plain_failures, shots),
            "syndrome_invalid": plain_invalid,
            "engine": sf_plain_info.get("engine"),
            "native_decoded": sf_plain_info.get("native_decoded"),
            "timing": sf_plain_timing,
            "build_ms": sf_build_ms,
            "build_timing": sf_build,
        },
        "pymatching_static_zero_weight": {
            "failures": pm_er_failures,
            "ler": pm_er_failures / shots,
            "wilson_95": wilson_interval(pm_er_failures, shots),
            "timing": pm_er_timing,
            "build_ms": pm_erased_build_ms,
            "build_timing": pm_erased_build,
        },
        "pymatching_no_erasure": {
            "failures": pm_plain_failures,
            "ler": pm_plain_failures / shots,
            "wilson_95": wilson_interval(pm_plain_failures, shots),
            "timing": pm_plain_timing,
            "build_ms": pm_plain_build_ms,
            "build_timing": pm_plain_build,
        },
        "comparison": {
            "failures_equal": sf_er_failures == pm_er_failures,
            "discordant_sf_only": sf_only,
            "discordant_pm_only": pm_only,
            "mcnemar_exact_p": mcnemar_p,
            "accuracy_status": accuracy_status(sf_only, pm_only, mcnemar_p),
            "logical_prediction_agreements": shots - disagree,
            "logical_prediction_disagreements": disagree,
            "throughput_ratio_sf_over_pm": sf_er_timing["median_ms"]
            / pm_er_timing["median_ms"],
            "throughput_status": throughput_status(
                sf_er_timing["median_ms"], pm_er_timing["median_ms"]
            ),
        },
    }
    print(
        f"[erasure] sf_fail={sf_er_failures} pm_fail={pm_er_failures} "
        f"disagree={disagree} sf_ms={sf_er_timing['median_ms']:.1f} "
        f"pm_ms={pm_er_timing['median_ms']:.1f} "
        f"no_erasure_sf_fail={sf_plain_failures}",
        flush=True,
    )
    return result


def run_single_shot_benchmark(cfg) -> dict:
    """Python-loop single-shot decode latency vs PyMatching."""
    if pymatching is None:
        raise RuntimeError(
            f"PyMatching is required for the single-shot scorecard: "
            f"{_PYMATCHING_IMPORT_ERROR}"
        )
    rows = []
    shots = cfg.single_shots
    p = cfg.single_p
    for distance in cfg.single_distances:
        n_data, z_checks, hz, lz_support = build_rotated_instance(distance)
        lz = np.zeros(n_data, dtype=np.uint8)
        lz[lz_support] = 1
        lz_set = set(lz_support)
        seed = cfg.seed + 750000 + distance * 1000
        rng = np.random.default_rng(seed)
        errs = (
            rng.random((shots, n_data), dtype=np.float32) < p
        ).astype(np.uint8)
        syndromes = np.ascontiguousarray(
            apply_checks(errs, z_checks), dtype=np.uint8
        )
        logical_error = apply_logical(errs, lz_support)
        defect_counts = syndromes.sum(axis=1)

        mwpm = MWPMDecoder(n_data, z_checks)
        pm = pymatching.Matching.from_check_matrix(
            hz, faults_matrix=lz.reshape(1, -1)
        )
        generic_warmup = min(cfg.warmup, shots)
        for idx in range(generic_warmup):
            mwpm.decode(syndromes[idx])
            pm.decode(syndromes[idx])

        sf_times_ms = []
        for _ in range(cfg.repeats):
            t0 = time.perf_counter()
            for idx in range(shots):
                mwpm.decode(syndromes[idx])
            sf_times_ms.append((time.perf_counter() - t0) * 1000.0)
        sf_info = dict(mwpm.last_info)
        pm_times_ms = []
        for _ in range(cfg.repeats):
            t0 = time.perf_counter()
            for idx in range(shots):
                pm.decode(syndromes[idx])
            pm_times_ms.append((time.perf_counter() - t0) * 1000.0)

        sf_pred = np.zeros(shots, dtype=np.uint8)
        for idx in range(shots):
            correction = mwpm.decode(syndromes[idx])
            parity = 0
            for q, _pauli in correction:
                if int(q) in lz_set:
                    parity ^= 1
            sf_pred[idx] = parity
        pm_pred = np.zeros(shots, dtype=np.uint8)
        for idx in range(shots):
            pm_pred[idx] = int(
                np.asarray(pm.decode(syndromes[idx])).ravel()[0]
            )

        sf_fail = sf_pred != logical_error
        pm_fail = pm_pred != logical_error
        sf_failures = int(np.count_nonzero(sf_fail))
        pm_failures = int(np.count_nonzero(pm_fail))
        sf_only = int(np.count_nonzero(sf_fail & ~pm_fail))
        pm_only = int(np.count_nonzero(pm_fail & ~sf_fail))
        mcnemar_p = mcnemar_exact(sf_only, pm_only)
        disagree = int(np.count_nonzero(sf_pred != pm_pred))
        sf_timing = summarize_times(sf_times_ms, shots)
        pm_timing = summarize_times(pm_times_ms, shots)
        row = {
            "distance": distance,
            "p": p,
            "seed": seed,
            "shots": shots,
            "n_data": n_data,
            "n_checks": len(z_checks),
            "mean_defects": float(defect_counts.mean()),
            "decoders": {
                "sf_mwpm": {
                    "failures": sf_failures,
                    "ler": sf_failures / shots,
                    "wilson_95": wilson_interval(sf_failures, shots),
                    "engine": sf_info.get("engine"),
                    "timing": sf_timing,
                },
                "pymatching": {
                    "failures": pm_failures,
                    "ler": pm_failures / shots,
                    "wilson_95": wilson_interval(pm_failures, shots),
                    "timing": pm_timing,
                },
            },
            "comparison": {
                "failures_equal": sf_failures == pm_failures,
                "discordant_sf_only": sf_only,
                "discordant_pm_only": pm_only,
                "mcnemar_exact_p": mcnemar_p,
                "accuracy_status": accuracy_status(sf_only, pm_only, mcnemar_p),
                "logical_prediction_agreements": shots - disagree,
                "logical_prediction_disagreements": disagree,
                "throughput_ratio_sf_over_pm": sf_timing["median_ms"]
                / pm_timing["median_ms"],
                "throughput_status": throughput_status(
                    sf_timing["median_ms"], pm_timing["median_ms"]
                ),
            },
        }
        rows.append(row)
        print(
            f"[single-shot] d={distance} sf_fail={sf_failures} "
            f"pm_fail={pm_failures} sf_ms={sf_timing['median_ms']:.2f} "
            f"pm_ms={pm_timing['median_ms']:.2f}",
            flush=True,
        )
        del errs, syndromes, logical_error
        gc.collect()
    return {
        "method": (
            "Python loop calling decode() once per syndrome (single-threaded, "
            "including Python call overhead; SF returns a correction list, "
            "PyMatching returns the predicted observable)."
        ),
        "rows": rows,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_environment() -> dict:
    env = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "pymatching": getattr(pymatching, "__version__", None),
        "pymatching_import_error": (
            None if pymatching is not None else str(_PYMATCHING_IMPORT_ERROR)
        ),
        "stim": getattr(stim, "__version__", None),
        "stim_import_error": None if stim is not None else str(_STIM_IMPORT_ERROR),
        "thread_env": {
            key: os.environ.get(key)
            for key in (
                "RAYON_NUM_THREADS",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
    }
    try:
        import superfermion

        env["superfermion_version"] = getattr(superfermion, "__version__", None)
    except Exception as exc:  # pragma: no cover
        env["superfermion_version"] = None
        env["superfermion_import_error"] = str(exc)
    try:
        env["superfermion_metadata_version"] = importlib.metadata.version(
            "superfermion"
        )
    except Exception:
        env["superfermion_metadata_version"] = None
    try:
        import superfermion._sf_core as sf_core

        core_path = Path(sf_core.__file__).resolve()
        env["sf_core_path"] = str(core_path)
        env["sf_core_sha256"] = _sha256(core_path)
    except Exception as exc:
        env["sf_core_path"] = None
        env["sf_core_error"] = str(exc)
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        env["git_head"] = head.stdout.strip() or None
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        lines = [line for line in status.stdout.splitlines() if line.strip()]
        env["git_dirty_entries"] = len(lines)
    except Exception as exc:
        env["git_head"] = None
        env["git_status_error"] = str(exc)
    return env


def run_head_to_head(cfg) -> dict:
    if pymatching is None:
        raise RuntimeError(
            f"PyMatching is required for the head-to-head scorecard: "
            f"{_PYMATCHING_IMPORT_ERROR}"
        )
    rows = []
    for distance in cfg.distances:
        n_data, z_checks, hz, lz_support = build_rotated_instance(distance)
        lz = np.zeros(n_data, dtype=np.uint8)
        lz[lz_support] = 1

        built = benchmark_build_interleaved(
            {
                "sf_mwpm": lambda: MWPMDecoder(n_data, z_checks),
                "sf_uf": lambda: UnionFindDecoder(n_data, z_checks),
                "pymatching": lambda: pymatching.Matching.from_check_matrix(
                    hz, faults_matrix=lz.reshape(1, -1)
                ),
            },
            cfg.build_repeats,
            cfg.build_warmup,
        )
        mwpm, mwpm_build = built["sf_mwpm"]
        uf, uf_build = built["sf_uf"]
        pm, pm_build = built["pymatching"]
        mwpm_build_ms = mwpm_build["median_ms"]
        uf_build_ms = uf_build["median_ms"]
        pm_build_ms = pm_build["median_ms"]

        for p in cfg.ps:
            seed = cfg.seed + distance * 1000 + int(round(p * 1000))
            rng = np.random.default_rng(seed)
            errs = (
                rng.random((cfg.shots, n_data), dtype=np.float32) < p
            ).astype(np.uint8)
            syndromes = np.ascontiguousarray(
                apply_checks(errs, z_checks), dtype=np.uint8
            )
            logical_error = apply_logical(errs, lz_support)
            defect_counts = syndromes.sum(axis=1)

            mwpm_corr, mwpm_times = benchmark_decode(
                mwpm.decode_batch_dense, syndromes, cfg.repeats, cfg.warmup
            )
            mwpm_info = dict(mwpm.last_info)
            uf_corr, uf_times = benchmark_decode(
                uf.decode_batch_dense, syndromes, cfg.repeats, cfg.warmup
            )
            uf_info = dict(uf.last_info)
            pm_pred, pm_times = benchmark_decode(
                pm.decode_batch, syndromes, cfg.repeats, cfg.warmup
            )

            mwpm_pred = apply_logical(mwpm_corr, lz_support)
            uf_pred = apply_logical(uf_corr, lz_support)
            pm_pred = np.asarray(pm_pred[:, 0], dtype=np.uint8)

            mwpm_invalid = int(
                np.count_nonzero(
                    np.any(apply_checks(mwpm_corr, z_checks) != syndromes, axis=1)
                )
            )
            uf_invalid = int(
                np.count_nonzero(
                    np.any(apply_checks(uf_corr, z_checks) != syndromes, axis=1)
                )
            )

            mwpm_fail_mask = mwpm_pred != logical_error
            uf_fail_mask = uf_pred != logical_error
            pm_fail_mask = pm_pred != logical_error

            mwpm_failures = int(np.count_nonzero(mwpm_fail_mask))
            uf_failures = int(np.count_nonzero(uf_fail_mask))
            pm_failures = int(np.count_nonzero(pm_fail_mask))

            mwpm_only = int(np.count_nonzero(mwpm_fail_mask & ~pm_fail_mask))
            pm_only_mwpm = int(np.count_nonzero(pm_fail_mask & ~mwpm_fail_mask))
            uf_only = int(np.count_nonzero(uf_fail_mask & ~pm_fail_mask))
            pm_only_uf = int(np.count_nonzero(pm_fail_mask & ~uf_fail_mask))
            mwpm_disagree = int(np.count_nonzero(mwpm_pred != pm_pred))
            uf_disagree = int(np.count_nonzero(uf_pred != pm_pred))

            mwpm_time = summarize_times(mwpm_times, cfg.shots)
            uf_time = summarize_times(uf_times, cfg.shots)
            pm_time = summarize_times(pm_times, cfg.shots)

            mwpm_mcnemar = mcnemar_exact(mwpm_only, pm_only_mwpm)
            uf_mcnemar = mcnemar_exact(uf_only, pm_only_uf)

            row = {
                "distance": distance,
                "p": p,
                "seed": seed,
                "shots": cfg.shots,
                "n_data": n_data,
                "n_checks": len(z_checks),
                "mean_defects": float(defect_counts.mean()),
                "max_defects": int(defect_counts.max()),
                "decoders": {
                    "sf_mwpm": {
                        "failures": mwpm_failures,
                        "ler": mwpm_failures / cfg.shots,
                        "wilson_95": wilson_interval(mwpm_failures, cfg.shots),
                        "syndrome_invalid": mwpm_invalid,
                        "engine": mwpm_info.get("engine"),
                        "native_decoded": mwpm_info.get("native_decoded"),
                        "fallback_shots": cfg.shots
                        - int(mwpm_info.get("native_decoded") or 0),
                        "mean_correction_weight": float(
                            mwpm_corr.sum(axis=1).mean()
                        ),
                        "timing": mwpm_time,
                        "build_ms": mwpm_build_ms,
                        "build_timing": mwpm_build,
                    },
                    "sf_uf": {
                        "failures": uf_failures,
                        "ler": uf_failures / cfg.shots,
                        "wilson_95": wilson_interval(uf_failures, cfg.shots),
                        "syndrome_invalid": uf_invalid,
                        "engine": uf_info.get("engine"),
                        "native_decoded": uf_info.get("native_decoded"),
                        "fallback_shots": cfg.shots
                        - int(uf_info.get("native_decoded") or 0),
                        "mean_correction_weight": float(
                            uf_corr.sum(axis=1).mean()
                        ),
                        "timing": uf_time,
                        "build_ms": uf_build_ms,
                        "build_timing": uf_build,
                    },
                    "pymatching": {
                        "failures": pm_failures,
                        "ler": pm_failures / cfg.shots,
                        "wilson_95": wilson_interval(pm_failures, cfg.shots),
                        "timing": pm_time,
                        "build_ms": pm_build_ms,
                        "build_timing": pm_build,
                    },
                },
                "comparison": {
                    "sf_mwpm_vs_pymatching": {
                        "failures_equal": mwpm_failures == pm_failures,
                        "discordant_sf_only": mwpm_only,
                        "discordant_pm_only": pm_only_mwpm,
                        "mcnemar_exact_p": mwpm_mcnemar,
                        "accuracy_status": accuracy_status(
                            mwpm_only, pm_only_mwpm, mwpm_mcnemar
                        ),
                        "logical_prediction_agreements": cfg.shots
                        - mwpm_disagree,
                        "logical_prediction_disagreements": mwpm_disagree,
                        "throughput_ratio_sf_over_pm": (
                            mwpm_time["median_ms"] / pm_time["median_ms"]
                        ),
                        "throughput_status": throughput_status(
                            mwpm_time["median_ms"], pm_time["median_ms"]
                        ),
                    },
                    "sf_uf_vs_pymatching": {
                        "failures_equal": uf_failures == pm_failures,
                        "discordant_sf_only": uf_only,
                        "discordant_pm_only": pm_only_uf,
                        "mcnemar_exact_p": uf_mcnemar,
                        "accuracy_status": accuracy_status(
                            uf_only, pm_only_uf, uf_mcnemar
                        ),
                        "logical_prediction_agreements": cfg.shots - uf_disagree,
                        "logical_prediction_disagreements": uf_disagree,
                        "throughput_ratio_sf_over_pm": (
                            uf_time["median_ms"] / pm_time["median_ms"]
                        ),
                        "throughput_status": throughput_status(
                            uf_time["median_ms"], pm_time["median_ms"]
                        ),
                    },
                },
            }
            rows.append(row)
            print(
                f"[head-to-head] d={distance:2d} p={p:.2f} "
                f"sf_mwpm_fail={mwpm_failures} pm_fail={pm_failures} "
                f"uf_fail={uf_failures} "
                f"mwpm_ms={mwpm_time['median_ms']:.3f} "
                f"pm_ms={pm_time['median_ms']:.3f} "
                f"uf_ms={uf_time['median_ms']:.3f}",
                flush=True,
            )
            del errs, syndromes, logical_error, mwpm_corr, uf_corr, pm_pred
            gc.collect()
    return {"rows": rows}


def _peak_tracemalloc(fn, arg) -> int:
    tracemalloc.start()
    tracemalloc.reset_peak()
    out = fn(arg)
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del out
    return int(peak)


def run_batch_benchmark(cfg) -> dict:
    code = ToricCode2D(size=5)
    _x_checks, z_checks = code.stabilizers()
    n_data = code.n_data
    shots = cfg.batch_shots
    rng = np.random.default_rng(cfg.seed + 900001)
    errs = (
        rng.random((shots, n_data), dtype=np.float32) < 0.05
    ).astype(np.uint8)
    syndromes = np.ascontiguousarray(
        apply_checks(errs, z_checks), dtype=np.uint8
    )
    legacy_input = [row.tolist() for row in syndromes]
    decoder = MWPMDecoder(n_data, z_checks)

    warm = min(64, shots)
    decoder.decode_batch_dense(syndromes[:warm])
    decoder.decode_batch(legacy_input[:warm])

    dense_out = None
    dense_times = []
    for _ in range(cfg.repeats):
        t0 = time.perf_counter()
        dense_out = decoder.decode_batch_dense(syndromes)
        dense_times.append((time.perf_counter() - t0) * 1000.0)
    dense_info = dict(decoder.last_info)

    legacy_out = None
    legacy_times = []
    for _ in range(cfg.repeats):
        t0 = time.perf_counter()
        legacy_out = decoder.decode_batch(legacy_input)
        legacy_times.append((time.perf_counter() - t0) * 1000.0)
    legacy_info = dict(decoder.last_info)

    legacy_mask = np.zeros((shots, n_data), dtype=np.uint8)
    for i, correction in enumerate(legacy_out):
        for q, _pauli in correction:
            legacy_mask[i, int(q)] ^= 1
    identical = bool(np.array_equal(legacy_mask, dense_out))

    dense_peak = _peak_tracemalloc(decoder.decode_batch_dense, syndromes)
    legacy_peak = _peak_tracemalloc(decoder.decode_batch, legacy_input)

    dense_time = summarize_times(dense_times, shots)
    legacy_time = summarize_times(legacy_times, shots)
    speedup = legacy_time["median_ms"] / dense_time["median_ms"]
    target = 3.0
    return {
        "workload": "ToricCode2D(size=5), code-capacity p=0.05, 10^4 syndromes",
        "n_data": n_data,
        "n_checks": len(z_checks),
        "shots": shots,
        "seed": cfg.seed + 900001,
        "identical_corrections": identical,
        "dense_api": {
            "timing": dense_time,
            "engine": dense_info.get("engine"),
            "native_decoded": dense_info.get("native_decoded"),
            "fallback_shots": shots - int(dense_info.get("native_decoded") or 0),
            "tracemalloc_peak_bytes": dense_peak,
            "output_bytes": int(dense_out.nbytes),
        },
        "legacy_list_api": {
            "timing": legacy_time,
            "engine": legacy_info.get("engine"),
            "native_decoded": legacy_info.get("native_decoded"),
            "fallback_shots": shots - int(legacy_info.get("native_decoded") or 0),
            "tracemalloc_peak_bytes": legacy_peak,
        },
        "speedup_legacy_over_dense": speedup,
        "target_speedup": target,
        "target_status": "win" if speedup >= target else "loss",
    }


def _os_memory_snapshot() -> dict:
    """Return current/peak process working set from the OS where available."""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_ProcessMemoryCounters),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
            ok = psapi.GetProcessMemoryInfo(
                kernel32.GetCurrentProcess(),
                ctypes.byref(counters),
                counters.cb,
            )
            if not ok:
                raise OSError(ctypes.get_last_error())
            return {
                "working_set_bytes": int(counters.WorkingSetSize),
                "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
                "memory_source": "windows-psapi-GetProcessMemoryInfo",
            }
        except Exception as exc:
            return {
                "working_set_bytes": None,
                "peak_working_set_bytes": None,
                "memory_source": f"windows-psapi-error: {exc}",
            }
    if sys.platform.startswith("linux"):
        try:
            status = {}
            with open("/proc/self/status", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith(("VmRSS:", "VmHWM:")):
                        key, _, rest = line.partition(":")
                        status[key] = int(rest.strip().split()[0]) * 1024
            if "VmRSS" in status and "VmHWM" in status:
                return {
                    "working_set_bytes": status["VmRSS"],
                    "peak_working_set_bytes": status["VmHWM"],
                    "memory_source": "linux-proc-self-status-vmrss-vmhwm",
                }
        except Exception:
            pass
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        scale = 1 if sys.platform == "darwin" else 1024
        max_rss = int(usage.ru_maxrss) * scale
        return {
            "working_set_bytes": max_rss,
            "peak_working_set_bytes": max_rss,
            "memory_source": "posix-getrusage-ru_maxrss-peak-only",
        }
    except Exception as exc:
        return {
            "working_set_bytes": None,
            "peak_working_set_bytes": None,
            "memory_source": f"unavailable: {exc}",
        }


def _worker_memory_kind(kind: str, shots: int, seed: int) -> dict:
    code = ToricCode2D(size=5)
    _x_checks, z_checks = code.stabilizers()
    n_data = code.n_data
    rng = np.random.default_rng(seed + 900001)
    errs = (
        rng.random((shots, n_data), dtype=np.float32) < 0.05
    ).astype(np.uint8)
    syndromes = np.ascontiguousarray(
        apply_checks(errs, z_checks), dtype=np.uint8
    )
    if kind == "legacy":
        decode_input = [row.tolist() for row in syndromes]
    else:
        decode_input = syndromes
    decoder = MWPMDecoder(n_data, z_checks)
    gc.collect()
    before = _os_memory_snapshot()
    tracemalloc.start()
    tracemalloc.reset_peak()
    t0 = time.perf_counter()
    if kind == "legacy":
        out = decoder.decode_batch(decode_input)
    else:
        out = decoder.decode_batch_dense(decode_input)
    decode_ms = (time.perf_counter() - t0) * 1000.0
    _current, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    after = _os_memory_snapshot()
    info = dict(decoder.last_info)
    output_bytes = int(out.nbytes) if kind == "dense" else None
    ws_before = before.get("working_set_bytes")
    ws_after = after.get("working_set_bytes")
    pk_before = before.get("peak_working_set_bytes")
    pk_after = after.get("peak_working_set_bytes")
    incremental_peak = None
    if pk_after is not None and ws_before is not None:
        incremental_peak = max(0, int(pk_after) - int(ws_before))
    incremental_ws = None
    if ws_after is not None and ws_before is not None:
        incremental_ws = max(0, int(ws_after) - int(ws_before))
    return {
        "kind": kind,
        "shots": shots,
        "seed": seed + 900001,
        "n_data": n_data,
        "n_checks": len(z_checks),
        "decode_ms": decode_ms,
        "before": before,
        "after": after,
        "working_set_before_bytes": ws_before,
        "peak_before_bytes": pk_before,
        "working_set_after_bytes": ws_after,
        "peak_after_bytes": pk_after,
        "incremental_peak_bytes": incremental_peak,
        "incremental_working_set_bytes": incremental_ws,
        "tracemalloc_peak_bytes": int(py_peak),
        "output_bytes": output_bytes,
        "engine": info.get("engine"),
        "native_decoded": info.get("native_decoded"),
        "fallback_shots": shots - int(info.get("native_decoded") or 0),
        "memory_source": after.get("memory_source"),
    }


def _worker_thread_scaling(shots: int, repeats: int, seed: int) -> dict:
    workloads = []
    code = ToricCode2D(size=5)
    _x_checks, z_checks = code.stabilizers()
    n_data = code.n_data
    rng = np.random.default_rng(seed + 900001)
    errs = (
        rng.random((shots, n_data), dtype=np.float32) < 0.05
    ).astype(np.uint8)
    syndromes = np.ascontiguousarray(
        apply_checks(errs, z_checks), dtype=np.uint8
    )
    decoder = MWPMDecoder(n_data, z_checks)
    decoder.decode_batch_dense(syndromes[: min(64, shots)])
    times_ms = []
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = decoder.decode_batch_dense(syndromes)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    info = dict(decoder.last_info)
    workloads.append(
        {
            "workload": "toric_l5_code_capacity_dense",
            "shots": shots,
            "repeats": repeats,
            "timing": summarize_times(times_ms, shots),
            "engine": info.get("engine"),
            "native_decoded": info.get("native_decoded"),
            "batch_size": info.get("batch_size"),
            "output_bytes": int(out.nbytes),
        }
    )
    del out, syndromes, errs

    noise = {
        "after_clifford_depolarization": 0.001,
        "before_round_data_depolarization": 0.001,
        "before_measure_flip_probability": 0.001,
        "after_reset_flip_probability": 0.001,
    }
    for distance in (5, 7):
        circuit = stim.Circuit.generated(
            "surface_code:rotated_memory_z",
            distance=distance,
            rounds=distance,
            **noise,
        )
        dem = circuit.detector_error_model(decompose_errors=True)
        dem_decoder = DetectorErrorModelDecoder(dem)
        dets, _obs = circuit.compile_detector_sampler(
            seed=seed + 730001 + distance
        ).sample(shots=shots, separate_observables=True)
        dets_u8 = np.ascontiguousarray(dets, dtype=np.uint8)
        dem_decoder.decode_batch_dense(dets_u8[: min(64, shots)])
        times_ms = []
        out = None
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = dem_decoder.decode_batch_dense(dets_u8)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        info = dict(dem_decoder.last_info)
        workloads.append(
            {
                "workload": f"circuit_dem_d{distance}_p001_dense",
                "shots": shots,
                "repeats": repeats,
                "timing": summarize_times(times_ms, shots),
                "engine": info.get("engine"),
                "native_decoded": info.get("native_decoded"),
                "batch_size": info.get("batch_size"),
                "n_detectors": int(dem_decoder.n_detectors),
                "n_edges": int(dem_decoder.num_edges),
                "output_bytes": int(out.nbytes),
            }
        )
        del out, dets, dets_u8
    return {
        "rayon_num_threads_env": os.environ.get("RAYON_NUM_THREADS"),
        "shots": shots,
        "repeats": repeats,
        "cpu_count": os.cpu_count(),
        "workloads": workloads,
    }


def _run_worker_subprocess(
    worker_args: list[str],
    env_extra: dict | None = None,
    timeout: float = 900.0,
) -> dict:
    env = dict(os.environ)
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        env[key] = "1"
    env["RAYON_NUM_THREADS"] = "1"
    if env_extra:
        env.update({str(k): str(v) for k, v in env_extra.items()})
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        str(Path(__file__).resolve()),
        *worker_args,
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"scorecard worker failed (exit {proc.returncode}): {cmd}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    payload = None
    for line in proc.stdout.splitlines():
        if line.startswith("WORKER_JSON:"):
            payload = json.loads(line[len("WORKER_JSON:") :])
    if payload is None:
        raise RuntimeError(
            f"scorecard worker produced no JSON: {cmd}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return payload


def run_memory_high_water(cfg) -> dict:
    dense = _run_worker_subprocess(
        [
            "--worker",
            "memory",
            "--worker-kind",
            "dense",
            "--worker-shots",
            str(cfg.batch_shots),
            "--seed",
            str(cfg.seed),
        ],
        env_extra={"RAYON_NUM_THREADS": "1"},
    )
    legacy = _run_worker_subprocess(
        [
            "--worker",
            "memory",
            "--worker-kind",
            "legacy",
            "--worker-shots",
            str(cfg.batch_shots),
            "--seed",
            str(cfg.seed),
        ],
        env_extra={"RAYON_NUM_THREADS": "1"},
    )
    dense_peak = dense.get("peak_after_bytes")
    legacy_peak = legacy.get("peak_after_bytes")
    dense_inc = dense.get("incremental_peak_bytes")
    legacy_inc = legacy.get("incremental_peak_bytes")
    if dense_peak is not None and legacy_peak is not None and legacy_peak > 0:
        peak_ratio = dense_peak / legacy_peak
        status = throughput_status(dense_peak, legacy_peak)
    else:
        peak_ratio = None
        status = "not_comparable"
    return {
        "workload": (
            "ToricCode2D(size=5), code-capacity p=0.05, "
            f"{cfg.batch_shots} syndromes; fresh subprocess per path"
        ),
        "memory_source": dense.get("memory_source"),
        "note": (
            "OS peak working set includes Python plus Rust/native allocator "
            "buffers; tracemalloc covers the Python heap only. Baseline is "
            "taken after inputs are constructed and before the decode call."
        ),
        "dense_api": dense,
        "legacy_list_api": legacy,
        "comparison": {
            "peak_after_ratio_dense_over_legacy": peak_ratio,
            "incremental_peak_dense_bytes": dense_inc,
            "incremental_peak_legacy_bytes": legacy_inc,
            "status": status,
        },
    }


def run_thread_scaling(cfg) -> dict:
    threads = sorted(set(int(t) for t in cfg.threads))
    if not threads:
        raise ValueError("at least one thread count is required")
    if 1 not in threads:
        threads = sorted(set([1, *threads]))
    raw: dict[int, dict] = {}
    for t in threads:
        data = _run_worker_subprocess(
            [
                "--worker",
                "thread_scaling",
                "--worker-shots",
                str(cfg.thread_shots),
                "--worker-repeats",
                str(cfg.thread_repeats),
                "--seed",
                str(cfg.seed),
            ],
            env_extra={
                "RAYON_NUM_THREADS": str(t),
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
        )
        raw[t] = data
        medians = ", ".join(
            f"{w['workload']}={w['timing']['median_ms']:.1f}ms"
            for w in data["workloads"]
        )
        print(f"[threads] t={t}: {medians}", flush=True)
    reference = raw[threads[0]]["workloads"]
    combined = []
    for idx, workload in enumerate(reference):
        entry = {
            "workload": workload["workload"],
            "shots": workload["shots"],
            "n_detectors": workload.get("n_detectors"),
            "n_edges": workload.get("n_edges"),
            "by_threads": {},
            "speedup_vs_single_thread": {},
        }
        for t in threads:
            tw = raw[t]["workloads"][idx]
            entry["by_threads"][str(t)] = {
                "timing": tw["timing"],
                "engine": tw.get("engine"),
                "native_decoded": tw.get("native_decoded"),
                "batch_size": tw.get("batch_size"),
                "rayon_num_threads_env": raw[t].get("rayon_num_threads_env"),
            }
        base_ms = raw[1]["workloads"][idx]["timing"]["median_ms"]
        for t in threads:
            med = raw[t]["workloads"][idx]["timing"]["median_ms"]
            entry["speedup_vs_single_thread"][str(t)] = (
                base_ms / med if med > 0 else None
            )
        combined.append(entry)
    return {
        "threads_tested": threads,
        "cpu_count": os.cpu_count(),
        "shots_per_workload": cfg.thread_shots,
        "repeats": cfg.thread_repeats,
        "note": (
            "Each thread count runs in a fresh subprocess so RAYON_NUM_THREADS "
            "is set before the Rayon global thread pool initializes. Other "
            "BLAS/OpenMP pools stay pinned to 1 thread. Speedups are relative "
            "to the 1-thread median of the same workload and run."
        ),
        "workloads": combined,
    }


def run_worker(args) -> int:
    if args.worker == "memory":
        payload = _worker_memory_kind(
            args.worker_kind, args.worker_shots, args.seed
        )
    elif args.worker == "thread_scaling":
        payload = _worker_thread_scaling(
            args.worker_shots, args.worker_repeats, args.seed
        )
    else:
        raise ValueError(f"unknown worker mode: {args.worker!r}")
    print("WORKER_JSON:" + json.dumps(payload), flush=True)
    return 0


def build_status_matrix(
    h2h: dict,
    batch: dict,
    weighted: dict | None = None,
    circuit: dict | None = None,
    erasure: dict | None = None,
    single_shot: dict | None = None,
    threads: dict | None = None,
    memory: dict | None = None,
) -> list[dict]:
    rows = h2h["rows"]
    n_points = len(rows)
    total_shots = sum(r["shots"] for r in rows)
    mwpm_equal = sum(
        1
        for r in rows
        if r["comparison"]["sf_mwpm_vs_pymatching"]["failures_equal"]
    )
    mwpm_disagree = sum(
        r["comparison"]["sf_mwpm_vs_pymatching"][
            "logical_prediction_disagreements"
        ]
        for r in rows
    )
    ratios = [
        r["comparison"]["sf_mwpm_vs_pymatching"]["throughput_ratio_sf_over_pm"]
        for r in rows
    ]
    mwpm_tp = [
        r["comparison"]["sf_mwpm_vs_pymatching"]["throughput_status"]
        for r in rows
    ]
    mwpm_tp_losses = sum(1 for status in mwpm_tp if status == "loss")
    mwpm_acc = [
        r["comparison"]["sf_mwpm_vs_pymatching"]["accuracy_status"] for r in rows
    ]
    if all(status == "parity" for status in mwpm_acc):
        mwpm_acc_status = "parity"
    elif mwpm_acc.count("win") > mwpm_acc.count("loss"):
        mwpm_acc_status = "win"
    else:
        mwpm_acc_status = "loss"
    if mwpm_tp_losses == n_points:
        mwpm_tp_status = "loss"
    elif mwpm_tp_losses > 0:
        mwpm_tp_status = "loss"
    else:
        mwpm_tp_status = "parity"

    uf_acc = [
        r["comparison"]["sf_uf_vs_pymatching"]["accuracy_status"] for r in rows
    ]
    if all(status == "parity" for status in uf_acc):
        uf_acc_status = "parity"
    elif uf_acc.count("win") > uf_acc.count("loss"):
        uf_acc_status = "win"
    else:
        uf_acc_status = "loss"
    uf_ratios = [
        r["comparison"]["sf_uf_vs_pymatching"]["throughput_ratio_sf_over_pm"]
        for r in rows
    ]
    uf_tp_status = (
        "loss"
        if any(
            r["comparison"]["sf_uf_vs_pymatching"]["throughput_status"]
            == "loss"
            for r in rows
        )
        else "parity"
    )

    status_rows = [
        {
            "claim": (
                "Code-capacity logical error rate vs PyMatching "
                f"({n_points} rotated-surface points, {total_shots} shots/decoder)"
            ),
            "status": mwpm_acc_status,
            "notes": (
                f"Failure counts equal on {mwpm_equal}/{n_points} points; "
                f"logical predictions disagree on {mwpm_disagree}/{total_shots} shots."
            ),
        },
        {
            "claim": (
                "Code-capacity decode throughput vs PyMatching "
                f"(same {n_points} points, dense uint8 batch, single thread)"
            ),
            "status": mwpm_tp_status,
            "notes": (
                f"SF/PyMatching median-time ratio range {min(ratios):.2f}x-"
                f"{max(ratios):.2f}x; statuses win={mwpm_tp.count('win')}, "
                f"parity={mwpm_tp.count('parity')}, "
                f"loss={mwpm_tp_losses}/{n_points}."
            ),
        },
        {
            "claim": "Union-Find accuracy vs PyMatching (same points)",
            "status": uf_acc_status,
            "notes": (
                f"UF accuracy statuses: win={uf_acc.count('win')}, "
                f"parity={uf_acc.count('parity')}, loss={uf_acc.count('loss')}."
            ),
        },
        {
            "claim": "Union-Find throughput vs PyMatching (same points)",
            "status": uf_tp_status,
            "notes": (
                f"UF/PyMatching median-time ratio range {min(uf_ratios):.2f}x-"
                f"{max(uf_ratios):.2f}x."
            ),
        },
        {
            "claim": (
                "Dense uint8 batch API vs legacy list batch path "
                "(ToricCode2D(5), 10^4 syndromes)"
            ),
            "status": batch["target_status"],
            "notes": (
                f"Speedup {batch['speedup_legacy_over_dense']:.2f}x "
                f"(target >= {batch['target_speedup']:.0f}x); bit-identical="
                f"{batch['identical_corrections']}; tracemalloc peak "
                f"{batch['dense_api']['tracemalloc_peak_bytes']} B dense vs "
                f"{batch['legacy_list_api']['tracemalloc_peak_bytes']} B legacy."
            ),
        },
    ]

    if weighted is not None:
        wrows = weighted["rows"]
        n_w = len(wrows)
        w_shots = sum(r["shots"] for r in wrows)
        w_equal = sum(
            1 for r in wrows if r["comparison"]["failures_equal"]
        )
        w_disagree = sum(
            r["comparison"]["logical_prediction_disagreements"]
            for r in wrows
        )
        w_acc = [r["comparison"]["accuracy_status"] for r in wrows]
        w_tp = [r["comparison"]["throughput_status"] for r in wrows]
        w_ratios = [
            r["comparison"]["throughput_ratio_sf_over_pm"] for r in wrows
        ]
        status_rows.append(
            {
                "claim": (
                    "Weighted matching accuracy vs weighted PyMatching "
                    f"({n_w} code/distance points, {w_shots} shots/decoder)"
                ),
                "status": _aggregate_status(w_acc),
                "notes": (
                    "Probability-derived weights ln((1-p)/p); failure counts "
                    f"equal on {w_equal}/{n_w} points; logical predictions "
                    f"disagree on {w_disagree}/{w_shots} shots; statuses "
                    f"win={w_acc.count('win')}, "
                    f"parity={w_acc.count('parity')}, "
                    f"loss={w_acc.count('loss')}."
                ),
            }
        )
        status_rows.append(
            {
                "claim": (
                    "Weighted matching decode throughput vs weighted PyMatching "
                    f"(same {n_w} points, single thread)"
                ),
                "status": _aggregate_status(w_tp),
                "notes": (
                    f"SF/PyMatching median-time ratio range "
                    f"{min(w_ratios):.2f}x-{max(w_ratios):.2f}x; statuses "
                    f"win={w_tp.count('win')}, "
                    f"parity={w_tp.count('parity')}, "
                    f"loss={w_tp.count('loss')}/{n_w}."
                ),
            }
        )
    else:
        status_rows.append(
            {
                "claim": "Weighted edges / probability-derived weights vs PyMatching",
                "status": "not_comparable",
                "notes": "Weighted scorecard section not run.",
            }
        )

    if circuit is not None:
        crows = circuit["rows"]
        n_c = len(crows)
        c_shots = sum(r["shots"] for r in crows)
        c_equal = sum(
            1 for r in crows if r["comparison"]["failures_equal"]
        )
        c_disagree = sum(
            r["comparison"]["logical_prediction_disagreements"]
            for r in crows
        )
        c_acc = [r["comparison"]["accuracy_status"] for r in crows]
        c_tp = [r["comparison"]["throughput_status"] for r in crows]
        c_ratios = [
            r["comparison"]["throughput_ratio_sf_over_pm"] for r in crows
        ]
        build_ratios = [
            r["decoders"]["sf_dem_mwpm"]["build_ms"]
            / r["decoders"]["pymatching"]["build_ms"]
            for r in crows
            if r["decoders"]["pymatching"]["build_ms"] > 0
        ]
        build_note = (
            f" SF/PM interleaved-build-time ratio {min(build_ratios):.2f}x-"
            f"{max(build_ratios):.2f}x."
            if build_ratios
            else ""
        )
        status_rows.append(
            {
                "claim": (
                    "Circuit-level Stim DEM accuracy vs PyMatching "
                    f"({n_c} (d,p) points; {circuit['shots_per_distance']} "
                    "shots per distance/decoder)"
                ),
                "status": _aggregate_status(c_acc),
                "notes": (
                    "Identical detector samples and DEM; failure counts equal "
                    f"on {c_equal}/{n_c} points; logical predictions disagree "
                    f"on {c_disagree}/{c_shots} shots; statuses "
                    f"win={c_acc.count('win')}, "
                    f"parity={c_acc.count('parity')}, "
                    f"loss={c_acc.count('loss')}. Measured curves only; no "
                    "literature threshold claimed."
                ),
            }
        )
        status_rows.append(
            {
                "claim": (
                    "Circuit-level Stim DEM decode throughput vs PyMatching "
                    f"(same {n_c} points, single thread)"
                ),
                "status": _aggregate_status(c_tp),
                "notes": (
                    f"SF/PyMatching median-time ratio range "
                    f"{min(c_ratios):.2f}x-{max(c_ratios):.2f}x; statuses "
                    f"win={c_tp.count('win')}, "
                    f"parity={c_tp.count('parity')}, "
                    f"loss={c_tp.count('loss')}/{n_c}.{build_note}"
                ),
            }
        )
    else:
        status_rows.append(
            {
                "claim": (
                    "Circuit-level / spacetime decoding with Stim detector "
                    "error models"
                ),
                "status": "not_comparable",
                "notes": "Circuit-level scorecard section not run.",
            }
        )

    if erasure is not None:
        comp = erasure["comparison"]
        status_rows.append(
            {
                "claim": (
                    "Erasure decoding accuracy vs static zero-weight "
                    f"PyMatching ({erasure['shots']} shots, "
                    "ToricCode2D(5), 4 erased qubits)"
                ),
                "status": comp["accuracy_status"],
                "notes": (
                    "SF per-call erasure list vs static zero-weight "
                    "PyMatching on identical erased qubits; erased qubits "
                    "carry maximally mixed X error P(X)=0.5; failure counts "
                    f"equal={comp['failures_equal']}; logical predictions "
                    f"disagree on "
                    f"{comp['logical_prediction_disagreements']}/"
                    f"{erasure['shots']} shots; McNemar p="
                    f"{comp['mcnemar_exact_p']:.3g}. Dynamic per-shot erasure "
                    "lists are SF-only (PyMatching 2.4.0 exposes static "
                    "weights only; not comparable)."
                ),
            }
        )
        status_rows.append(
            {
                "claim": (
                    "Erasure decoding throughput vs static zero-weight "
                    "PyMatching (same shots, single thread)"
                ),
                "status": comp["throughput_status"],
                "notes": (
                    "SF/PyMatching median-time ratio "
                    f"{comp['throughput_ratio_sf_over_pm']:.2f}x; SF "
                    f"no-erasure median "
                    f"{erasure['sf_mwpm_no_erasure']['timing']['median_ms']:.3f} "
                    "ms vs SF erasure median "
                    f"{erasure['sf_mwpm_erasure']['timing']['median_ms']:.3f} "
                    "ms (per-shot shortest-path recomputation)."
                ),
            }
        )
    else:
        status_rows.append(
            {
                "claim": "Erasure / soft-information decoding",
                "status": "not_comparable",
                "notes": "Erasure scorecard section not run.",
            }
        )

    if single_shot is not None:
        srows = single_shot["rows"]
        n_s = len(srows)
        s_shots = sum(r["shots"] for r in srows)
        s_equal = sum(
            1 for r in srows if r["comparison"]["failures_equal"]
        )
        s_disagree = sum(
            r["comparison"]["logical_prediction_disagreements"]
            for r in srows
        )
        s_acc = [r["comparison"]["accuracy_status"] for r in srows]
        s_tp = [r["comparison"]["throughput_status"] for r in srows]
        s_ratios = [
            r["comparison"]["throughput_ratio_sf_over_pm"] for r in srows
        ]
        status_rows.append(
            {
                "claim": (
                    "Single-shot Python-loop accuracy vs PyMatching "
                    f"(rotated d=3,5,7, {s_shots} shots total)"
                ),
                "status": _aggregate_status(s_acc),
                "notes": (
                    f"Single decode() calls; failure counts equal on "
                    f"{s_equal}/{n_s} distances; logical predictions disagree "
                    f"on {s_disagree}/{s_shots} shots."
                ),
            }
        )
        status_rows.append(
            {
                "claim": (
                    "Single-shot Python-loop decode latency vs PyMatching "
                    "(same shots, single thread)"
                ),
                "status": _aggregate_status(s_tp),
                "notes": (
                    "Per-call Python loop including Python call overhead; "
                    f"SF/PyMatching median latency ratio "
                    f"{min(s_ratios):.2f}x-{max(s_ratios):.2f}x; statuses "
                    f"win={s_tp.count('win')}, "
                    f"parity={s_tp.count('parity')}, "
                    f"loss={s_tp.count('loss')}/{n_s}."
                ),
            }
        )

    if threads is not None:
        tested = threads["threads_tested"]
        max_t = max(tested)
        ws = threads["workloads"]
        speedups = [
            w["speedup_vs_single_thread"][str(max_t)]
            for w in ws
            if w["speedup_vs_single_thread"].get(str(max_t)) is not None
        ]
        if len(tested) < 2 or not speedups:
            t_status = "not_comparable"
            t_notes = "Only one thread count measured."
        else:
            best = max(speedups)
            if best >= 1.5:
                t_status = "win"
            elif best >= 1.1:
                t_status = "parity"
            else:
                t_status = "loss"
            detail = ", ".join(
                f"{w['workload']}="
                f"{w['speedup_vs_single_thread'][str(max_t)]:.2f}x"
                for w in ws
                if w["speedup_vs_single_thread"].get(str(max_t)) is not None
            )
            t_notes = (
                "Fresh subprocess per thread count (RAYON_NUM_THREADS set "
                f"before pool init); speedup at {max_t} threads vs 1 thread: "
                f"{detail} (best {best:.2f}x, efficiency "
                f"{best / max_t:.2f}x on {threads['cpu_count']} logical CPUs; "
                "sublinear scaling). PyMatching 2.4.0 decode_batch exposes no "
                "thread-count control in this harness."
            )
        status_rows.append(
            {
                "claim": (
                    "Rayon multi-threaded dense batch decoding scaling "
                    f"({tested} threads, T-A5)"
                ),
                "status": t_status,
                "notes": t_notes,
            }
        )

    if memory is not None:
        dense_peak = memory["dense_api"].get("peak_after_bytes")
        legacy_peak = memory["legacy_list_api"].get("peak_after_bytes")
        mcomp = memory["comparison"]
        ratio = mcomp.get("peak_after_ratio_dense_over_legacy")
        ratio_text = f"{ratio:.2f}x" if ratio is not None else "n/a"
        status_rows.append(
            {
                "claim": (
                    "Full memory high-water incl. Rust buffers: dense uint8 "
                    "vs legacy list path (T-A5)"
                ),
                "status": mcomp.get("status", "not_comparable"),
                "notes": (
                    f"OS peak working set {dense_peak} B dense vs "
                    f"{legacy_peak} B legacy (ratio {ratio_text}); "
                    "incremental peak "
                    f"{mcomp.get('incremental_peak_dense_bytes')} B vs "
                    f"{mcomp.get('incremental_peak_legacy_bytes')} B; "
                    "tracemalloc Python-heap peak "
                    f"{memory['dense_api'].get('tracemalloc_peak_bytes')} B "
                    f"vs "
                    f"{memory['legacy_list_api'].get('tracemalloc_peak_bytes')} "
                    f"B; source {memory.get('memory_source')}."
                ),
            }
        )
    return status_rows


def _fmt_ci(ler: float, ci: list[float]) -> str:
    return f"{ler:.3e} [{ci[0]:.3e}, {ci[1]:.3e}]"


def _render_weighted_section(weighted: dict) -> list[str]:
    rows = weighted["rows"]
    lines = ["## Weighted matching (T-A1)", ""]
    lines.append(f"Noise model: {weighted['noise_model']}.")
    lines.append("")
    lines.append(
        "| code | d/L | shots | mean defects | weights min-max | "
        "SF failures | SF LER [95% CI] | PM failures | PM LER [95% CI] | "
        "disagreements | McNemar p | SF ms | PM ms | SF/PM | status |"
    )
    lines.append(
        "| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | --- | "
        "---: | ---: | ---: | ---: | ---: | --- |"
    )
    total_shots = 0
    native_decoded = 0
    total_invalid = 0
    total_fallback = 0
    sf_builds = []
    pm_builds = []
    for row in rows:
        sf = row["decoders"]["sf_mwpm_weighted"]
        pm = row["decoders"]["pymatching_weighted"]
        comp = row["comparison"]
        total_shots += row["shots"]
        native_decoded += int(sf.get("native_decoded") or 0)
        total_invalid += sf["syndrome_invalid"]
        total_fallback += sf["fallback_shots"]
        sf_builds.append(sf["build_ms"])
        pm_builds.append(pm["build_ms"])
        lines.append(
            f"| {row['code']} | {row['distance']} | {row['shots']} | "
            f"{row['mean_defects']:.2f} | "
            f"{row['weights_min']:.2f}-{row['weights_max']:.2f} | "
            f"{sf['failures']} | "
            f"{_fmt_ci(sf['ler'], sf['wilson_95'])} | "
            f"{pm['failures']} | "
            f"{_fmt_ci(pm['ler'], pm['wilson_95'])} | "
            f"{comp['logical_prediction_disagreements']} | "
            f"{comp['mcnemar_exact_p']:.3g} | "
            f"{sf['timing']['median_ms']:.3f} | "
            f"{pm['timing']['median_ms']:.3f} | "
            f"{comp['throughput_ratio_sf_over_pm']:.2f}x | "
            f"`{comp['throughput_status']}` |"
        )
    lines.append("")
    lines.append(
        f"- SF weighted native decoded {native_decoded}/{total_shots} "
        f"shots; syndrome invalid {total_invalid}; fallback shots "
        f"{total_fallback}."
    )
    lines.append(
        f"- Build times (medians of {weighted.get('build_repeats', 9)} "
        "interleaved fresh builds after "
        f"{weighted.get('build_warmup', 1)} warm-up): SF "
        f"{min(sf_builds):.2f}-{max(sf_builds):.2f} ms, PyMatching "
        f"{min(pm_builds):.2f}-{max(pm_builds):.2f} ms."
    )
    lines.append(
        "- Accuracy status: `"
        f"{_aggregate_status([r['comparison']['accuracy_status'] for r in rows])}`; "
        "throughput status: `"
        f"{_aggregate_status([r['comparison']['throughput_status'] for r in rows])}`."
    )
    lines.append("")
    return lines


def _render_circuit_section(circuit: dict) -> list[str]:
    rows = circuit["rows"]
    lines = ["## Circuit-level Stim DEM decoding (T-A3)", ""]
    lines.append(f"- **Noise model:** {circuit['noise_model']}.")
    lines.append(
        "- **Decoder setup:** `decompose_errors="
        f"{circuit['decompose_errors']}`; SF = `DetectorErrorModelDecoder`, "
        "PyMatching = `Matching.from_detector_error_model` on the same DEM; "
        "identical detector samples from `circuit.compile_detector_sampler`."
    )
    n_ps = len(circuit["by_distance"][0]["ps"]) if circuit["by_distance"] else 0
    lines.append(
        f"- **Scale:** {circuit['shots_per_point']} shots per `(d, p)` point "
        f"x {n_ps} p values = {circuit['shots_per_distance']} shots per "
        "distance per decoder."
    )
    lines.append(f"- **Threshold statement:** {circuit['threshold_statement']}")
    lines.append("")
    lines.append(
        "| d | rounds | p | shots | detectors/edges | mean defects | "
        "SF failures | SF LER [95% CI] | PM failures | PM LER [95% CI] | "
        "disagreements | McNemar p | SF ms | PM ms | SF/PM | status |"
    )
    lines.append(
        "| ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | "
        "--- | ---: | ---: | ---: | ---: | ---: | --- |"
    )
    for row in rows:
        sf = row["decoders"]["sf_dem_mwpm"]
        pm = row["decoders"]["pymatching"]
        comp = row["comparison"]
        lines.append(
            f"| {row['distance']} | {row['rounds']} | {row['p']:.4f} | "
            f"{row['shots']} | {row['n_detectors']}/"
            f"{row['dem_stats']['edges']} | {row['mean_defects']:.2f} | "
            f"{sf['failures']} | "
            f"{_fmt_ci(sf['ler'], sf['wilson_95'])} | "
            f"{pm['failures']} | "
            f"{_fmt_ci(pm['ler'], pm['wilson_95'])} | "
            f"{comp['logical_prediction_disagreements']} | "
            f"{comp['mcnemar_exact_p']:.3g} | "
            f"{sf['timing']['median_ms']:.1f} | "
            f"{pm['timing']['median_ms']:.1f} | "
            f"{comp['throughput_ratio_sf_over_pm']:.2f}x | "
            f"`{comp['throughput_status']}` |"
        )
    lines.append("")
    lines.append("Aggregated per distance:")
    lines.append("")
    lines.append(
        "| d | rounds | total shots | SF failures | SF aggregate LER [95% CI] "
        "| PM failures | PM aggregate LER [95% CI] |"
    )
    lines.append("| ---: | ---: | ---: | ---: | --- | ---: | --- |")
    for entry in circuit["by_distance"]:
        sf = entry["sf_dem_mwpm"]
        pm = entry["pymatching"]
        lines.append(
            f"| {entry['distance']} | {entry['rounds']} | "
            f"{entry['shots_total']} | {sf['failures']} | "
            f"{_fmt_ci(sf['ler'], sf['wilson_95'])} | {pm['failures']} | "
            f"{_fmt_ci(pm['ler'], pm['wilson_95'])} |"
        )
    lines.append("")
    dem_sizes = sorted(
        {(r["distance"], r["n_detectors"], r["dem_stats"]["edges"]) for r in rows}
    )
    lines.append(
        "- DEM sizes (d: detectors/edges): "
        + ", ".join(f"d={d}: {nd}/{ne}" for d, nd, ne in dem_sizes)
        + "."
    )
    sf_builds = [r["decoders"]["sf_dem_mwpm"]["build_ms"] for r in rows]
    pm_builds = [r["decoders"]["pymatching"]["build_ms"] for r in rows]
    build_ratios = [
        r["decoders"]["sf_dem_mwpm"]["build_ms"]
        / r["decoders"]["pymatching"]["build_ms"]
        for r in rows
        if r["decoders"]["pymatching"]["build_ms"] > 0
    ]
    lines.append(
        f"- Build times (medians of {circuit.get('build_repeats', 9)} "
        "interleaved fresh builds after "
        f"{circuit.get('build_warmup', 1)} warm-up): SF "
        f"{min(sf_builds):.1f}-{max(sf_builds):.1f} ms vs "
        f"PyMatching {min(pm_builds):.1f}-{max(pm_builds):.1f} ms"
        + (
            f" (SF/PM build ratio {min(build_ratios):.1f}x-"
            f"{max(build_ratios):.1f}x)."
            if build_ratios
            else "."
        )
    )
    lines.append(
        "- SF DEM native decoded "
        f"{sum(int(r['decoders']['sf_dem_mwpm'].get('native_decoded') or 0) for r in rows)}"
        "/"
        f"{sum(r['shots'] for r in rows)} shots; failed shots "
        f"{sum(r['decoders']['sf_dem_mwpm']['failed_shots'] for r in rows)}."
    )
    lines.append("")
    return lines


def _render_erasure_section(erasure: dict) -> list[str]:
    lines = ["## Erasure decoding (T-A6)", ""]
    lines.append(
        f"- **Workload:** {erasure['workload']}; weights "
        f"`{erasure['weights']}`; shots {erasure['shots']}."
    )
    lines.append(f"- **Semantics:** {erasure['comparison_semantics']}")
    lines.append("")
    lines.append(
        f"- Build timings are medians of {erasure.get('build_repeats', 9)} "
        "interleaved fresh builds after "
        f"{erasure.get('build_warmup', 1)} warm-up."
    )
    lines.append("")
    lines.append(
        "| decoder | failures | LER [95% CI] | median ms | min-max ms | "
        "build ms (median) |"
    )
    lines.append("| --- | ---: | --- | ---: | --- | ---: |")
    entries = [
        ("SF MWPM + erasures", erasure["sf_mwpm_erasure"]),
        (
            "PyMatching static zero-weight",
            erasure["pymatching_static_zero_weight"],
        ),
        ("SF MWPM no erasure (context)", erasure["sf_mwpm_no_erasure"]),
        ("PyMatching no erasure (context)", erasure["pymatching_no_erasure"]),
    ]
    for name, entry in entries:
        timing = entry["timing"]
        lines.append(
            f"| {name} | {entry['failures']} | "
            f"{_fmt_ci(entry['ler'], entry['wilson_95'])} | "
            f"{timing['median_ms']:.3f} | {timing['min_ms']:.3f}-"
            f"{timing['max_ms']:.3f} | {entry['build_ms']:.3f} |"
        )
    comp = erasure["comparison"]
    lines.append("")
    lines.append(
        f"- Erasure comparison: failures equal "
        f"**{comp['failures_equal']}**, logical prediction disagreements "
        f"{comp['logical_prediction_disagreements']}/{erasure['shots']}, "
        f"discordant SF/PM {comp['discordant_sf_only']}/"
        f"{comp['discordant_pm_only']}, McNemar p "
        f"{comp['mcnemar_exact_p']:.3g}, accuracy status "
        f"`{comp['accuracy_status']}`."
    )
    lines.append(
        f"- Erasure throughput: SF/PyMatching median-time ratio "
        f"**{comp['throughput_ratio_sf_over_pm']:.2f}x** "
        f"(`{comp['throughput_status']}`)."
    )
    sf_er = erasure["sf_mwpm_erasure"]
    lines.append(
        f"- SF erasure engine `{sf_er['engine']}`, native decoded "
        f"{sf_er['native_decoded']}/{erasure['shots']}, erasure entries "
        f"field `{sf_er['erasures']}` (shots x erased qubits = "
        f"{erasure['shots'] * len(erasure['erased_qubits'])}), syndrome "
        f"invalid {sf_er['syndrome_invalid']}."
    )
    lines.append("")
    return lines


def _render_single_shot_section(single: dict) -> list[str]:
    rows = single["rows"]
    lines = ["## Single-shot Python-loop latency (T-A7)", "", single["method"], ""]
    lines.append(
        "| d | p | shots | mean defects | SF failures | PM failures | "
        "disagreements | SF us/shot | PM us/shot | SF/PM | status |"
    )
    lines.append(
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | --- |"
    )
    for row in rows:
        sf = row["decoders"]["sf_mwpm"]
        pm = row["decoders"]["pymatching"]
        comp = row["comparison"]
        lines.append(
            f"| {row['distance']} | {row['p']:.2f} | {row['shots']} | "
            f"{row['mean_defects']:.2f} | {sf['failures']} | "
            f"{pm['failures']} | "
            f"{comp['logical_prediction_disagreements']} | "
            f"{sf['timing']['us_per_shot']:.2f} | "
            f"{pm['timing']['us_per_shot']:.2f} | "
            f"{comp['throughput_ratio_sf_over_pm']:.2f}x | "
            f"`{comp['throughput_status']}` |"
        )
    lines.append("")
    return lines


def _render_thread_section(threads: dict) -> list[str]:
    tested = threads["threads_tested"]
    lines = ["## Multi-threaded Rayon batch scaling (T-A5)", ""]
    lines.append(
        f"- {threads['note']} Logical CPUs: {threads['cpu_count']}; "
        f"shots per workload: {threads['shots_per_workload']}; repeats: "
        f"{threads['repeats']}."
    )
    lines.append("")
    lines.append(
        "| workload | threads | median ms | min-max ms | us/shot | "
        "speedup vs 1 thread | engine | native decoded |"
    )
    lines.append("| --- | ---: | ---: | --- | ---: | ---: | --- | ---: |")
    for workload in threads["workloads"]:
        for t in tested:
            entry = workload["by_threads"][str(t)]
            timing = entry["timing"]
            speed = workload["speedup_vs_single_thread"].get(str(t))
            speed_text = f"{speed:.2f}x" if speed is not None else "n/a"
            lines.append(
                f"| {workload['workload']} | {t} | "
                f"{timing['median_ms']:.2f} | {timing['min_ms']:.2f}-"
                f"{timing['max_ms']:.2f} | {timing['us_per_shot']:.2f} | "
                f"{speed_text} | {entry.get('engine')} | "
                f"{entry.get('native_decoded')} |"
            )
    lines.append("")
    return lines


def _render_memory_section(memory: dict) -> list[str]:
    dense = memory["dense_api"]
    legacy = memory["legacy_list_api"]
    comp = memory["comparison"]
    lines = ["## Full memory high-water including Rust buffers (T-A5)", ""]
    lines.append(f"- **Workload:** {memory['workload']}.")
    lines.append(
        f"- **Measurement:** {memory['note']} Source: "
        f"`{memory.get('memory_source')}`."
    )
    lines.append("")
    lines.append("| Metric | Dense uint8 API | Legacy list API |")
    lines.append("| --- | ---: | ---: |")
    rows = [
        ("decode ms", dense.get("decode_ms"), legacy.get("decode_ms"), "{:.3f}"),
        (
            "working set before (B)",
            dense.get("working_set_before_bytes"),
            legacy.get("working_set_before_bytes"),
            "{}",
        ),
        (
            "OS peak before (B)",
            dense.get("peak_before_bytes"),
            legacy.get("peak_before_bytes"),
            "{}",
        ),
        (
            "working set after (B)",
            dense.get("working_set_after_bytes"),
            legacy.get("working_set_after_bytes"),
            "{}",
        ),
        (
            "OS peak after (B)",
            dense.get("peak_after_bytes"),
            legacy.get("peak_after_bytes"),
            "{}",
        ),
        (
            "incremental peak (B)",
            dense.get("incremental_peak_bytes"),
            legacy.get("incremental_peak_bytes"),
            "{}",
        ),
        (
            "tracemalloc Python-heap peak (B)",
            dense.get("tracemalloc_peak_bytes"),
            legacy.get("tracemalloc_peak_bytes"),
            "{}",
        ),
        (
            "output bytes",
            dense.get("output_bytes"),
            legacy.get("output_bytes"),
            "{}",
        ),
    ]
    for label, dv, lv, fmt in rows:
        dtext = "n/a" if dv is None else fmt.format(dv)
        ltext = "n/a" if lv is None else fmt.format(lv)
        lines.append(f"| {label} | {dtext} | {ltext} |")
    lines.append(
        f"| engine | {dense.get('engine')} | {legacy.get('engine')} |"
    )
    lines.append(
        f"| native decoded / fallback | {dense.get('native_decoded')}/"
        f"{dense.get('fallback_shots')} | {legacy.get('native_decoded')}/"
        f"{legacy.get('fallback_shots')} |"
    )
    lines.append("")
    ratio = comp.get("peak_after_ratio_dense_over_legacy")
    ratio_text = f"{ratio:.2f}x" if ratio is not None else "n/a"
    lines.append(
        f"- OS peak-after ratio dense/legacy: **{ratio_text}**, status "
        f"`{comp.get('status')}`."
    )
    lines.append("")
    return lines


def _render_new_sections(payload: dict) -> list[str]:
    lines: list[str] = []
    if payload.get("weighted_head_to_head"):
        lines.extend(
            _render_weighted_section(payload["weighted_head_to_head"])
        )
    if payload.get("circuit_level"):
        lines.extend(_render_circuit_section(payload["circuit_level"]))
    if payload.get("erasure"):
        lines.extend(_render_erasure_section(payload["erasure"]))
    if payload.get("single_shot"):
        lines.extend(_render_single_shot_section(payload["single_shot"]))
    if payload.get("multithread_scaling"):
        lines.extend(_render_thread_section(payload["multithread_scaling"]))
    if payload.get("memory_high_water"):
        lines.extend(_render_memory_section(payload["memory_high_water"]))
    return lines


def _render_competitor_wins(payload: dict) -> list[str]:
    lines = ["## Competitor wins (measured)", ""]
    wins: list[str] = []
    h2h = payload.get("head_to_head")
    if h2h:
        rows = h2h["rows"]
        n = len(rows)
        mwpm_losses = [
            r
            for r in rows
            if r["comparison"]["sf_mwpm_vs_pymatching"][
                "throughput_status"
            ]
            == "loss"
        ]
        if mwpm_losses:
            ratios = [
                r["comparison"]["sf_mwpm_vs_pymatching"][
                    "throughput_ratio_sf_over_pm"
                ]
                for r in mwpm_losses
            ]
            wins.append(
                f"PyMatching is faster than SF MWPM on "
                f"{len(mwpm_losses)}/{n} code-capacity points (SF/PM "
                f"median-time ratio {min(ratios):.2f}x-{max(ratios):.2f}x)."
            )
        mwpm_acc_losses = [
            r
            for r in rows
            if r["comparison"]["sf_mwpm_vs_pymatching"][
                "accuracy_status"
            ]
            == "loss"
        ]
        if mwpm_acc_losses:
            wins.append(
                f"PyMatching has lower LER than SF MWPM on "
                f"{len(mwpm_acc_losses)}/{n} code-capacity points."
            )
        uf_acc_losses = [
            r
            for r in rows
            if r["comparison"]["sf_uf_vs_pymatching"]["accuracy_status"]
            == "loss"
        ]
        if uf_acc_losses:
            wins.append(
                f"PyMatching has lower LER than SF Union-Find on "
                f"{len(uf_acc_losses)}/{n} code-capacity points."
            )
        uf_tp_losses = [
            r
            for r in rows
            if r["comparison"]["sf_uf_vs_pymatching"]["throughput_status"]
            == "loss"
        ]
        if uf_tp_losses:
            ratios = [
                r["comparison"]["sf_uf_vs_pymatching"][
                    "throughput_ratio_sf_over_pm"
                ]
                for r in uf_tp_losses
            ]
            wins.append(
                f"PyMatching is faster than SF Union-Find on "
                f"{len(uf_tp_losses)}/{n} code-capacity points (ratio "
                f"{min(ratios):.2f}x-{max(ratios):.2f}x)."
            )
    weighted = payload.get("weighted_head_to_head")
    if weighted:
        rows = weighted["rows"]
        labels = [
            f"{r['code']} d/L={r['distance']}"
            for r in rows
            if r["comparison"]["throughput_status"] == "loss"
        ]
        if labels:
            wins.append(
                f"PyMatching weighted decode is faster than SF weighted "
                f"MWPM on {len(labels)}/{len(rows)} points: "
                f"{', '.join(labels)}."
            )
        acc_labels = [
            f"{r['code']} d/L={r['distance']}"
            for r in rows
            if r["comparison"]["accuracy_status"] == "loss"
        ]
        if acc_labels:
            wins.append(
                f"PyMatching weighted LER is lower on {len(acc_labels)}/"
                f"{len(rows)} points: {', '.join(acc_labels)}."
            )
        build_losses = [
            r
            for r in rows
            if r["decoders"]["sf_mwpm_weighted"]["build_ms"]
            > r["decoders"]["pymatching_weighted"]["build_ms"]
        ]
        if build_losses:
            ratios = [
                r["decoders"]["sf_mwpm_weighted"]["build_ms"]
                / r["decoders"]["pymatching_weighted"]["build_ms"]
                for r in build_losses
                if r["decoders"]["pymatching_weighted"]["build_ms"] > 0
            ]
            if ratios:
                wins.append(
                    f"PyMatching builds the weighted matching graph faster "
                    f"than SF weighted MWPM on {len(build_losses)}/{len(rows)} "
                    f"points (SF/PM build ratio {min(ratios):.2f}x-"
                    f"{max(ratios):.2f}x)."
                )
    circuit = payload.get("circuit_level")
    if circuit:
        rows = circuit["rows"]
        labels = [
            f"d={r['distance']},p={r['p']:.4f}"
            for r in rows
            if r["comparison"]["throughput_status"] == "loss"
        ]
        if labels:
            wins.append(
                f"PyMatching circuit-level decode is faster than SF DEM "
                f"MWPM on {len(labels)}/{len(rows)} points: "
                f"{', '.join(labels)}."
            )
        acc_labels = [
            f"d={r['distance']},p={r['p']:.4f}"
            for r in rows
            if r["comparison"]["accuracy_status"] == "loss"
        ]
        if acc_labels:
            wins.append(
                f"PyMatching circuit-level LER is lower on "
                f"{len(acc_labels)}/{len(rows)} points: "
                f"{', '.join(acc_labels)}."
            )
        build_losses = [
            r
            for r in rows
            if r["decoders"]["sf_dem_mwpm"]["build_ms"]
            > r["decoders"]["pymatching"]["build_ms"]
        ]
        if build_losses:
            ratios = [
                r["decoders"]["sf_dem_mwpm"]["build_ms"]
                / r["decoders"]["pymatching"]["build_ms"]
                for r in build_losses
                if r["decoders"]["pymatching"]["build_ms"] > 0
            ]
            if ratios:
                wins.append(
                    f"PyMatching builds the circuit-level matching graph "
                    f"faster than SF DEM on {len(build_losses)}/{len(rows)} "
                    f"points (SF/PM build ratio {min(ratios):.1f}x-"
                    f"{max(ratios):.1f}x)."
                )
    erasure = payload.get("erasure")
    if erasure and erasure["comparison"]["throughput_status"] == "loss":
        wins.append(
            f"PyMatching static zero-weight decode is "
            f"{erasure['comparison']['throughput_ratio_sf_over_pm']:.2f}x "
            f"faster than SF erasure decoding (Toric L=5, "
            f"{erasure['shots']} shots); the SF erasure path recomputes "
            "per-shot shortest paths."
        )
    single = payload.get("single_shot")
    if single:
        labels = [
            f"d={r['distance']}"
            for r in single["rows"]
            if r["comparison"]["throughput_status"] == "loss"
        ]
        if labels:
            wins.append(
                f"PyMatching single-shot Python-loop latency is lower than "
                f"SF on {len(labels)}/{len(single['rows'])} distances: "
                f"{', '.join(labels)}."
            )
        acc_labels = [
            f"d={r['distance']}"
            for r in single["rows"]
            if r["comparison"]["accuracy_status"] == "loss"
        ]
        if acc_labels:
            wins.append(
                f"PyMatching single-shot LER is lower on "
                f"{len(acc_labels)}/{len(single['rows'])} distances: "
                f"{', '.join(acc_labels)}."
            )
    if wins:
        for item in wins:
            lines.append(f"- {item}")
    else:
        lines.append("- None measured in this round.")
    lines.append("")
    return lines


def render_report(payload: dict) -> str:
    env = payload["environment"]
    cfg = payload["config"]
    h2h = payload["head_to_head"]
    rows = h2h["rows"]
    batch = payload["batch_dense_vs_legacy"]
    status_rows = payload["status_matrix"]
    lines = []
    lines.append("# Superfermion QEC Decoder Scorecard")
    lines.append("")
    lines.append(f"Generated: `{env['timestamp_utc']}`")
    lines.append("")
    lines.append(
        "This report is generated by `benchmarks/qec_scorecard/"
        "run_qec_scorecard.py`; the machine-readable source is "
        "`benchmarks/qec_scorecard/results.json`."
    )
    lines.append("")
    lines.append("## Scope and methodology")
    lines.append("")
    lines.append(
        "- **Code:** rotated surface code `[[d*d, 1, d]]`, odd "
        f"`d` in {cfg['distances']}."
    )
    lines.append(
        "- **Noise model:** code-capacity i.i.d. X errors with probability "
        f"`p` in {cfg['ps']}; Z-stabilizer syndrome; logical observable is "
        "`z_logicals[0]` (top row)."
    )
    lines.append(
        "- **Reference:** PyMatching "
        f"`{env.get('pymatching')}` built from the same binary `H_Z` and "
        "faults matrix, fed the identical `uint8` syndrome batch."
    )
    lines.append(
        "- **Scale:** "
        f"{cfg['shots']} shots per `(d, p)` point, `{cfg['repeats']}` timed "
        f"decode repeats per decoder (warm-up {cfg['warmup']} shots); "
        "decode-only wall-clock `time.perf_counter`, single-threaded "
        "(Rayon/OpenMP/BLAS pinned to 1)."
    )
    lines.append(
        "- **Metrics:** logical failures, LER with 95% Wilson CI, paired "
        "discordant outcomes with exact McNemar p-value, and per-shot median "
        "latency. `win`/`parity`/`loss` for throughput compares median times "
        "(parity = within +/-10%)."
    )
    lines.append(
        "- **Build latency:** median of "
        f"{cfg.get('build_repeats', 9)} interleaved fresh constructions "
        f"after {cfg.get('build_warmup', 1)} warm-up (round-robin order "
        "rotated each repeat; constructor-only wall-clock)."
    )
    lines.append(
        "- **Output shapes:** PyMatching `decode_batch` returns predicted "
        "logical flips via the faults matrix (shape `(shots, 1)`), while "
        "`decode_batch_dense` returns the full correction matrix (shape "
        "`(shots, n_data)`); each timing includes the library's own boundary "
        "marshalling of its returned object."
    )
    lines.append("")
    lines.append("## Environment")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("| --- | --- |")
    for key in (
        "timestamp_utc",
        "python",
        "platform",
        "machine",
        "processor",
        "cpu_count",
        "numpy",
        "pymatching",
        "stim",
        "superfermion_version",
        "superfermion_metadata_version",
        "git_head",
        "git_dirty_entries",
        "sf_core_path",
        "sf_core_sha256",
    ):
        lines.append(f"| {key} | {env.get(key)} |")
    lines.append(
        "| thread_env | "
        + ", ".join(f"{k}={v}" for k, v in env["thread_env"].items())
        + " |"
    )
    lines.append("")

    lines.append("## Scorecard summary")
    lines.append("")
    lines.append("| Claim / workload | Status | Notes |")
    lines.append("| --- | --- | --- |")
    for row in status_rows:
        lines.append(
            f"| {row['claim']} | `{row['status']}` | {row['notes']} |"
        )
    lines.append("")

    lines.append("## Head-to-head: accuracy (SF native MWPM vs PyMatching)")
    lines.append("")
    lines.append(
        "| d | p | shots | mean defects | SF failures | SF LER [95% CI] | "
        "PM failures | PM LER [95% CI] | pred disagreements | McNemar p | "
        "status |"
    )
    lines.append(
        "| ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | --- |"
    )
    for row in rows:
        sf = row["decoders"]["sf_mwpm"]
        pm = row["decoders"]["pymatching"]
        comp = row["comparison"]["sf_mwpm_vs_pymatching"]
        lines.append(
            f"| {row['distance']} | {row['p']:.2f} | {row['shots']} | "
            f"{row['mean_defects']:.2f} | {sf['failures']} | "
            f"{_fmt_ci(sf['ler'], sf['wilson_95'])} | {pm['failures']} | "
            f"{_fmt_ci(pm['ler'], pm['wilson_95'])} | "
            f"{comp['logical_prediction_disagreements']} | "
            f"{comp['mcnemar_exact_p']:.3g} | `{comp['accuracy_status']}` |"
        )
    lines.append("")

    lines.append("## Head-to-head: accuracy (SF Union-Find vs PyMatching)")
    lines.append("")
    lines.append(
        "| d | p | UF failures | UF LER [95% CI] | PM failures | "
        "discordant UF/PM-only | McNemar p | status |"
    )
    lines.append("| ---: | ---: | ---: | --- | ---: | --- | ---: | --- |")
    for row in rows:
        uf = row["decoders"]["sf_uf"]
        pm = row["decoders"]["pymatching"]
        comp = row["comparison"]["sf_uf_vs_pymatching"]
        lines.append(
            f"| {row['distance']} | {row['p']:.2f} | {uf['failures']} | "
            f"{_fmt_ci(uf['ler'], uf['wilson_95'])} | {pm['failures']} | "
            f"{comp['discordant_sf_only']}/{comp['discordant_pm_only']} | "
            f"{comp['mcnemar_exact_p']:.3g} | `{comp['accuracy_status']}` |"
        )
    lines.append("")

    lines.append("## Head-to-head: decode throughput")
    lines.append("")
    lines.append(
        "| d | p | SF MWPM ms (min-max) | PM ms (min-max) | SF/PM | status | "
        "UF ms (min-max) | UF/PM | SF native/fallback | syndrome invalid |"
    )
    lines.append(
        "| ---: | ---: | --- | --- | ---: | --- | --- | ---: | --- | ---: |"
    )
    for row in rows:
        sf = row["decoders"]["sf_mwpm"]
        uf = row["decoders"]["sf_uf"]
        pm = row["decoders"]["pymatching"]
        comp = row["comparison"]["sf_mwpm_vs_pymatching"]
        uf_comp = row["comparison"]["sf_uf_vs_pymatching"]
        sf_t = sf["timing"]
        uf_t = uf["timing"]
        pm_t = pm["timing"]
        lines.append(
            f"| {row['distance']} | {row['p']:.2f} | "
            f"{sf_t['median_ms']:.3f} ({sf_t['min_ms']:.3f}-"
            f"{sf_t['max_ms']:.3f}) | {pm_t['median_ms']:.3f} "
            f"({pm_t['min_ms']:.3f}-{pm_t['max_ms']:.3f}) | "
            f"{comp['throughput_ratio_sf_over_pm']:.2f}x | "
            f"`{comp['throughput_status']}` | "
            f"{uf_t['median_ms']:.3f} ({uf_t['min_ms']:.3f}-"
            f"{uf_t['max_ms']:.3f}) | "
            f"{uf_comp['throughput_ratio_sf_over_pm']:.2f}x | "
            f"{sf['native_decoded']}/{sf['fallback_shots']} | "
            f"{sf['syndrome_invalid']} |"
        )
    lines.append("")

    lines.append("## Batch API: dense uint8 vs legacy list path")
    lines.append("")
    lines.append(f"Workload: {batch['workload']}")
    lines.append("")
    lines.append("| Metric | Dense API | Legacy list API |")
    lines.append("| --- | --- | --- |")
    dense = batch["dense_api"]
    legacy = batch["legacy_list_api"]
    lines.append(
        f"| median ms (min-max) | {dense['timing']['median_ms']:.3f} "
        f"({dense['timing']['min_ms']:.3f}-{dense['timing']['max_ms']:.3f}) | "
        f"{legacy['timing']['median_ms']:.3f} ({legacy['timing']['min_ms']:.3f}-"
        f"{legacy['timing']['max_ms']:.3f}) |"
    )
    lines.append(
        f"| us per shot | {dense['timing']['us_per_shot']:.2f} | "
        f"{legacy['timing']['us_per_shot']:.2f} |"
    )
    lines.append(
        f"| engine | {dense['engine']} | {legacy['engine']} |"
    )
    lines.append(
        f"| native decoded / fallback | {dense['native_decoded']}/"
        f"{dense['fallback_shots']} | {legacy['native_decoded']}/"
        f"{legacy['fallback_shots']} |"
    )
    lines.append(
        f"| tracemalloc peak bytes (Python heap) | "
        f"{dense['tracemalloc_peak_bytes']} | "
        f"{legacy['tracemalloc_peak_bytes']} |"
    )
    lines.append(
        f"| output bytes | {dense['output_bytes']} | n/a (list of tuples) |"
    )
    lines.append("")
    lines.append(
        f"- Speedup (legacy/dense): **{batch['speedup_legacy_over_dense']:.2f}x** "
        f"(target >= {batch['target_speedup']:.0f}x -> "
        f"`{batch['target_status']}`)."
    )
    lines.append(
        f"- Bit-identical corrections vs legacy path: "
        f"**{batch['identical_corrections']}**."
    )
    lines.append(
        "- `tracemalloc` measures Python-heap allocations during the call; "
        "Rust-side allocator buffers are not included."
    )
    lines.append("")

    lines.extend(_render_new_sections(payload))
    lines.extend(_render_competitor_wins(payload))

    lines.append("## Not measured / known gaps")
    lines.append("")
    for gap in payload.get("not_measured", []):
        lines.append(f"- {gap}.")
    lines.append(
        "- Toric `L = 3` weight-2 failures (18 patterns) remain the inherent "
        "minimum-weight ambiguity verified in `tests/domain/"
        "test_qec_native_decoders.py`; not a benchmark discrepancy."
    )
    lines.append("")

    lines.append("## Reproduce")
    lines.append("")
    lines.append("```")
    lines.append("python benchmarks/qec_scorecard/run_qec_scorecard.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=20_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=256)
    parser.add_argument("--build-repeats", type=int, default=9)
    parser.add_argument("--build-warmup", type=int, default=1)
    parser.add_argument("--batch-shots", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument(
        "--distances", type=str, default="3,5,7,9,11,13"
    )
    parser.add_argument(
        "--ps", type=str, default="0.02,0.04,0.06,0.08,0.10"
    )
    parser.add_argument("--weighted-shots", type=int, default=20_000)
    parser.add_argument(
        "--weighted-workloads",
        type=str,
        default="rotated:3,rotated:5,rotated:7,toric:3,toric:5,toric:7",
    )
    parser.add_argument("--circuit-shots", type=int, default=20_000)
    parser.add_argument("--circuit-distances", type=str, default="3,5,7")
    parser.add_argument(
        "--circuit-ps", type=str, default="0.002,0.003,0.004,0.005,0.006"
    )
    parser.add_argument("--erasure-shots", type=int, default=20_000)
    parser.add_argument("--single-shots", type=int, default=2_000)
    parser.add_argument("--single-distances", type=str, default="3,5,7")
    parser.add_argument("--single-p", type=float, default=0.05)
    parser.add_argument("--thread-shots", type=int, default=10_000)
    parser.add_argument("--thread-repeats", type=int, default=5)
    parser.add_argument("--threads", type=str, default="1,4,8")
    parser.add_argument("--out-dir", type=Path, default=HERE)
    parser.add_argument(
        "--worker",
        choices=["memory", "thread_scaling"],
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--worker-kind",
        choices=["dense", "legacy"],
        default="dense",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--worker-shots", type=int, default=10_000, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--worker-repeats", type=int, default=5, help=argparse.SUPPRESS
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.worker:
        return run_worker(args)
    cfg = argparse.Namespace(
        shots=args.shots,
        repeats=args.repeats,
        warmup=args.warmup,
        build_repeats=args.build_repeats,
        build_warmup=args.build_warmup,
        batch_shots=args.batch_shots,
        seed=args.seed,
        distances=[int(x) for x in args.distances.split(",") if x.strip()],
        ps=[float(x) for x in args.ps.split(",") if x.strip()],
        weighted_shots=args.weighted_shots,
        weighted_workloads=_parse_code_workloads(args.weighted_workloads),
        circuit_shots=args.circuit_shots,
        circuit_distances=[
            int(x) for x in args.circuit_distances.split(",") if x.strip()
        ],
        circuit_ps=[
            float(x) for x in args.circuit_ps.split(",") if x.strip()
        ],
        erasure_shots=args.erasure_shots,
        single_shots=args.single_shots,
        single_distances=[
            int(x) for x in args.single_distances.split(",") if x.strip()
        ],
        single_p=args.single_p,
        thread_shots=args.thread_shots,
        thread_repeats=args.thread_repeats,
        threads=sorted(
            set(int(x) for x in args.threads.split(",") if x.strip())
        ),
        out_dir=args.out_dir,
    )
    environment = collect_environment()
    print(f"[env] {environment}", flush=True)
    head_to_head = run_head_to_head(cfg)
    batch = run_batch_benchmark(cfg)
    print(f"[batch] {batch}", flush=True)
    weighted = run_weighted_head_to_head(cfg)
    print(f"[weighted] rows={len(weighted['rows'])}", flush=True)
    circuit = run_circuit_level(cfg)
    print(f"[circuit] rows={len(circuit['rows'])}", flush=True)
    erasure = run_erasure_benchmark(cfg)
    print("[erasure] done", flush=True)
    single_shot = run_single_shot_benchmark(cfg)
    print("[single-shot] done", flush=True)
    threads = run_thread_scaling(cfg)
    print("[threads] done", flush=True)
    memory = run_memory_high_water(cfg)
    print("[memory] done", flush=True)
    status_matrix = build_status_matrix(
        head_to_head,
        batch,
        weighted=weighted,
        circuit=circuit,
        erasure=erasure,
        single_shot=single_shot,
        threads=threads,
        memory=memory,
    )
    payload = {
        "environment": environment,
        "config": {
            "shots": cfg.shots,
            "repeats": cfg.repeats,
            "warmup": cfg.warmup,
            "build_repeats": cfg.build_repeats,
            "build_warmup": cfg.build_warmup,
            "batch_shots": cfg.batch_shots,
            "seed": cfg.seed,
            "distances": cfg.distances,
            "ps": cfg.ps,
            "weighted_shots": cfg.weighted_shots,
            "weighted_workloads": [
                f"{family}:{distance}"
                for family, distance in cfg.weighted_workloads
            ],
            "circuit_shots": cfg.circuit_shots,
            "circuit_distances": cfg.circuit_distances,
            "circuit_ps": cfg.circuit_ps,
            "erasure_shots": cfg.erasure_shots,
            "single_shots": cfg.single_shots,
            "single_distances": cfg.single_distances,
            "single_p": cfg.single_p,
            "thread_shots": cfg.thread_shots,
            "thread_repeats": cfg.thread_repeats,
            "threads": cfg.threads,
        },
        "head_to_head": head_to_head,
        "batch_dense_vs_legacy": batch,
        "weighted_head_to_head": weighted,
        "circuit_level": circuit,
        "erasure": erasure,
        "single_shot": single_shot,
        "multithread_scaling": threads,
        "memory_high_water": memory,
        "status_matrix": status_matrix,
        "not_measured": [
            (
                "circuit-level threshold crossing / literature threshold "
                "comparison (only measured curves on the stated noise model "
                "are reported; no threshold value is asserted)"
            ),
            (
                "non-Windows OS memory high-water measurement (this run uses "
                "Windows PROCESS_MEMORY_COUNTERS via psapi)"
            ),
            (
                "dynamic per-shot erasure decoding in PyMatching (2.4.0 "
                "exposes static edge weights only; per-shot erasure lists are "
                "SF-only)"
            ),
            (
                "independent ILP/belief-propagation reference decoders for "
                "weighted, erasure and circuit-level workloads"
            ),
            (
                "Rayon multi-thread scaling of the Python-loop single-shot "
                "path and of the erasure path (only dense batch paths are "
                "scaled in the multithread section)"
            ),
            (
                "even-distance rotated patches (T-A4) are verified in tests "
                "but not included in scorecard workloads"
            ),
            (
                "d >= 7 brute-force distance verification (only d = 3, 5; "
                "d = 7 is measured on the constructed patch, not a formal "
                "distance proof)"
            ),
        ],
    }
    out_dir = cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    report_path = out_dir / "report.md"
    results_path.write_text(
        json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8"
    )
    report_path.write_text(render_report(payload), encoding="utf-8")
    print(f"[wrote] {results_path}", flush=True)
    print(f"[wrote] {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
