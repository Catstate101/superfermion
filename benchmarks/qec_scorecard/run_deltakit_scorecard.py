"""Superfermion vs PyMatching and DeltaKit circuit-level DEM scorecard.

Additive benchmark companion to ``run_qec_scorecard.py``.  It compares the
native Rust ``DetectorErrorModelDecoder`` in Superfermion with:

* PyMatching ``Matching.from_detector_error_model`` (reference MWPM), and
* DeltaKit's offline ``deltakit_decode.PyMatchingDecoder`` built from the
  same Stim detector error model through
  ``deltakit_core.decoding_graphs.dem_to_decoding_graph_and_logicals``.

All decoders receive the identical Stim detector-syndrome batch from a
rotated-memory-Z circuit and return observable predictions.  Accuracy
(failures, LER with 95% Wilson CI, exact McNemar p-value, prediction
disagreement counts), decode throughput and builder latency are measured
single-threaded (Rayon/OpenMP/BLAS pinned to 1).

The script also checks that the five Bravyi et al. (2024) bivariate-bicycle
parity-check matrices match DeltaKit Explorer's constructors exactly.

DeltaKit scope note: only DeltaKit's public, offline ``PyMatchingDecoder`` is
comparable here.  DeltaKit's proprietary cloud decoders (``deltakit.Client``)
require cloud credentials and network access and are not runnable offline.
Weighted / runtime-erasure decoding is not exposed by DeltaKit's offline
decoder (static graph weights only).  The script verifies that each DEM is
representable by DeltaKit's graph conversion (graphlike components with a
consistent logical mask per detector pair) before timing it; non-representable
points are reported as ``not_comparable`` rather than forced.

Run from the repository root with an environment that has ``deltakit-decode``,
``deltakit-core``, ``deltakit-explorer``, ``pymatching`` and ``stim``::

    python benchmarks/qec_scorecard/run_deltakit_scorecard.py

Outputs ``deltakit_results.json`` and ``deltakit_report.md`` next to this
script.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
import sys
import time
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
for _path in (str(HERE), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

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

try:
    from deltakit_core.decoding_graphs import (  # noqa: E402
        dem_to_decoding_graph_and_logicals,
    )
    from deltakit_decode import PyMatchingDecoder as DeltaKitPyMatchingDecoder  # noqa: E402
except Exception as _exc:  # pragma: no cover - optional comparison target
    dem_to_decoding_graph_and_logicals = None
    DeltaKitPyMatchingDecoder = None
    _DELTAKIT_DECODE_IMPORT_ERROR = _exc
else:
    _DELTAKIT_DECODE_IMPORT_ERROR = None

try:
    from deltakit_explorer.codes import (  # noqa: E402
        BivariateBicycleCode as DeltaKitBivariateBicycleCode,
    )
except Exception as _exc:  # pragma: no cover - optional code reference
    DeltaKitBivariateBicycleCode = None
    _DELTAKIT_EXPLORER_IMPORT_ERROR = _exc
else:
    _DELTAKIT_EXPLORER_IMPORT_ERROR = None

from superfermion.qec import (  # noqa: E402
    BivariateBicycleCode,
    DetectorErrorModelDecoder,
)
from run_qec_scorecard import (  # noqa: E402
    _aggregate_status,
    accuracy_status,
    collect_environment,
    mcnemar_exact,
    summarize_times,
    throughput_status,
    wilson_interval,
)


def _pkg_version(name: str):
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def collect_deltakit_environment() -> dict:
    """Extend the base scorecard environment metadata with DeltaKit versions."""
    env = collect_environment()
    env["deltakit"] = _pkg_version("deltakit")
    env["deltakit_decode"] = _pkg_version("deltakit-decode")
    env["deltakit_core"] = _pkg_version("deltakit-core")
    env["deltakit_explorer"] = _pkg_version("deltakit-explorer")
    env["deltakit_decode_import_error"] = (
        None
        if DeltaKitPyMatchingDecoder is not None
        else str(_DELTAKIT_DECODE_IMPORT_ERROR)
    )
    env["deltakit_explorer_import_error"] = (
        None
        if DeltaKitBivariateBicycleCode is not None
        else str(_DELTAKIT_EXPLORER_IMPORT_ERROR)
    )
    return env


def analyze_dem_for_deltakit(dem) -> dict:
    """Check whether DeltaKit's graph conversion can represent ``dem`` faithfully.

    DeltaKit's ``dem_to_decoding_graph_and_logicals`` models logicals as a
    membership flag per decoding-graph edge.  It is exact when every error
    component touches at most two detectors and all parallel components on the
    same detector pair carry the same observable mask.  Parallel mechanisms
    with different masks (or hyperedges) are collapsed by that conversion and
    are therefore reported as not comparable instead of silently benchmarked.
    """
    pair_masks: dict = {}
    conflicts: set = set()
    hyperedges = 0
    components = 0
    flat = dem.flattened()
    for inst in flat:
        if inst.type != "error":
            continue
        parts: list[list] = [[]]
        for target in inst.targets_copy():
            if target.is_separator():
                parts.append([])
            else:
                parts[-1].append(target)
        for part in parts:
            detectors: list[int] = []
            obs_mask = 0
            for target in part:
                if target.is_relative_detector_id():
                    idx = int(target.val)
                    if idx in detectors:
                        detectors.remove(idx)
                    else:
                        detectors.append(idx)
                elif target.is_logical_observable_id():
                    obs_mask ^= 1 << int(target.val)
            components += 1
            if len(detectors) > 2:
                hyperedges += 1
                continue
            if not detectors:
                continue
            if len(detectors) == 1:
                key = (detectors[0], -1)
            else:
                key = tuple(sorted(detectors))
            if key not in pair_masks:
                pair_masks[key] = obs_mask
            elif pair_masks[key] != obs_mask:
                conflicts.add(key)
    return {
        "representable": hyperedges == 0 and not conflicts,
        "components": components,
        "graphlike_edges": len(pair_masks),
        "hyperedges": hyperedges,
        "parallel_mask_conflicts": len(conflicts),
    }


def _obs_bits(output, shots: int) -> np.ndarray:
    arr = np.asarray(output, dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr.reshape(shots, -1)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D observable prediction, got {arr.shape}")
    return arr


def benchmark_interleaved(decoders: dict, syndromes: np.ndarray, repeats: int, warmup: int):
    """Time decoders in round-robin order to cancel host drift between runs.

    Each decoder is warmed up first.  Across timed repeats the call order is
    rotated so every decoder occupies the first, middle and last position
    roughly equally; the per-decoder median of all repeats is reported.
    """
    names = list(decoders)
    warmup_shots = min(warmup, syndromes.shape[0])
    if warmup_shots > 0:
        for name in names:
            decoders[name](syndromes[:warmup_shots])
    times_ms = {name: [] for name in names}
    outputs = {name: None for name in names}
    for repeat_index in range(repeats):
        shift = repeat_index % len(names)
        order = names[shift:] + names[:shift]
        for name in order:
            t0 = time.perf_counter()
            outputs[name] = decoders[name](syndromes)
            times_ms[name].append((time.perf_counter() - t0) * 1000.0)
    return {name: (outputs[name], times_ms[name]) for name in names}


def _timed_build(factory, repeats: int):
    times_ms = []
    obj = None
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        obj = factory()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return obj, summarize_times(times_ms, 0)


def benchmark_build_interleaved(factories: dict, repeats: int, warmup: int = 1):
    """Time fresh factory builds round-robin to cancel host drift.

    Each factory is first built ``warmup`` times with the objects discarded so
    lazy imports, pages and allocator state settle. Then ``repeats`` fresh
    builds per factory are timed with the order rotated each repeat, exactly
    like :func:`benchmark_interleaved` does for decoding. Only timed builds
    enter the reported statistics; the object from the last timed build per
    factory is returned for downstream use.
    """
    names = list(factories)
    for _ in range(max(0, warmup)):
        for name in names:
            factories[name]()
    times_ms = {name: [] for name in names}
    objects = {name: None for name in names}
    for repeat_index in range(max(1, repeats)):
        shift = repeat_index % len(names)
        order = names[shift:] + names[:shift]
        for name in order:
            t0 = time.perf_counter()
            objects[name] = factories[name]()
            times_ms[name].append((time.perf_counter() - t0) * 1000.0)
    return {
        name: (objects[name], summarize_times(times_ms[name], 0))
        for name in names
    }


def _compare_predictions(pred_a, pred_b, truth, shots: int) -> dict:
    fail_a = pred_a[:, 0] != truth
    fail_b = pred_b[:, 0] != truth
    a_only = int(np.count_nonzero(fail_a & ~fail_b))
    b_only = int(np.count_nonzero(fail_b & ~fail_a))
    p_value = mcnemar_exact(a_only, b_only)
    failures_a = int(np.count_nonzero(fail_a))
    failures_b = int(np.count_nonzero(fail_b))
    disagree = int(np.count_nonzero(pred_a != pred_b))
    return {
        "failures_a": failures_a,
        "failures_b": failures_b,
        "failure_counts_equal": failures_a == failures_b,
        "discordant_a_only": a_only,
        "discordant_b_only": b_only,
        "mcnemar_exact_p": p_value,
        "accuracy_status": accuracy_status(a_only, b_only, p_value),
        "prediction_disagreements": disagree,
        "prediction_agreements": shots - disagree,
    }


def _speed_compare(sf_median_ms: float, other_median_ms: float, other_name: str):
    ratio = sf_median_ms / other_median_ms if other_median_ms > 0 else float("nan")
    speedup = other_median_ms / sf_median_ms if sf_median_ms > 0 else float("nan")
    return {
        f"ratio_sf_over_{other_name}": ratio,
        f"speedup_{other_name}_over_sf": speedup,
        "status": throughput_status(sf_median_ms, other_median_ms),
    }


def _build_deltakit_decoder(dem):
    graph, logicals = dem_to_decoding_graph_and_logicals(dem)
    decoder = DeltaKitPyMatchingDecoder(graph, logicals)
    # Materialize the cached PyMatching matcher so construction is included.
    _ = decoder._logical_flip_matcher
    return decoder


def run_deltakit_head_to_head(cfg) -> dict:
    if stim is None:
        raise RuntimeError(f"Stim is required: {_STIM_IMPORT_ERROR}")
    if pymatching is None:
        raise RuntimeError(f"PyMatching is required: {_PYMATCHING_IMPORT_ERROR}")
    if DeltaKitPyMatchingDecoder is None:
        raise RuntimeError(
            "DeltaKit decode is required for this scorecard: "
            f"{_DELTAKIT_DECODE_IMPORT_ERROR}"
        )
    rows = []
    shots = cfg.shots
    for distance in cfg.distances:
        for p in cfg.ps:
            seed = cfg.seed + 730000 + distance * 10000 + int(round(p * 1_000_000))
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
            representability = analyze_dem_for_deltakit(dem)

            build_factories = {
                "sf": lambda: DetectorErrorModelDecoder(dem),
                "pymatching": (
                    lambda: pymatching.Matching.from_detector_error_model(dem)
                ),
            }
            dk = None
            dk_build = None
            dk_error = None
            if representability["representable"]:
                try:
                    # Validate DeltaKit's DEM conversion once up front; the
                    # interleaved timing loop then rebuilds fresh decoders.
                    _build_deltakit_decoder(dem)
                    build_factories["deltakit"] = (
                        lambda: _build_deltakit_decoder(dem)
                    )
                except Exception as exc:  # pragma: no cover - defensive report
                    dk_error = f"{type(exc).__name__}: {exc}"
            else:
                dk_error = (
                    "DEM is not representable by DeltaKit's graph conversion "
                    f"(hyperedges={representability['hyperedges']}, "
                    "parallel_mask_conflicts="
                    f"{representability['parallel_mask_conflicts']})"
                )
            built = benchmark_build_interleaved(
                build_factories, cfg.build_repeats, cfg.build_warmup
            )
            sf, sf_build = built["sf"]
            pm, pm_build = built["pymatching"]
            if "deltakit" in built:
                dk, dk_build = built["deltakit"]
            dem_stats = dict(sf.stats)

            sampler = circuit.compile_detector_sampler(seed=seed)
            dets, obs = sampler.sample(shots=shots, separate_observables=True)
            dets_u8 = np.ascontiguousarray(dets, dtype=np.uint8)
            truth = np.asarray(obs[:, 0], dtype=np.uint8)
            defect_counts = dets_u8.sum(axis=1)

            decode_fns = {
                "sf": sf.decode_batch_dense,
                "pymatching": pm.decode_batch,
            }
            if dk is not None:
                decode_fns["deltakit"] = dk.decode_batch_to_logical_flip
            timed = benchmark_interleaved(
                decode_fns, dets_u8, cfg.repeats, cfg.warmup
            )
            sf_out, sf_times = timed["sf"]
            sf_info = dict(sf.last_info)
            pm_out, pm_times = timed["pymatching"]
            sf_pred = _obs_bits(sf_out, shots)
            pm_pred = _obs_bits(pm_out, shots)

            sf_timing = summarize_times(sf_times, shots)
            pm_timing = summarize_times(pm_times, shots)
            sf_fail_mask = sf_pred[:, 0] != truth
            pm_fail_mask = pm_pred[:, 0] != truth
            sf_failures = int(np.count_nonzero(sf_fail_mask))
            pm_failures = int(np.count_nonzero(pm_fail_mask))
            sf_vs_pm = _compare_predictions(sf_pred, pm_pred, truth, shots)
            throughput_pm = _speed_compare(
                sf_timing["median_ms"], pm_timing["median_ms"], "pymatching"
            )
            build_pm = _speed_compare(
                sf_build["median_ms"], pm_build["median_ms"], "pymatching"
            )

            dk_record: dict = {
                "status": "not_comparable" if dk is None else "measured",
                "error": dk_error,
            }
            sf_vs_dk = None
            throughput_dk = None
            build_dk = None
            if dk is not None:
                try:
                    dk_out, dk_times = timed["deltakit"]
                    dk_pred = _obs_bits(dk_out, shots)
                    dk_timing = summarize_times(dk_times, shots)
                    dk_fail_mask = dk_pred[:, 0] != truth
                    dk_failures = int(np.count_nonzero(dk_fail_mask))
                    sf_vs_dk = _compare_predictions(sf_pred, dk_pred, truth, shots)
                    pm_vs_dk = _compare_predictions(pm_pred, dk_pred, truth, shots)
                    throughput_dk = _speed_compare(
                        sf_timing["median_ms"], dk_timing["median_ms"], "deltakit"
                    )
                    build_dk = _speed_compare(
                        sf_build["median_ms"], dk_build["median_ms"], "deltakit"
                    )
                    dk_record.update(
                        {
                            "failures": dk_failures,
                            "ler": dk_failures / shots,
                            "wilson_95": wilson_interval(dk_failures, shots),
                            "timing": dk_timing,
                            "build_ms": dk_build["median_ms"],
                            "build_timing": dk_build,
                            "n_logicals": len(dk.logicals)
                            if hasattr(dk, "logicals")
                            else None,
                        }
                    )
                except Exception as exc:  # pragma: no cover - defensive report
                    dk_record["status"] = "not_comparable"
                    dk_record["error"] = f"decode failed: {type(exc).__name__}: {exc}"
                    sf_vs_dk = None
                    pm_vs_dk = None
                    throughput_dk = None
                    build_dk = None

            row = {
                "distance": distance,
                "rounds": distance,
                "p": p,
                "seed": seed,
                "shots": shots,
                "n_detectors": int(sf.n_detectors),
                "n_observables": int(sf.n_observables),
                "dem_stats": dem_stats,
                "dem_deltakit_representability": representability,
                "mean_defects": float(defect_counts.mean()),
                "max_defects": int(defect_counts.max()),
                "decoders": {
                    "sf_detector_graph": {
                        "failures": sf_failures,
                        "ler": sf_failures / shots,
                        "wilson_95": wilson_interval(sf_failures, shots),
                        "failed_shots": len(sf_info.get("failed_shots") or []),
                        "engine": sf_info.get("engine"),
                        "native_decoded": sf_info.get("native_decoded"),
                        "timing": sf_timing,
                        "build_ms": sf_build["median_ms"],
                        "build_timing": sf_build,
                    },
                    "pymatching": {
                        "failures": pm_failures,
                        "ler": pm_failures / shots,
                        "wilson_95": wilson_interval(pm_failures, shots),
                        "timing": pm_timing,
                        "build_ms": pm_build["median_ms"],
                        "build_timing": pm_build,
                    },
                    "deltakit_offline_pymatching": dk_record,
                },
                "comparisons": {
                    "sf_vs_pymatching": sf_vs_pm,
                    "sf_vs_deltakit": sf_vs_dk,
                    "pymatching_vs_deltakit": pm_vs_dk if dk is not None else None,
                    "throughput_sf_vs_pymatching": throughput_pm,
                    "throughput_sf_vs_deltakit": throughput_dk,
                    "build_sf_vs_pymatching": build_pm,
                    "build_sf_vs_deltakit": build_dk,
                    "logical_prediction_disagreements_sf_vs_pymatching": int(
                        np.count_nonzero(sf_pred != pm_pred)
                    ),
                },
            }
            rows.append(row)
            dk_text = "n/a"
            if dk_record.get("status") == "measured":
                dk_text = f"{dk_record['timing']['median_ms']:.1f}"
            print(
                f"[deltakit] d={distance} p={p:.4f} sf_fail={sf_failures} "
                f"pm_fail={pm_failures} dk_fail={dk_record.get('failures', 'n/a')} "
                f"disagree_pm={sf_vs_pm['prediction_disagreements']} "
                f"disagree_dk="
                f"{(sf_vs_dk or {}).get('prediction_disagreements', 'n/a')} "
                f"sf_ms={sf_timing['median_ms']:.1f} "
                f"pm_ms={pm_timing['median_ms']:.1f} dk_ms={dk_text}",
                flush=True,
            )
            del dets, dets_u8, obs, sf_out, pm_out, sf_pred, pm_pred
            gc.collect()
    return {
        "noise_model": (
            "stim surface_code:rotated_memory_z, rounds=distance, all four "
            "circuit noise channels set to p"
        ),
        "decompose_errors": True,
        "shots_per_point": shots,
        "rows": rows,
    }


def compare_bb_matrices() -> dict:
    """Compare all five BB preset parity-check matrices with DeltaKit Explorer."""
    if DeltaKitBivariateBicycleCode is None:
        return {
            "status": "not_comparable",
            "error": str(_DELTAKIT_EXPLORER_IMPORT_ERROR),
            "rows": [],
        }
    rows = []
    for key in BivariateBicycleCode.preset_names():
        l, m, a, b, distance = BivariateBicycleCode.PRESETS[key]
        t0 = time.perf_counter()
        sf_code = BivariateBicycleCode.from_preset(key)
        sf_hx, sf_hz = sf_code.parity_check_matrices()
        sf_construct_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        dk_code = DeltaKitBivariateBicycleCode(l, m, list(a), list(b))
        dk_construct_ms = (time.perf_counter() - t0) * 1000.0
        dk_hx = np.asarray(dk_code.m_Hx, dtype=np.int64)
        dk_hz = np.asarray(dk_code.m_Hz, dtype=np.int64)
        hx_equal = bool(np.array_equal(sf_hx.astype(np.int64), dk_hx))
        hz_equal = bool(np.array_equal(sf_hz.astype(np.int64), dk_hz))
        k_equal = int(sf_code.k) == int(dk_code.k)
        row = {
            "preset": key,
            "l": l,
            "m": m,
            "a_powers": list(a),
            "b_powers": list(b),
            "literature_distance": distance,
            "n": int(sf_code.n_data),
            "sf_k": int(sf_code.k),
            "deltakit_k": int(dk_code.k),
            "hx_shape": list(sf_hx.shape),
            "hz_shape": list(sf_hz.shape),
            "hx_equal": hx_equal,
            "hz_equal": hz_equal,
            "k_equal": k_equal,
            "status": "parity" if (hx_equal and hz_equal and k_equal) else "loss",
            "sf_construct_ms": sf_construct_ms,
            "deltakit_construct_ms": dk_construct_ms,
        }
        rows.append(row)
        print(
            f"[bb] {key} n={row['n']} k={row['sf_k']} hx_eq={hx_equal} "
            f"hz_eq={hz_equal} k_eq={k_equal}",
            flush=True,
        )
    statuses = [r["status"] for r in rows]
    return {
        "status": _aggregate_status(statuses),
        "presets_total": len(rows),
        "presets_equal": sum(1 for r in rows if r["status"] == "parity"),
        "rows": rows,
        "note": (
            "DeltaKit Explorer's BivariateBicycleCode constructor computes "
            "stabilizers and structured logical operators eagerly, while the "
            "Superfermion constructor builds check matrices and k eagerly with "
            "logicals computed on demand; construction timings are recorded "
            "for context only and are not scored as a throughput comparison."
        ),
    }


def build_status_rows(payload: dict) -> list[dict]:
    rows = payload["rows"]
    n_points = len(rows)
    total_shots = sum(r["shots"] for r in rows)
    sf_pm = [r["comparisons"]["sf_vs_pymatching"] for r in rows]
    sf_dk_rows = [
        r for r in rows if r["comparisons"]["sf_vs_deltakit"] is not None
    ]
    sf_dk = [r["comparisons"]["sf_vs_deltakit"] for r in sf_dk_rows]
    n_dk = len(sf_dk_rows)
    total_dk_shots = sum(r["shots"] for r in sf_dk_rows)

    pm_equal = sum(1 for c in sf_pm if c["failure_counts_equal"])
    pm_disagree = sum(c["prediction_disagreements"] for c in sf_pm)
    pm_acc_status = _aggregate_status([c["accuracy_status"] for c in sf_pm])

    pm_tp = [r["comparisons"]["throughput_sf_vs_pymatching"] for r in rows]
    pm_tp_statuses = [c["status"] for c in pm_tp]
    pm_tp_ratios = [c["ratio_sf_over_pymatching"] for c in pm_tp]
    pm_tp_counts = {s: pm_tp_statuses.count(s) for s in ("win", "parity", "loss")}

    pm_build = [r["comparisons"]["build_sf_vs_pymatching"] for r in rows]
    pm_build_statuses = [c["status"] for c in pm_build]
    pm_build_ratios = [c["ratio_sf_over_pymatching"] for c in pm_build]
    pm_build_counts = {
        s: pm_build_statuses.count(s) for s in ("win", "parity", "loss")
    }

    status_rows = [
        {
            "claim": (
                "Circuit-level Stim DEM accuracy vs PyMatching "
                f"({n_points} rotated-memory points, "
                f"{total_shots} shots/decoder)"
            ),
            "status": pm_acc_status,
            "notes": (
                f"Failure counts equal on {pm_equal}/{n_points} points; "
                f"logical predictions disagree on {pm_disagree}/{total_shots} "
                "shots."
            ),
        }
    ]
    if n_dk:
        dk_equal = sum(1 for c in sf_dk if c["failure_counts_equal"])
        dk_disagree = sum(c["prediction_disagreements"] for c in sf_dk)
        dk_acc_status = _aggregate_status([c["accuracy_status"] for c in sf_dk])
        status_rows.append(
            {
                "claim": (
                    "Circuit-level Stim DEM accuracy vs DeltaKit offline "
                    f"PyMatchingDecoder ({n_dk} points, {total_dk_shots} "
                    "shots/decoder)"
                ),
                "status": dk_acc_status,
                "notes": (
                    f"Failure counts equal on {dk_equal}/{n_dk} points; "
                    f"logical predictions disagree on {dk_disagree}/"
                    f"{total_dk_shots} shots. Same Stim DEM and samples; "
                    "DeltaKit graph conversion verified representable on "
                    f"{n_dk}/{n_points} points."
                ),
            }
        )
    else:
        status_rows.append(
            {
                "claim": (
                    "Circuit-level Stim DEM accuracy vs DeltaKit offline "
                    "PyMatchingDecoder"
                ),
                "status": "not_comparable",
                "notes": "No representable DeltaKit points in this run.",
            }
        )
    status_rows.append(
        {
            "claim": (
                "Circuit-level Stim DEM decode throughput vs PyMatching "
                "(single-threaded median of repeated uint8 batches)"
            ),
            "status": _aggregate_status(pm_tp_statuses),
            "notes": (
                f"SF/PyMatching median-time ratio range "
                f"{min(pm_tp_ratios):.2f}x-{max(pm_tp_ratios):.2f}x; statuses "
                f"win={pm_tp_counts['win']}, parity={pm_tp_counts['parity']}, "
                f"loss={pm_tp_counts['loss']}/{n_points}."
            ),
        }
    )
    if n_dk:
        dk_tp = [
            r["comparisons"]["throughput_sf_vs_deltakit"] for r in sf_dk_rows
        ]
        dk_tp_statuses = [c["status"] for c in dk_tp]
        dk_tp_ratios = [c["ratio_sf_over_deltakit"] for c in dk_tp]
        dk_tp_counts = {
            s: dk_tp_statuses.count(s) for s in ("win", "parity", "loss")
        }
        status_rows.append(
            {
                "claim": (
                    "Circuit-level Stim DEM decode throughput vs DeltaKit "
                    "offline PyMatchingDecoder (single-threaded median of "
                    "repeated uint8 batches)"
                ),
                "status": _aggregate_status(dk_tp_statuses),
                "notes": (
                    f"SF/DeltaKit median-time ratio range "
                    f"{min(dk_tp_ratios):.2f}x-{max(dk_tp_ratios):.2f}x; "
                    f"statuses win={dk_tp_counts['win']}, "
                    f"parity={dk_tp_counts['parity']}, "
                    f"loss={dk_tp_counts['loss']}/{n_dk}."
                ),
            }
        )
        dk_build = [
            r["comparisons"]["build_sf_vs_deltakit"] for r in sf_dk_rows
        ]
        dk_build_statuses = [c["status"] for c in dk_build]
        dk_build_ratios = [c["ratio_sf_over_deltakit"] for c in dk_build]
        dk_build_counts = {
            s: dk_build_statuses.count(s) for s in ("win", "parity", "loss")
        }
        status_rows.append(
            {
                "claim": (
                    "DEM decoder build latency vs DeltaKit offline "
                    "PyMatchingDecoder (DEM to ready matcher)"
                ),
                "status": _aggregate_status(dk_build_statuses),
                "notes": (
                    f"SF/DeltaKit build-time ratio range "
                    f"{min(dk_build_ratios):.2f}x-{max(dk_build_ratios):.2f}x; "
                    f"statuses win={dk_build_counts['win']}, "
                    f"parity={dk_build_counts['parity']}, "
                    f"loss={dk_build_counts['loss']}/{n_dk}. DeltaKit build "
                    "includes NetworkX graph conversion plus cached PyMatching "
                    "matcher construction; timings are medians of "
                    f"{payload['config']['build_repeats']} interleaved fresh "
                    f"builds after {payload['config']['build_warmup']} "
                    "discarded warm-up build(s) per decoder."
                ),
            }
        )
    status_rows.append(
        {
            "claim": (
                "DEM decoder build latency vs PyMatching (DEM to ready "
                "matcher)"
            ),
            "status": _aggregate_status(pm_build_statuses),
            "notes": (
                f"SF/PyMatching build-time ratio range "
                f"{min(pm_build_ratios):.2f}x-{max(pm_build_ratios):.2f}x; "
                f"statuses win={pm_build_counts['win']}, "
                f"parity={pm_build_counts['parity']}, "
                f"loss={pm_build_counts['loss']}/{n_points}. Median of "
                f"{payload['config']['build_repeats']} interleaved fresh builds "
                f"after {payload['config']['build_warmup']} discarded warm-up "
                "build(s) per decoder."
            ),
        }
    )
    bb = payload.get("bb_matrix_parity", {})
    if bb.get("rows"):
        status_rows.append(
            {
                "claim": (
                    "Bivariate-bicycle preset parity-check matrices vs "
                    "DeltaKit Explorer (5 Bravyi et al. presets)"
                ),
                "status": bb.get("status", "not_comparable"),
                "notes": (
                    f"Exact H_X/H_Z array equality and k equality on "
                    f"{bb.get('presets_equal', 0)}/{bb.get('presets_total', 0)} "
                    "presets (DeltaKit Explorer "
                    f"{payload['environment'].get('deltakit_explorer')})."
                ),
            }
        )
    status_rows.append(
        {
            "claim": "DeltaKit cloud decoders (Riverlane proprietary service)",
            "status": "not_comparable",
            "notes": (
                "Cloud-only decoders accessed through deltakit.Client require "
                "network access and credentials; they cannot be constructed or "
                "timed offline in this harness and are not claimed against."
            ),
        }
    )
    status_rows.append(
        {
            "claim": (
                "Weighted / runtime-erasure decoding vs DeltaKit offline "
                "decoder"
            ),
            "status": "not_comparable",
            "notes": (
                "DeltaKit's offline PyMatchingDecoder exposes static decoding-"
                "graph probabilities only, not decode-time weights or per-shot "
                "erasure lists; those Superfermion features are SF-only "
                "relative to this DeltaKit API."
            ),
        }
    )
    return status_rows


def _fmt_ci(ler: float, ci: list[float]) -> str:
    return f"{ler:.3e} [{ci[0]:.3e}, {ci[1]:.3e}]"


def render_report(payload: dict) -> str:
    env = payload["environment"]
    cfg = payload["config"]
    rows = payload["rows"]
    lines: list[str] = []
    lines.append("# Superfermion vs PyMatching and DeltaKit: Circuit-Level DEM Scorecard")
    lines.append("")
    lines.append(f"Generated: `{env['timestamp_utc']}`")
    lines.append("")
    lines.append(
        "This report is generated by `benchmarks/qec_scorecard/"
        "run_deltakit_scorecard.py`; the machine-readable source is "
        "`benchmarks/qec_scorecard/deltakit_results.json`."
    )
    lines.append("")
    lines.append("## Scope and methodology")
    lines.append("")
    lines.append(
        "- **Code / noise:** Stim `surface_code:rotated_memory_z`, "
        f"`rounds = d`, `d` in {cfg['distances']}, `p` in {cfg['ps']}; all four "
        "Stim circuit noise channels (after-Clifford depolarization, "
        "before-round data depolarization, before-measure flip, after-reset "
        "flip) set to `p`."
    )
    lines.append(
        "- **Shared instance:** one `detector_error_model(decompose_errors=True)` "
        "per point is passed to all decoders, and one Stim detector sampler "
        "supplies the identical `uint8` detector batch and observable ground "
        "truth to every decoder."
    )
    lines.append(
        "- **Superfermion:** Rust-backed `DetectorErrorModelDecoder`, "
        "`decode_batch_dense` returning `(shots, n_observables)` uint8 "
        "observable predictions."
    )
    lines.append(
        "- **PyMatching:** `pymatching.Matching.from_detector_error_model(dem)` "
        "with `decode_batch` returning observable predictions for the same "
        "one-observable circuit."
    )
    lines.append(
        "- **DeltaKit:** public offline `deltakit_decode.PyMatchingDecoder` "
        "constructed from the same DEM through "
        "`dem_to_decoding_graph_and_logicals(dem)` (the cached matcher is "
        "materialized at build time); batch predictions via "
        "`decode_batch_to_logical_flip`."
    )
    lines.append(
        f"- **Scale:** {cfg['shots']} shots per `(d, p)` point, "
        f"`{cfg['repeats']}` interleaved round-robin decode repeats "
        f"(warm-up {cfg['warmup']} shots per decoder), "
        f"`{cfg['build_repeats']}` interleaved round-robin fresh builds per "
        f"decoder for build latency after {cfg['build_warmup']} discarded "
        "warm-up build(s) each; single-threaded wall-clock "
        "`time.perf_counter` (Rayon/OpenMP/BLAS pinned to 1)."
    )
    lines.append(
        "- **Metrics:** logical failures, LER with 95% Wilson CI, paired "
        "discordant outcomes with exact McNemar p-value, prediction "
        "disagreement counts, and median batch/build latency. Throughput "
        "status compares median times (`win` <= 0.9x, `parity` within +/-10%, "
        "`loss` >= 1.1x relative to the reference)."
    )
    lines.append(
        "- **DeltaKit representability guard:** every DEM is parsed before "
        "timing to confirm all error components are graphlike (<= 2 detectors) "
        "and that parallel mechanisms on a detector pair share one observable "
        "mask, which is required for DeltaKit's edge-membership logical model. "
        "Non-representable DEMs would be marked `not_comparable`."
    )
    lines.append(
        "- **Scope limits:** DeltaKit cloud decoders (`deltakit.Client`) are "
        "proprietary cloud-only services requiring credentials and network "
        "access and are not benchmarked. DeltaKit's offline `PyMatchingDecoder` "
        "has no decode-time weighted/erasure API. No threshold value or "
        "literature claim is made from measured curves."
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
        "deltakit",
        "deltakit_decode",
        "deltakit_core",
        "deltakit_explorer",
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
    for row in payload["status_matrix"]:
        lines.append(f"| {row['claim']} | `{row['status']}` | {row['notes']} |")
    lines.append("")

    lines.append("## Head-to-head: accuracy")
    lines.append("")
    lines.append(
        "| d | p | shots | mean defects | SF failures | SF LER [95% CI] | "
        "PM failures | PM LER [95% CI] | DK failures | DK LER [95% CI] | "
        "SF-PM disagree | SF-DK disagree | PM-DK disagree | SF/PM McNemar p | "
        "SF/DK McNemar p | status SF-PM | status SF-DK |"
    )
    lines.append(
        "| ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | --- | "
        "---: | ---: | ---: | ---: | ---: | --- | --- |"
    )
    for row in rows:
        sf = row["decoders"]["sf_detector_graph"]
        pm = row["decoders"]["pymatching"]
        dk = row["decoders"]["deltakit_offline_pymatching"]
        c_pm = row["comparisons"]["sf_vs_pymatching"]
        c_dk = row["comparisons"]["sf_vs_deltakit"]
        if dk.get("status") == "measured" and c_dk is not None:
            dk_fail = str(dk["failures"])
            dk_ler = _fmt_ci(dk["ler"], dk["wilson_95"])
            dk_dis = str(c_dk["prediction_disagreements"])
            pm_dk_dis = str(
                row["comparisons"]["pymatching_vs_deltakit"][
                    "prediction_disagreements"
                ]
            )
            dk_p = f"{c_dk['mcnemar_exact_p']:.3g}"
            dk_status = f"`{c_dk['accuracy_status']}`"
        else:
            dk_fail = dk_ler = dk_dis = pm_dk_dis = dk_p = dk_status = "n/a"
        lines.append(
            f"| {row['distance']} | {row['p']:.4f} | {row['shots']} | "
            f"{row['mean_defects']:.2f} | {sf['failures']} | "
            f"{_fmt_ci(sf['ler'], sf['wilson_95'])} | {pm['failures']} | "
            f"{_fmt_ci(pm['ler'], pm['wilson_95'])} | {dk_fail} | {dk_ler} | "
            f"{c_pm['prediction_disagreements']} | {dk_dis} | {pm_dk_dis} | "
            f"{c_pm['mcnemar_exact_p']:.3g} | {dk_p} | "
            f"`{c_pm['accuracy_status']}` | {dk_status} |"
        )
    lines.append("")

    lines.append("## Head-to-head: decode throughput")
    lines.append("")
    lines.append(
        "| d | p | SF ms (min-max) | PM ms (min-max) | DK ms (min-max) | "
        "SF/PM | status vs PM | SF/DK | status vs DK | SF us/shot |"
    )
    lines.append(
        "| ---: | ---: | --- | --- | --- | ---: | --- | ---: | --- | ---: |"
    )
    for row in rows:
        sf_t = row["decoders"]["sf_detector_graph"]["timing"]
        pm_t = row["decoders"]["pymatching"]["timing"]
        dk = row["decoders"]["deltakit_offline_pymatching"]
        tp_pm = row["comparisons"]["throughput_sf_vs_pymatching"]
        tp_dk = row["comparisons"]["throughput_sf_vs_deltakit"]
        if dk.get("status") == "measured" and tp_dk is not None:
            dk_ms = (
                f"{dk['timing']['median_ms']:.3f} "
                f"({dk['timing']['min_ms']:.3f}-{dk['timing']['max_ms']:.3f})"
            )
            dk_ratio = f"{tp_dk['ratio_sf_over_deltakit']:.2f}x"
            dk_status = f"`{tp_dk['status']}`"
        else:
            dk_ms = dk_ratio = dk_status = "n/a"
        lines.append(
            f"| {row['distance']} | {row['p']:.4f} | "
            f"{sf_t['median_ms']:.3f} ({sf_t['min_ms']:.3f}-"
            f"{sf_t['max_ms']:.3f}) | {pm_t['median_ms']:.3f} "
            f"({pm_t['min_ms']:.3f}-{pm_t['max_ms']:.3f}) | {dk_ms} | "
            f"{tp_pm['ratio_sf_over_pymatching']:.2f}x | "
            f"`{tp_pm['status']}` | {dk_ratio} | {dk_status} | "
            f"{sf_t['us_per_shot']:.2f} |"
        )
    lines.append("")

    lines.append("## Decoder build latency (DEM to ready matcher)")
    lines.append("")
    lines.append(
        "| d | p | SF ms (min-max) | PM ms (min-max) | DK ms (min-max) | "
        "SF/PM | status vs PM | SF/DK | status vs DK |"
    )
    lines.append(
        "| ---: | ---: | --- | --- | --- | ---: | --- | ---: | --- |"
    )
    for row in rows:
        sf_bt = row["decoders"]["sf_detector_graph"]["build_timing"]
        pm_bt = row["decoders"]["pymatching"]["build_timing"]
        dk = row["decoders"]["deltakit_offline_pymatching"]
        b_pm = row["comparisons"]["build_sf_vs_pymatching"]
        b_dk = row["comparisons"]["build_sf_vs_deltakit"]
        if dk.get("status") == "measured" and b_dk is not None:
            dk_bt = dk["build_timing"]
            dk_b = (
                f"{dk_bt['median_ms']:.3f} "
                f"({dk_bt['min_ms']:.3f}-{dk_bt['max_ms']:.3f})"
            )
            dk_ratio = f"{b_dk['ratio_sf_over_deltakit']:.2f}x"
            dk_status = f"`{b_dk['status']}`"
        else:
            dk_b = dk_ratio = dk_status = "n/a"
        lines.append(
            f"| {row['distance']} | {row['p']:.4f} | "
            f"{sf_bt['median_ms']:.3f} ({sf_bt['min_ms']:.3f}-"
            f"{sf_bt['max_ms']:.3f}) | {pm_bt['median_ms']:.3f} "
            f"({pm_bt['min_ms']:.3f}-{pm_bt['max_ms']:.3f}) | {dk_b} | "
            f"{b_pm['ratio_sf_over_pymatching']:.2f}x | "
            f"`{b_pm['status']}` | {dk_ratio} | {dk_status} |"
        )
    lines.append("")

    bb = payload.get("bb_matrix_parity", {})
    lines.append("## Bivariate-bicycle matrices vs DeltaKit Explorer")
    lines.append("")
    if bb.get("rows"):
        lines.append(
            "| Preset | l | m | n | SF k | DK k | H_X shape | H_Z shape | "
            "H_X equal | H_Z equal | status |"
        )
        lines.append(
            "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |"
        )
        for r in bb["rows"]:
            lines.append(
                f"| `{r['preset']}` | {r['l']} | {r['m']} | {r['n']} | "
                f"{r['sf_k']} | {r['deltakit_k']} | {r['hx_shape']} | "
                f"{r['hz_shape']} | {r['hx_equal']} | {r['hz_equal']} | "
                f"`{r['status']}` |"
            )
        lines.append("")
        lines.append(f"- {bb.get('note', '')}")
    else:
        lines.append(
            f"Not comparable: {bb.get('error', 'DeltaKit Explorer unavailable')}."
        )
    lines.append("")

    lines.append("## Not measured / known gaps")
    lines.append("")
    for gap in payload.get("not_measured", []):
        lines.append(f"- {gap}.")
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```")
    lines.append(
        "python benchmarks/qec_scorecard/run_deltakit_scorecard.py"
    )
    lines.append("```")
    lines.append("")
    lines.append(
        "Requires `superfermion` (with the built Rust extension), `numpy`, "
        "`stim`, `pymatching`, `deltakit-decode`, `deltakit-core` and "
        "`deltakit-explorer`. Use `--skip-bb` to omit the DeltaKit Explorer "
        "matrix check (the 288-qubit DeltaKit constructor is slow)."
    )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=20_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=256)
    parser.add_argument("--build-repeats", type=int, default=9)
    parser.add_argument("--build-warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--distances", type=str, default="3,5,7")
    parser.add_argument("--ps", type=str, default="0.002,0.004,0.006")
    parser.add_argument("--out-dir", type=Path, default=HERE)
    parser.add_argument(
        "--skip-bb",
        action="store_true",
        help="skip the DeltaKit Explorer bivariate-bicycle matrix check",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = argparse.Namespace(
        shots=args.shots,
        repeats=args.repeats,
        warmup=args.warmup,
        build_repeats=args.build_repeats,
        build_warmup=args.build_warmup,
        seed=args.seed,
        distances=[int(x) for x in args.distances.split(",") if x.strip()],
        ps=[float(x) for x in args.ps.split(",") if x.strip()],
        out_dir=args.out_dir,
    )
    environment = collect_deltakit_environment()
    print(f"[env] {environment}", flush=True)
    head_to_head = run_deltakit_head_to_head(cfg)
    if args.skip_bb:
        bb = {
            "status": "not_comparable",
            "error": "skipped by --skip-bb",
            "rows": [],
        }
    else:
        bb = compare_bb_matrices()
    payload = {
        "environment": environment,
        "config": {
            "shots": cfg.shots,
            "repeats": cfg.repeats,
            "warmup": cfg.warmup,
            "build_repeats": cfg.build_repeats,
            "build_warmup": cfg.build_warmup,
            "seed": cfg.seed,
            "distances": cfg.distances,
            "ps": cfg.ps,
        },
        "rows": head_to_head["rows"],
        "head_to_head": head_to_head,
        "bb_matrix_parity": bb,
        "not_measured": [
            (
                "DeltaKit cloud-only decoders (Riverlane proprietary service "
                "via deltakit.Client; requires credentials/network and cannot "
                "be run offline)"
            ),
            (
                "delta-kit offline decoders other than PyMatchingDecoder "
                "(the installed deltakit-decode exposes only the wrapping "
                "PyMatchingDecoder offline)"
            ),
            (
                "weighted and decode-time erasure decoding against DeltaKit "
                "offline PyMatchingDecoder (static graph weights only; not "
                "exposed)"
            ),
            (
                "DEMs with hyperedges or parallel mechanisms with differing "
                "logical masks for DeltaKit (its graph conversion collapses "
                "them; the script reports them as not_comparable)"
            ),
            (
                "DeltaKit cloud QEC code-level benchmark comparisons and "
                "non-Windows timing environments"
            ),
        ],
    }
    payload["status_matrix"] = build_status_rows(payload)
    out_dir = cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "deltakit_results.json"
    report_path = out_dir / "deltakit_report.md"
    results_path.write_text(
        json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8"
    )
    report_path.write_text(render_report(payload), encoding="utf-8")
    print(f"[wrote] {results_path}", flush=True)
    print(f"[wrote] {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
