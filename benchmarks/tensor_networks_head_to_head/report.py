"""Validate both sessions, compute verdicts, and render the scorecard + report.

Strict validation re-parses every raw JSONL record, re-hashes inputs/manifest,
re-evaluates every stored correctness check centrally against the manifest,
verifies ABBA ordering, and checks session metadata hashes/counts before any
score is computed. Outputs:

* results/validation_report.json
* results/scorecard.json
* results/report.md
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import common as C
import orchestrator as O

META_SCHEMA = O.META_SCHEMA


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _reject_constant(name: str):
    raise ValueError(f"non-finite JSON constant {name!r} is forbidden")


def _load_json_strict(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _expected_order_index(row: Dict[str, Any], engine: str, block: int) -> int:
    engines = list(row["engines"])
    idx = engines.index(engine)
    return idx if block % 2 == 1 else len(engines) - 1 - idx


def _check_common(rec: Dict[str, Any], row: Dict[str, Any], engine: str, session: int,
                  mhash: str, ctx: str, problems: List[str]) -> None:
    if rec.get("schema") != C.SCHEMA_RECORD:
        problems.append(f"{ctx}: schema {rec.get('schema')!r} != {C.SCHEMA_RECORD!r}")
    if rec.get("protocol_version") != C.PROTOCOL_VERSION:
        problems.append(f"{ctx}: protocol_version {rec.get('protocol_version')!r}")
    if rec.get("manifest_sha256") != mhash:
        problems.append(f"{ctx}: manifest_sha256 mismatch")
    if rec.get("session") != session:
        problems.append(f"{ctx}: session {rec.get('session')!r} != {session}")
    for k, expected in (
        ("row_id", row["id"]),
        ("family", row["family"]),
        ("op", row["op"]),
        ("lane", row["lane"]),
        ("engine", engine),
        ("focus_engine", row["focus_engine"]),
        ("title", row["title"]),
    ):
        if rec.get(k) != expected:
            problems.append(f"{ctx}: field {k}={rec.get(k)!r} != {expected!r}")
    if rec.get("is_focus") is not (engine == row["focus_engine"]):
        problems.append(f"{ctx}: is_focus mismatch")


def _eval_phase_record(row: Dict[str, Any], phase: Any, label: str, ctx: str,
                       problems: List[str]) -> bool:
    """Validate one stored phase record; return True iff status ok and checks pass centrally."""
    if not isinstance(phase, dict):
        problems.append(f"{ctx}: {label} phase is not an object")
        return False
    st = phase.get("status")
    if st not in C.STATUSES:
        problems.append(f"{ctx}: {label} invalid status {st!r}")
        return False
    metrics = phase.get("metrics")
    if not isinstance(metrics, dict):
        problems.append(f"{ctx}: {label} metrics is not an object")
        metrics = {}
    checks_ok_stored = phase.get("checks_ok")
    if not isinstance(checks_ok_stored, bool):
        problems.append(f"{ctx}: {label} checks_ok is not bool")
    details = phase.get("check_details")
    err = phase.get("error")
    if st == "ok":
        dt = phase.get("dt_s")
        if not _is_num(dt) or float(dt) < 0:
            problems.append(f"{ctx}: {label} invalid dt_s {dt!r}")
        ok, cdetails, fail = C.evaluate_checks(row, metrics, label)
        if bool(checks_ok_stored) != bool(ok):
            problems.append(
                f"{ctx}: {label} checks_ok stored={checks_ok_stored} != computed={ok} ({fail})"
            )
        if not isinstance(details, list) or len(details) != len(cdetails):
            problems.append(f"{ctx}: {label} check_details length mismatch")
        else:
            for sd, cd in zip(details, cdetails):
                if not isinstance(sd, dict) or sd.get("metric") != cd.get("metric") or bool(sd.get("passed")) != bool(cd.get("passed")):
                    problems.append(f"{ctx}: {label} check_detail mismatch: stored={sd!r} computed={cd!r}")
                    break
        if bool(checks_ok_stored) and err is not None:
            problems.append(f"{ctx}: {label} passing phase has non-null error")
        if not bool(checks_ok_stored) and not (isinstance(err, str) and err.strip()):
            problems.append(f"{ctx}: {label} failed checks without error message")
        return bool(ok)
    if checks_ok_stored is not False:
        problems.append(f"{ctx}: {label} non-ok phase must have checks_ok=False")
    if not (isinstance(err, str) and err.strip()):
        problems.append(f"{ctx}: {label} non-ok phase missing error message")
    return False


def _validate_session(session: int, manifest: Dict[str, Any], rows_by_id: Dict[str, Dict[str, Any]],
                      results_dir: Path, mhash: str, problems: List[str], warnings: List[str]):
    path = results_dir / f"session{session}.jsonl"
    meta_path = results_dir / f"session{session}_meta.json"
    summary: Dict[str, Any] = {
        "file": f"results/session{session}.jsonl",
        "exists": path.is_file(),
        "sha256": None,
        "n_records": 0,
        "n_cells": 0,
        "n_samples": 0,
        "status_counts": {},
        "meta_ok": False,
        "meta_problems": [],
    }
    cells_data: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not path.is_file():
        problems.append(f"session {session}: missing records file {path}")
        return summary, cells_data
    raw_bytes = path.read_bytes()
    summary["sha256"] = C.sha256_bytes(raw_bytes)
    text = raw_bytes.decode("utf-8", errors="replace")
    parsed: List[Dict[str, Any]] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            problems.append(f"session {session} line {lineno}: blank line")
            continue
        try:
            rec = json.loads(raw, parse_constant=_reject_constant)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"session {session} line {lineno}: invalid JSON: {exc}")
            continue
        if not isinstance(rec, dict):
            problems.append(f"session {session} line {lineno}: record is not an object")
            continue
        parsed.append(rec)

    summary["n_records"] = len(parsed)
    cells_by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    samples_by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    status_counts: Dict[str, int] = {s: 0 for s in C.STATUSES}
    for i, rec in enumerate(parsed):
        ctx = f"session {session} record {i}"
        if rec.get("schema") != C.SCHEMA_RECORD:
            problems.append(f"{ctx}: schema {rec.get('schema')!r}")
        if rec.get("protocol_version") != C.PROTOCOL_VERSION:
            problems.append(f"{ctx}: protocol_version {rec.get('protocol_version')!r}")
        if rec.get("manifest_sha256") != mhash:
            problems.append(f"{ctx}: manifest_sha256 mismatch")
        if rec.get("session") != session:
            problems.append(f"{ctx}: session field {rec.get('session')!r} != {session}")
        rid = rec.get("row_id")
        eng = rec.get("engine")
        if not isinstance(rid, str) or not isinstance(eng, str):
            problems.append(f"{ctx}: missing row_id/engine")
            continue
        if rid not in rows_by_id:
            problems.append(f"{ctx}: unknown row_id {rid!r}")
            continue
        row = rows_by_id[rid]
        if eng not in row["engines"]:
            problems.append(f"{ctx}: engine {eng!r} not registered for row {rid!r}")
            continue
        key = (rid, eng)
        rt = rec.get("record_type")
        if rt == "cell":
            cells_by_key.setdefault(key, []).append(rec)
            st = rec.get("status")
            if st not in C.STATUSES:
                problems.append(f"{ctx}: cell invalid status {st!r}")
            else:
                status_counts[st] += 1
        elif rt == "sample":
            samples_by_key.setdefault(key, []).append(rec)
        else:
            problems.append(f"{ctx}: unknown record_type {rt!r}")

    summary["n_cells"] = sum(len(v) for v in cells_by_key.values())
    summary["n_samples"] = sum(len(v) for v in samples_by_key.values())
    summary["status_counts"] = status_counts

    expected_keys = [(r["id"], e) for r in manifest["workloads"] for e in r["engines"]]
    for key in expected_keys:
        if key not in cells_by_key:
            problems.append(f"session {session}: missing cell record for {key[0]} | {key[1]}")
    for key in cells_by_key:
        if key not in set(expected_keys):
            problems.append(f"session {session}: unexpected cell key {key[0]} | {key[1]}")
    for key in samples_by_key:
        if key not in cells_by_key:
            problems.append(
                f"session {session}: {len(samples_by_key[key])} sample record(s) without a cell record for {key[0]} | {key[1]}"
            )

    # ---- meta ------------------------------------------------------------
    meta_problems: List[str] = []
    if not meta_path.is_file():
        meta_problems.append(f"missing meta file {meta_path.name}")
    else:
        try:
            meta = _load_json_strict(meta_path)
        except Exception as exc:  # noqa: BLE001
            meta = None
            meta_problems.append(f"meta file unreadable: {exc}")
        if isinstance(meta, dict):
            if meta.get("schema") != META_SCHEMA:
                meta_problems.append(f"meta schema {meta.get('schema')!r} != {META_SCHEMA!r}")
            if meta.get("protocol_version") != C.PROTOCOL_VERSION:
                meta_problems.append("meta protocol_version mismatch")
            if meta.get("session") != session:
                meta_problems.append(f"meta session {meta.get('session')!r} != {session}")
            if meta.get("manifest_sha256") != mhash:
                meta_problems.append("meta manifest_sha256 mismatch")
            if meta.get("records_sha256") != summary["sha256"]:
                meta_problems.append(
                    f"meta records_sha256 {meta.get('records_sha256')!r} != file sha {summary['sha256']!r}"
                )
            for field, actual in (
                ("n_records", summary["n_records"]),
                ("n_cells", summary["n_cells"]),
                ("n_samples", summary["n_samples"]),
            ):
                if meta.get(field) != actual:
                    meta_problems.append(f"meta {field}={meta.get(field)!r} != actual {actual}")
            mcounts = meta.get("status_counts")
            if not isinstance(mcounts, dict):
                meta_problems.append("meta status_counts missing/not object")
            else:
                for st in C.STATUSES:
                    if int(mcounts.get(st, 0)) != status_counts[st]:
                        meta_problems.append(
                            f"meta status_counts[{st}]={mcounts.get(st)!r} != actual {status_counts[st]}"
                        )
            if str(meta.get("rows_filter", "")).strip() or str(meta.get("engines_filter", "")).strip():
                warnings.append(
                    f"session {session}: meta has non-empty filter rows={meta.get('rows_filter')!r} "
                    f"engines={meta.get('engines_filter')!r} (full run expected for final report)"
                )
        elif meta is not None:
            meta_problems.append("meta file is not a JSON object")
    summary["meta_ok"] = len(meta_problems) == 0
    summary["meta_problems"] = meta_problems
    problems.extend(f"session {session}: {p}" for p in meta_problems)

    # ---- per-cell deep validation ---------------------------------------
    for key in expected_keys:
        rid, eng = key
        row = rows_by_id[rid]
        cell_list = cells_by_key.get(key, [])
        if len(cell_list) != 1:
            if len(cell_list) > 1:
                problems.append(f"session {session}: duplicate cell records ({len(cell_list)}) for {rid} | {eng}")
            continue
        cell = cell_list[0]
        ctx = f"session {session} cell {rid} | {eng}"
        _check_common(cell, row, eng, session, mhash, ctx, problems)
        st = cell.get("status")
        if st not in C.STATUSES:
            continue
        if not isinstance(cell.get("error"), (str, type(None))):
            problems.append(f"{ctx}: error must be string or null")
        blocks = int(row["blocks"])
        spv = int(row["samples_per_visit"])
        expected = blocks * spv
        if cell.get("blocks") != blocks:
            problems.append(f"{ctx}: blocks {cell.get('blocks')!r} != {blocks}")
        if cell.get("samples_per_visit") != spv:
            problems.append(f"{ctx}: samples_per_visit {cell.get('samples_per_visit')!r} != {spv}")
        if cell.get("timed_samples_expected") != expected:
            problems.append(f"{ctx}: timed_samples_expected {cell.get('timed_samples_expected')!r} != {expected}")
        if not isinstance(cell.get("correctness_passed"), bool):
            problems.append(f"{ctx}: correctness_passed is not bool")

        # validate phase
        validate_ok = _eval_phase_record(row, cell.get("validate"), "validate", f"{ctx} validate", problems)

        # warmups
        warmups = cell.get("warmups")
        if not isinstance(warmups, list):
            problems.append(f"{ctx}: warmups is not a list")
            warmups = []
        if cell.get("n_warmup") != len(warmups):
            problems.append(f"{ctx}: n_warmup {cell.get('n_warmup')!r} != len(warmups) {len(warmups)}")
        warmup_flags: List[bool] = []
        for i, w in enumerate(warmups):
            if not isinstance(w, dict):
                problems.append(f"{ctx}: warmup {i} is not an object")
                warmup_flags.append(False)
                continue
            if w.get("index") != i:
                problems.append(f"{ctx}: warmup index {w.get('index')!r} != {i}")
            warmup_flags.append(_eval_phase_record(row, w, f"warmup{i}", f"{ctx} warmup {i}", problems))
        warmups_ok = (
            len(warmups) == int(row["warmup"])
            and len(warmup_flags) == len(warmups)
            and all(warmup_flags)
            and all(w.get("status") == "ok" for w in warmups if isinstance(w, dict))
        )

        # sample records
        srecs = samples_by_key.get(key, [])
        if cell.get("n_timed_samples") != len(srecs):
            problems.append(f"{ctx}: n_timed_samples {cell.get('n_timed_samples')!r} != {len(srecs)}")
        sample_flags: List[bool] = []
        last_block_ok = True
        for j, srec in enumerate(srecs):
            sctx = f"{ctx} sample {j}"
            _check_common(srec, row, eng, session, mhash, sctx, problems)
            if srec.get("record_type") != "sample":
                problems.append(f"{sctx}: record_type {srec.get('record_type')!r}")
            if srec.get("status") != "ok":
                problems.append(f"{sctx}: sample status {srec.get('status')!r} != 'ok'")
            if srec.get("error") is not None:
                problems.append(f"{sctx}: sample error must be null")
            dt = srec.get("dt_s")
            if not _is_num(dt) or float(dt) < 0:
                problems.append(f"{sctx}: invalid dt_s {dt!r}")
            b = srec.get("block")
            si = srec.get("sample_index")
            oi = srec.get("order_index")
            for name, val in (("block", b), ("sample_index", si), ("order_index", oi)):
                if not isinstance(val, int) or isinstance(val, bool):
                    problems.append(f"{sctx}: {name} is not int ({val!r})")
            if isinstance(b, int) and isinstance(oi, int) and 1 <= b <= blocks:
                exp_oi = _expected_order_index(row, eng, b)
                if oi != exp_oi:
                    problems.append(f"{sctx}: order_index {oi} != expected {exp_oi} (block {b} ABBA)")
            else:
                problems.append(f"{sctx}: block {b!r} out of range 1..{blocks}")
            if isinstance(si, int) and not (0 <= si < spv):
                problems.append(f"{sctx}: sample_index {si} out of range 0..{spv - 1}")
            metrics = srec.get("metrics")
            if not isinstance(metrics, dict):
                problems.append(f"{sctx}: metrics is not an object")
                metrics = {}
            cok_stored = srec.get("checks_ok")
            if not isinstance(cok_stored, bool):
                problems.append(f"{sctx}: checks_ok is not bool")
            ok, cdetails, fail = C.evaluate_checks(row, metrics, "sample")
            if bool(cok_stored) != bool(ok):
                problems.append(f"{sctx}: checks_ok stored={cok_stored} != computed={ok} ({fail})")
            details = srec.get("check_details")
            if not isinstance(details, list) or len(details) != len(cdetails):
                problems.append(f"{sctx}: check_details length mismatch")
            else:
                for sd, cd in zip(details, cdetails):
                    if not isinstance(sd, dict) or sd.get("metric") != cd.get("metric") or bool(sd.get("passed")) != bool(cd.get("passed")):
                        problems.append(f"{sctx}: check_detail mismatch stored={sd!r} computed={cd!r}")
                        break
            # once one sample fails, no later sample may exist for the same cell
            if not ok:
                last_block_ok = False
            elif not last_block_ok:
                problems.append(f"{sctx}: sample appears after an earlier failed sample check")
            sample_flags.append(bool(ok))
            if not isinstance(srec.get("timestamp_utc"), str):
                problems.append(f"{sctx}: missing timestamp_utc")
        n_ok = sum(1 for f in sample_flags if f)
        if cell.get("n_samples_ok") != n_ok:
            problems.append(f"{ctx}: n_samples_ok {cell.get('n_samples_ok')!r} != {n_ok}")

        # per-cell block/sample structure (ABBA visit prefix)
        if srecs:
            by_block: Dict[int, List[Dict[str, Any]]] = {}
            for srec in srecs:
                b = srec.get("block")
                if isinstance(b, int):
                    by_block.setdefault(b, []).append(srec)
            blocks_present = sorted(by_block)
            if blocks_present != list(range(1, len(blocks_present) + 1)):
                problems.append(f"{ctx}: sample blocks {blocks_present} are not a contiguous prefix from 1")
            for bi, b in enumerate(blocks_present):
                recs = by_block[b]
                expected_len = spv if bi < len(blocks_present) - 1 else len(recs)
                if len(recs) != expected_len or (bi == len(blocks_present) - 1 and len(recs) > spv):
                    problems.append(f"{ctx}: block {b} has {len(recs)} samples (spv={spv})")
                sidx = [r.get("sample_index") for r in recs]
                if sidx != list(range(len(recs))):
                    problems.append(f"{ctx}: block {b} sample_index sequence {sidx} != 0..{len(recs) - 1}")
                if len({r.get("order_index") for r in recs}) > 1:
                    problems.append(f"{ctx}: block {b} order_index not constant within a visit")

        # status-specific consistency
        if st == "ok":
            if not validate_ok:
                problems.append(f"{ctx}: ok cell but validate phase did not pass")
            if cell.get("validate", {}).get("status") != "ok":
                problems.append(f"{ctx}: ok cell but validate status != ok")
            if not warmups_ok:
                problems.append(f"{ctx}: ok cell but warmups incomplete/failed")
            if len(srecs) != expected or n_ok != expected:
                problems.append(f"{ctx}: ok cell samples {len(srecs)}/{n_ok} != expected {expected}")
            if cell.get("correctness_passed") is not True:
                problems.append(f"{ctx}: ok cell must have correctness_passed=True")
            if cell.get("error") is not None:
                problems.append(f"{ctx}: ok cell must have error=null")
            if srecs and sorted({r.get("block") for r in srecs}) != list(range(1, blocks + 1)):
                problems.append(f"{ctx}: ok cell missing blocks")
        else:
            if cell.get("correctness_passed") is not False:
                problems.append(f"{ctx}: non-ok cell must have correctness_passed=False")
            if not (isinstance(cell.get("error"), str) and cell["error"].strip()):
                problems.append(f"{ctx}: non-ok cell missing error message")
            if st == "not_offered":
                if cell.get("validate", {}).get("status") != "not_offered":
                    problems.append(f"{ctx}: not_offered cell validate status must be not_offered")
                if warmups or srecs:
                    problems.append(f"{ctx}: not_offered cell must not have warmups/samples")
            if srecs:
                if cell.get("validate", {}).get("status") != "ok" or not validate_ok:
                    problems.append(f"{ctx}: samples exist without passing validate")
                if not warmups_ok:
                    problems.append(f"{ctx}: samples exist without all warmups passing")
            if len(srecs) > expected:
                problems.append(f"{ctx}: samples {len(srecs)} exceed expected {expected}")

        # RSS / engine info
        peak = cell.get("peak_rss_mb")
        if peak is not None and (not _is_num(peak) or float(peak) <= 0):
            problems.append(f"{ctx}: invalid peak_rss_mb {peak!r}")
        if peak is None and (st == "ok" or cell.get("ping_rss") is not None):
            problems.append(f"{ctx}: peak_rss_mb missing although worker was pinged/ok")
        einfo = cell.get("engine_info")
        if st == "ok":
            if not isinstance(einfo, dict) or not einfo:
                problems.append(f"{ctx}: ok cell missing engine_info")
            elif einfo.get("version") is None:
                warnings.append(f"session {session}: {rid} | {eng} engine version is null in engine_info")
        if st != "ok":
            warnings.append(
                f"session {session}: {rid} | {eng} status={st}: {str(cell.get('error'))[:240]}"
            )
        cells_data[key] = {"cell": cell, "samples": sorted(srecs, key=lambda r: (int(r.get("block", 0)), int(r.get("sample_index", 0))))}
    return summary, cells_data


def validate_all(manifest: Dict[str, Any], mhash: str, results_dir: Path):
    problems: List[str] = []
    warnings: List[str] = []
    rows_by_id = {r["id"]: r for r in manifest["workloads"]}
    inputs_ok, input_problems = O.verify_inputs_dir(manifest, C.INPUTS_DIR)
    for p in input_problems:
        problems.append(f"inputs: {p}")
    manifest_hash_ok = C.manifest_hash(manifest) == manifest.get("manifest_sha256")
    if not manifest_hash_ok:
        problems.append("manifest hash mismatch (stored manifest_sha256 != computed)")
    if manifest.get("schema") != C.SCHEMA_MANIFEST:
        problems.append(f"manifest schema {manifest.get('schema')!r}")
    if manifest.get("protocol_version") != C.PROTOCOL_VERSION:
        problems.append(f"manifest protocol_version {manifest.get('protocol_version')!r}")

    sessions_summary: Dict[str, Any] = {}
    sdata: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]] = {}
    for session in (1, 2):
        summary, cells_data = _validate_session(
            session, manifest, rows_by_id, results_dir, mhash, problems, warnings
        )
        sessions_summary[str(session)] = summary
        sdata[session] = cells_data
    report = {
        "schema": C.SCHEMA_VALIDATION,
        "protocol_version": C.PROTOCOL_VERSION,
        "manifest_sha256": manifest.get("manifest_sha256"),
        "validated_utc": utc_now(),
        "ok": len(problems) == 0,
        "inputs_verified": bool(inputs_ok),
        "manifest_hash_ok": bool(manifest_hash_ok),
        "problems": problems,
        "warnings": warnings,
        "sessions": sessions_summary,
    }
    return report, sdata


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _median_or_none(values: List[float]) -> Optional[float]:
    return float(statistics.median(values)) if values else None


def _aggregate_metrics(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys: List[str] = []
    for s in samples:
        for k in s.get("metrics", {}):
            if k not in keys:
                keys.append(k)
    out: Dict[str, Any] = {}
    for k in keys:
        vals = [s["metrics"][k] for s in samples if k in s.get("metrics", {})]
        if not vals:
            continue
        if all(isinstance(v, bool) for v in vals):
            out[k] = bool(all(vals))
        elif all(_is_num(v) for v in vals):
            out[k] = float(statistics.median([float(v) for v in vals]))
        elif all(v == vals[0] for v in vals):
            out[k] = vals[0]
        else:
            out[k] = vals
    return out


def _session_stats(cell: Dict[str, Any], samples: List[Dict[str, Any]], blocks: int) -> Dict[str, Any]:
    ok_samples = [s for s in samples if s.get("checks_ok") is True and s.get("status") == "ok"]
    dts = [float(s["dt_s"]) for s in ok_samples]
    block_medians: Dict[str, Optional[float]] = {}
    for b in range(1, blocks + 1):
        bd = [float(s["dt_s"]) for s in ok_samples if int(s.get("block", -1)) == b]
        block_medians[str(b)] = _median_or_none([x * 1e3 for x in bd])
    warm_dts = [float(w["dt_s"]) * 1e3 for w in cell.get("warmups", []) if w.get("status") == "ok" and _is_num(w.get("dt_s"))]
    return {
        "status": cell.get("status"),
        "correctness_passed": bool(cell.get("correctness_passed")),
        "error": cell.get("error"),
        "n_samples": len(samples),
        "n_samples_ok": len(ok_samples),
        "median_ms": _median_or_none([x * 1e3 for x in dts]),
        "min_ms": (min(dts) * 1e3) if dts else None,
        "max_ms": (max(dts) * 1e3) if dts else None,
        "block_medians_ms": block_medians,
        "peak_rss_mb": cell.get("peak_rss_mb"),
        "validate_dt_ms": (float(cell["validate"]["dt_s"]) * 1e3) if _is_num(cell.get("validate", {}).get("dt_s")) else None,
        "warmup_median_ms": _median_or_none(warm_dts),
    }


def _eval_target(row: Dict[str, Any], pooled_metrics: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    at = row.get("accuracy_target")
    if not at:
        return None
    ok, detail = C.evaluate_check(pooled_metrics, at)
    out = dict(detail)
    out["passed"] = bool(ok)
    return out


def _build_comparison(row: Dict[str, Any], focus: str, peer: str, entries: Dict[str, Dict[str, Any]],
                      sdata: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]]) -> Dict[str, Any]:
    rid = row["id"]
    blocks = int(row["blocks"])
    block_speedups: Dict[str, List[Optional[float]]] = {"session1": [], "session2": []}
    for si, session in enumerate((1, 2), start=1):
        fs = sdata[session][(rid, focus)]["samples"]
        ps = sdata[session][(rid, peer)]["samples"]
        for b in range(1, blocks + 1):
            fd = [float(x["dt_s"]) for x in fs if int(x.get("block", -1)) == b and x.get("checks_ok") is True]
            pd = [float(x["dt_s"]) for x in ps if int(x.get("block", -1)) == b and x.get("checks_ok") is True]
            fmed = statistics.median(fd) if fd else None
            pmed = statistics.median(pd) if pd else None
            if fmed is not None and pmed is not None and fmed > 0:
                block_speedups[f"session{si}"].append(float(pmed / fmed))
            else:
                block_speedups[f"session{si}"].append(None)
    complete = all(x is not None for x in block_speedups["session1"] + block_speedups["session2"])
    s1_vals = [x for x in block_speedups["session1"] if x is not None]
    s2_vals = [x for x in block_speedups["session2"] if x is not None]
    s1_med = _median_or_none(s1_vals) if len(s1_vals) == blocks else None
    s2_med = _median_or_none(s2_vals) if len(s2_vals) == blocks else None
    pooled = _median_or_none(s1_vals + s2_vals) if (complete and s1_med is not None and s2_med is not None) else _median_or_none(s1_vals + s2_vals)
    f_entry = entries[focus]
    p_entry = entries[peer]
    f_peak = f_entry.get("peak_rss_mb_median")
    p_peak = p_entry.get("peak_rss_mb_median")
    rss_ratio = None
    if _is_num(f_peak) and _is_num(p_peak) and float(p_peak) > 0:
        rss_ratio = float(f_peak) / float(p_peak)
    both_ok = bool(f_entry["both_ok"] and p_entry["both_ok"])
    memory_blocked = False
    if not both_ok:
        verdict = "UNKNOWN"
        if not f_entry["both_ok"]:
            reason = f"focus {focus} not ok in both sessions (statuses {f_entry['statuses']})"
        else:
            reason = f"peer {peer} not ok in both sessions (statuses {p_entry['statuses']})"
    elif pooled is None or s1_med is None or s2_med is None:
        verdict = "UNKNOWN"
        reason = "missing paired block timings"
    elif pooled <= 0.8:
        verdict = "LOSS"
        reason = f"pooled paired-block median speedup {pooled:.3f} <= 0.8 (focus >=25% slower)"
    elif pooled >= C.WIN_SPEEDUP:
        if s1_med < 1.0 or s2_med < 1.0:
            verdict = "TIE"
            reason = (
                f"mixed session signs: pooled speedup {pooled:.3f} >= {C.WIN_SPEEDUP} "
                f"but session medians {s1_med:.3f}/{s2_med:.3f}"
            )
        elif rss_ratio is None:
            verdict = "UNKNOWN"
            reason = f"speedup {pooled:.3f} >= {C.WIN_SPEEDUP} but RSS gate unavailable"
        elif rss_ratio > C.MEMORY_REGRESSION_RATIO:
            verdict = "UNKNOWN"
            memory_blocked = True
            reason = (
                f"memory_blocked: speedup {pooled:.3f} >= {C.WIN_SPEEDUP} and session medians "
                f"{s1_med:.3f}/{s2_med:.3f}, but focus/peer peak RSS ratio {rss_ratio:.3f} > {C.MEMORY_REGRESSION_RATIO}"
            )
        else:
            verdict = "WIN"
            reason = (
                f"pooled speedup {pooled:.3f} >= {C.WIN_SPEEDUP}, session medians "
                f"{s1_med:.3f}/{s2_med:.3f} >= 1.0, focus/peer peak RSS ratio {rss_ratio:.3f} <= {C.MEMORY_REGRESSION_RATIO}"
            )
    else:
        verdict = "TIE"
        reason = f"pooled paired-block median speedup {pooled:.3f} within +/-25% of parity (0.8..1.25)"
    return {
        "peer": peer,
        "peer_verdict": verdict,
        "reason": reason,
        "pooled_speedup": pooled,
        "session1_speedup": s1_med,
        "session2_speedup": s2_med,
        "block_speedups": block_speedups,
        "complete_paired_blocks": bool(complete),
        "focus_peak_rss_mb_median": f_peak,
        "peer_peak_rss_mb_median": p_peak,
        "focus_over_peer_rss_ratio": rss_ratio,
        "memory_blocked": bool(memory_blocked),
        "focus_both_ok": bool(f_entry["both_ok"]),
        "peer_both_ok": bool(p_entry["both_ok"]),
        "focus_statuses": f_entry["statuses"],
        "peer_statuses": p_entry["statuses"],
    }


def build_scorecard(manifest: Dict[str, Any], mhash: str, sdata: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]]) -> Dict[str, Any]:
    rows_out: List[Dict[str, Any]] = []
    verdict_counts = {"WIN": 0, "LOSS": 0, "TIE": 0, "UNKNOWN": 0}
    peer_verdict_counts = {"WIN": 0, "LOSS": 0, "TIE": 0, "UNKNOWN": 0}
    family_verdict_counts: Dict[str, Dict[str, int]] = {}
    target_groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    group_order: List[Tuple[Any, ...]] = []

    for row in manifest["workloads"]:
        rid = row["id"]
        focus = row["focus_engine"]
        blocks = int(row["blocks"])
        engines = list(row["engines"])
        entries: Dict[str, Dict[str, Any]] = {}
        for eng in engines:
            per_sess: Dict[str, Any] = {}
            all_samples: List[Dict[str, Any]] = []
            peaks: List[float] = []
            for session in (1, 2):
                cell = sdata[session][(rid, eng)]["cell"]
                samples = sdata[session][(rid, eng)]["samples"]
                per_sess[f"session{session}"] = _session_stats(cell, samples, blocks)
                all_samples.extend(samples)
                if _is_num(cell.get("peak_rss_mb")) and float(cell["peak_rss_mb"]) > 0:
                    peaks.append(float(cell["peak_rss_mb"]))
            st1 = per_sess["session1"]["status"]
            st2 = per_sess["session2"]["status"]
            both_ok = bool(
                st1 == "ok" and st2 == "ok"
                and per_sess["session1"]["correctness_passed"] and per_sess["session2"]["correctness_passed"]
            )
            ok_samples = [s for s in all_samples if s.get("checks_ok") is True and s.get("status") == "ok"]
            pooled_dts = [float(s["dt_s"]) * 1e3 for s in ok_samples]
            entries[eng] = {
                "is_focus": eng == focus,
                "statuses": {"session1": st1, "session2": st2},
                "both_ok": both_ok,
                "session1": per_sess["session1"],
                "session2": per_sess["session2"],
                "session_medians_ms": {
                    "session1": per_sess["session1"]["median_ms"],
                    "session2": per_sess["session2"]["median_ms"],
                },
                "pooled_median_ms": _median_or_none(pooled_dts),
                "n_samples_total": len(all_samples),
                "n_samples_ok_total": len(ok_samples),
                "peak_rss_mb_median": _median_or_none(peaks),
                "pooled_metrics": _aggregate_metrics(all_samples),
                "errors": {
                    "session1": per_sess["session1"]["error"],
                    "session2": per_sess["session2"]["error"],
                },
            }
        comparisons = [
            _build_comparison(row, focus, peer, entries, sdata)
            for peer in engines if peer != focus
        ]
        target = None
        if row.get("accuracy_target"):
            target = {
                "metric": row["accuracy_target"]["metric"],
                "op": row["accuracy_target"]["op"],
                "tol": row["accuracy_target"]["tol"],
                "ref": row["accuracy_target"].get("ref"),
                "engines": {
                    eng: _eval_target(row, entries[eng]["pooled_metrics"]) for eng in engines
                },
            }
        if not comparisons:
            verdict = "UNKNOWN"
            reason = "solo measurement (no peer engine)"
        elif not entries[focus]["both_ok"]:
            verdict = "UNKNOWN"
            reason = f"focus engine {focus} not ok in both sessions (statuses {entries[focus]['statuses']})"
        elif any(c["peer_verdict"] == "LOSS" for c in comparisons):
            lost = [c["peer"] for c in comparisons if c["peer_verdict"] == "LOSS"]
            verdict = "LOSS"
            reason = f"loses to {', '.join(lost)} by the pooled speedup rule"
        elif any(c["peer_verdict"] == "TIE" for c in comparisons):
            tied = [c["peer"] for c in comparisons if c["peer_verdict"] == "TIE"]
            verdict = "TIE"
            reason = f"within +/-25% of parity (or mixed session signs) vs {', '.join(tied)}"
        elif any(c["peer_verdict"] == "UNKNOWN" for c in comparisons):
            unk = [c["peer"] for c in comparisons if c["peer_verdict"] == "UNKNOWN"]
            verdict = "UNKNOWN"
            reason = f"peer comparison(s) unknown/unmeasured: {', '.join(unk)}"
        else:
            verdict = "WIN"
            reason = "beats every peer with pooled paired-block median speedup >= 1.25, session medians >= 1.0, RSS ratio <= 2.0"
        verdict_counts[verdict] += 1
        fam = row["family"]
        family_verdict_counts.setdefault(fam, {"WIN": 0, "LOSS": 0, "TIE": 0, "UNKNOWN": 0})
        family_verdict_counts[fam][verdict] += 1
        for c in comparisons:
            peer_verdict_counts[c["peer_verdict"]] += 1
        rows_out.append({
            "row_id": rid,
            "family": row["family"],
            "op": row["op"],
            "lane": row["lane"],
            "kind": row["kind"],
            "title": row["title"],
            "focus_engine": focus,
            "engines": engines,
            "params": row.get("params", {}),
            "checks": row.get("checks", []),
            "notes": row.get("notes", ""),
            "verdict": verdict,
            "reason": reason,
            "accuracy_target": target,
            "engine_stats": entries,
            "comparisons": comparisons,
        })
        if row.get("accuracy_target"):
            at = row["accuracy_target"]
            key = (
                row["family"], row["op"], str(at["metric"]), str(at["op"]),
                float(at["tol"]), json.dumps(at.get("ref"), sort_keys=True),
            )
            if key not in target_groups:
                target_groups[key] = []
                group_order.append(key)
            target_groups[key].append({
                "row_id": rid,
                "params": row.get("params", {}),
                "engines": {
                    eng: {
                        "value": (target["engines"][eng] or {}).get("value"),
                        "passed": bool((target["engines"][eng] or {}).get("passed")),
                        "both_ok": bool(entries[eng]["both_ok"]),
                        "pooled_median_ms": entries[eng]["pooled_median_ms"],
                        "session_medians_ms": entries[eng]["session_medians_ms"],
                    }
                    for eng in engines
                },
            })

    sweeps: List[Dict[str, Any]] = []
    for key in group_order:
        family, op, metric, target_op, tol, ref_json = key
        group_rows = target_groups[key]
        all_engines: List[str] = []
        for gr in group_rows:
            for eng in gr["engines"]:
                if eng not in all_engines:
                    all_engines.append(eng)
        first_hit: Dict[str, Any] = {}
        for eng in all_engines:
            hit = None
            for gr in group_rows:
                info = gr["engines"].get(eng)
                if info and info["both_ok"] and info["passed"]:
                    hit = {
                        "row_id": gr["row_id"],
                        "pooled_median_ms": info["pooled_median_ms"],
                        "value": info["value"],
                    }
                    break
            first_hit[eng] = hit
        sweeps.append({
            "family": family,
            "op": op,
            "target": {
                "metric": metric,
                "op": target_op,
                "tol": tol,
                "ref": json.loads(ref_json),
            },
            "engines": all_engines,
            "rows": group_rows,
            "first_hit": first_hit,
        })

    status_counts = {"session1": {}, "session2": {}}
    for session in (1, 2):
        counts = {s: 0 for s in C.STATUSES}
        for (rid, eng), item in sdata[session].items():
            st = item["cell"].get("status")
            counts[st] = counts.get(st, 0) + 1
        status_counts[f"session{session}"] = counts

    return {
        "schema": C.SCHEMA_SCORECARD,
        "protocol_version": C.PROTOCOL_VERSION,
        "manifest_sha256": mhash,
        "manifest_created_utc": manifest.get("created_utc"),
        "generated_utc": utc_now(),
        "validation_ok": True,
        "verdict_rule": manifest["methodology"]["verdict_rule"],
        "thresholds": {
            "win_speedup": C.WIN_SPEEDUP,
            "loss_speedup": 0.8,
            "memory_regression_ratio": C.MEMORY_REGRESSION_RATIO,
            "speedup_definition": "peer_time / focus_time from paired block medians (ratio > 1 means focus is faster)",
        },
        "summary": {
            "n_rows": len(rows_out),
            "verdict_counts": verdict_counts,
            "family_verdict_counts": family_verdict_counts,
            "peer_verdict_counts": peer_verdict_counts,
            "n_peer_comparisons": sum(peer_verdict_counts.values()),
            "session_status_counts": status_counts,
        },
        "rows": rows_out,
        "accuracy_sweeps": sweeps,
        "known_limitations": manifest.get("methodology", {}).get("limitations", []),
        "known_not_measured": [
            {"row_id": r["id"], "note": r.get("notes", "")}
            for r in manifest["workloads"] if "not measured" in str(r.get("notes", "")).lower()
        ],
    }


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def _md(x: Any) -> str:
    return str(x).replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def _fmt(x: Any, fmt: str = ".2f") -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if _is_num(x):
        return format(float(x), fmt)
    return _md(x)


def _fmt_ms(x: Any) -> str:
    return _fmt(x, ".3f")


def _fmt_sp(x: Any) -> str:
    return _fmt(x, ".2f")


def _render_row_block(row: Dict[str, Any], lines: List[str], level: int = 3) -> None:
    hashes = "#" * level
    lines.append(f"{hashes} `{row['row_id']}` — {_md(row['title'])}")
    lines.append("")
    focus = row["focus_engine"]
    lines.append(
        f"- **Verdict: {row['verdict']}** — {_md(row['reason'])}"
    )
    lines.append(
        f"- Focus engine: `{focus}` · Family: `{row['family']}` · Op: `{row['op']}` · "
        f"Lane: `{row['lane']}` · Kind: `{row['kind']}` · Engines: {', '.join('`%s`' % e for e in row['engines'])}"
    )
    if row.get("notes"):
        lines.append(f"- Timed scope / notes: {_md(row['notes'])}")
    target = row.get("accuracy_target")
    if target:
        parts = []
        for eng in row["engines"]:
            t = target["engines"].get(eng)
            if t:
                parts.append(
                    f"`{eng}`: {t.get('metric')}={_fmt(t.get('value'), '.6g')} "
                    f"({'PASS' if t.get('passed') else 'FAIL'} vs {target['op']} {target['tol']})"
                )
        lines.append("- Accuracy target: " + "; ".join(parts))
    lines.append("")
    header = (
        "| Engine | Focus | S1 status | S2 status | S1 median (ms) | S2 median (ms) | "
        "Pooled median (ms) | Peak RSS median (MB) | Correctness | Target | "
        "Pooled speedup vs focus (S1 / S2) | Peer verdict |"
    )
    lines.append(header)
    lines.append("|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|")
    comp_by_peer = {c["peer"]: c for c in row["comparisons"]}
    for eng in row["engines"]:
        e = row["engine_stats"][eng]
        s1 = e["session1"]
        s2 = e["session2"]
        target_txt = ""
        if target:
            t = target["engines"].get(eng)
            target_txt = "PASS" if (t and t.get("passed")) else "FAIL"
        corr_txt = "PASS" if e["both_ok"] else "FAIL"
        if eng == focus:
            sp_txt = "— (focus)"
            v_txt = row["verdict"]
        else:
            c = comp_by_peer.get(eng)
            if c and c.get("pooled_speedup") is not None:
                sp_txt = (
                    f"{_fmt_sp(c['pooled_speedup'])}× "
                    f"({_fmt_sp(c.get('session1_speedup'))} / {_fmt_sp(c.get('session2_speedup'))})"
                )
            else:
                sp_txt = "—"
            v_txt = c["peer_verdict"] if c else "—"
        lines.append(
            f"| `{eng}` | {'yes' if eng == focus else 'no'} | {s1['status']} | {s2['status']} | "
            f"{_fmt_ms(s1['median_ms'])} | {_fmt_ms(s2['median_ms'])} | {_fmt_ms(e['pooled_median_ms'])} | "
            f"{_fmt(e['peak_rss_mb_median'], '.1f')} | {corr_txt} | {target_txt} | {sp_txt} | {v_txt} |"
        )
    lines.append("")
    if row["comparisons"]:
        for c in row["comparisons"]:
            lines.append(
                f"- vs `{c['peer']}`: **{c['peer_verdict']}** — {_md(c['reason'])}; "
                f"block speedups S1 {[_fmt_sp(x) for x in c['block_speedups']['session1']]} / "
                f"S2 {[_fmt_sp(x) for x in c['block_speedups']['session2']]}; "
                f"focus/peer peak RSS median = {_fmt(c.get('focus_over_peer_rss_ratio'), '.2f')}×"
            )
    # non-ok details
    for eng in row["engines"]:
        e = row["engine_stats"][eng]
        if e["both_ok"]:
            continue
        for sk in ("session1", "session2"):
            st = e[sk]["status"]
            if st != "ok":
                err = e["errors"].get(sk) or ""
                lines.append(f"- Non-ok `{eng}` {sk}: `{st}` — {_md(str(err)[:500])}")
    lines.append("")


def render_report(manifest: Dict[str, Any], validation: Dict[str, Any], scorecard: Dict[str, Any]) -> str:
    lines: List[str] = []
    w = lines.append
    w("# Superfermion 0.1.31 Head-to-Head Tensor-Network Benchmark Report")
    w("")
    w(f"- Generated (UTC): `{scorecard['generated_utc']}`")
    w(f"- Protocol: `{C.PROTOCOL_VERSION}` · Manifest SHA-256: `{scorecard['manifest_sha256']}`")
    env = manifest.get("environment", {})
    w(
        f"- Superfermion version: `{env.get('superfermion_version')}` · Python: `{env.get('python_exe')}` · "
        f"Julia: `{env.get('julia_exe')}`"
    )
    w(
        f"- Raw data: `results/session1.jsonl`, `results/session2.jsonl` · "
        f"Validation: `results/validation_report.json` (ok={validation['ok']}, "
        f"problems={len(validation['problems'])}, warnings={len(validation['warnings'])}) · "
        f"Scorecard: `results/scorecard.json`"
    )
    w("")

    # Verdict summary
    w("## Verdict summary")
    w("")
    vc = scorecard["summary"]["verdict_counts"]
    w("| Verdict | Rows |")
    w("|---|---:|")
    for k in ("WIN", "LOSS", "TIE", "UNKNOWN"):
        w(f"| {k} | {vc.get(k, 0)} |")
    w(f"| **Total** | **{scorecard['summary']['n_rows']}** |")
    w("")
    kind_order: List[str] = []
    kind_counts: Dict[str, Dict[str, int]] = {}
    for r in scorecard["rows"]:
        k = r["kind"]
        if k not in kind_counts:
            kind_counts[k] = {v: 0 for v in ("WIN", "LOSS", "TIE", "UNKNOWN")}
            kind_order.append(k)
        kind_counts[k][r["verdict"]] = kind_counts[k].get(r["verdict"], 0) + 1
    w("By row kind:")
    w("")
    w("| Kind | WIN | LOSS | TIE | UNKNOWN | Rows |")
    w("|---|---:|---:|---:|---:|---:|")
    for k in kind_order:
        c = kind_counts[k]
        w(f"| {k} | {c['WIN']} | {c['LOSS']} | {c['TIE']} | {c['UNKNOWN']} | {sum(c.values())} |")
    w("")
    w("By family:")
    w("")
    w("| Family | WIN | LOSS | TIE | UNKNOWN | Rows |")
    w("|---|---:|---:|---:|---:|---:|")
    for fam, counts in scorecard["summary"]["family_verdict_counts"].items():
        tot = sum(counts.values())
        w(
            f"| {fam} | {counts.get('WIN', 0)} | {counts.get('LOSS', 0)} | "
            f"{counts.get('TIE', 0)} | {counts.get('UNKNOWN', 0)} | {tot} |"
        )
    w("")
    pvc = scorecard["summary"]["peer_verdict_counts"]
    w(
        f"Peer comparisons ({scorecard['summary']['n_peer_comparisons']} total): "
        + ", ".join(f"{k}={pvc.get(k, 0)}" for k in ("WIN", "LOSS", "TIE", "UNKNOWN"))
    )
    w("")
    w(
        "`WIN` means pooled paired-block median speedup (peer_time / focus_time) ≥ 1.25 with "
        "each-session median ≥ 1.0, correctness passed in both sessions, and focus/peer peak RSS ratio ≤ 2.0. "
        "`LOSS` means pooled speedup ≤ 0.8. `TIE` means within ±25% or mixed session signs. "
        "`UNKNOWN` covers solo rows, rows where the focus or a peer was not ok in both sessions, "
        "memory-blocked wins, and incomplete comparisons. Errors/timeouts/not-offered are never timed wins."
    )
    w("")

    # Methodology
    meth = manifest.get("methodology", {})
    w("## Methodology")
    w("")
    w(f"- **Statevector convention**: {meth.get('statevector_convention')}.")
    w(f"- **Timing**: {meth.get('timing')} Each row's timed scope is listed in its notes; "
      "dense/TVD metrics and transition overheads are timed only where the row states so.")
    w(f"- **Process isolation**: {meth.get('process_isolation')}. External peak working set is sampled "
      "with psutil and combined with worker-reported peak RSS (max wins).")
    w(f"- **Threading**: {meth.get('threading')} (`{env.get('pinned_env')}`).")
    w(f"- **Correctness gate**: {meth.get('correctness_gate')}. Every stored validate/warmup/sample "
      "metric is re-evaluated centrally by `report.py` against the manifest checks during validation.")
    w(f"- **Counterbalancing**: {meth.get('counterbalancing')}.")
    w(f"- **Warmups / blocks**: {meth.get('warmup_runs_per_cell')}; {meth.get('blocks')} per session; "
      "two full sessions; the final score uses paired block medians pooled across both sessions.")
    w(f"- **Budget**: {meth.get('budget')}.")
    vr = meth.get("verdict_rule", {})
    w(f"- **Verdict rule**: WIN = {vr.get('win')}; LOSS = {vr.get('loss')}; TIE = {vr.get('tie')}; "
      f"solo = {vr.get('solo')}.")
    w(f"- **Accuracy targets**: {meth.get('accuracy_targets')}.")
    w(f"- **Validation**: manifest SHA-256 and all `inputs_sha256` verified; both sessions must contain "
      "exactly one cell per (row, engine) with complete ABBA-ordered samples (blocks 1..k, visit order "
      "odd = manifest order, even = reversed) and matching session meta hashes/counts.")
    w("")

    # Headline table
    w("## Headline table (all rows)")
    w("")
    w("| Row | Family | Lane | Kind | Focus | Verdict | Peer comparisons: pooled speedup× (verdict) |")
    w("|---|---|---|---|---|---|---|")
    for r in scorecard["rows"]:
        if r["comparisons"]:
            peers_txt = "; ".join(
                f"`{c['peer']}` {_fmt_sp(c['pooled_speedup'])}× ({c['peer_verdict']})"
                for c in r["comparisons"]
            )
        else:
            peers_txt = "solo (no peer engine)"
        w(
            f"| `{r['row_id']}` | {r['family']} | {r['lane']} | {r['kind']} | `{r['focus_engine']}` | "
            f"**{r['verdict']}** | {peers_txt} |"
        )
    w("")
    w("Speedup× is `peer_time / focus_time` from paired block medians (>1 means Superfermion is faster).")
    w("")

    # Per-family results
    family_titles = {
        "mps": "MPS (native, additive Python, bond/TVD sweeps)",
        "mpo": "MPO (specialized and generic builders)",
        "ttn": "TTN (native and generic contraction)",
        "peps2d": "PEPS 2D (native grids, circuits, generic contraction)",
        "peps3d": "PEPS 3D (solo native + generic contraction)",
        "mera": "MERA (native, solo/dense, generic contraction)",
        "mcm": "Mid-circuit measurement / feed-forward",
    }
    fams = []
    for r in scorecard["rows"]:
        if r["family"] not in fams:
            fams.append(r["family"])
    for fam in fams:
        w(f"## Family: {family_titles.get(fam, fam)}")
        w("")
        for r in scorecard["rows"]:
            if r["family"] == fam:
                _render_row_block(r, lines, level=3)

    # Accuracy targets / time-to-target
    w("## Accuracy targets and time-to-target")
    w("")
    w(
        "Bond-cap sweep rows (`kind=accuracy_sweep`) characterize accuracy at intermediate caps; "
        "where the cap is physically lossy the per-row notes document the relaxed state-retention check, "
        "while exact rows still require norm_sq=1 within 1e-5. Sweep rows remain in the headline verdict "
        "counts under the same pre-registered rule, and their timings are the same two-session ABBA "
        "paired-block medians as performance rows."
    )
    w("")
    if not scorecard["accuracy_sweeps"]:
        w("No accuracy-target rows were scored.")
        w("")
    for g in scorecard["accuracy_sweeps"]:
        t = g["target"]
        w(
            f"### Group `{g['family']}/{g['op']}` — target: `{t['metric']}` {t['op']} {t['tol']}"
            + (f" (ref {t['ref']!r})" if t.get("ref") is not None else "")
        )
        w("")
        w("| Row | Engine | Metric value | Target | Both sessions ok | Pooled median (ms) |")
        w("|---|---|---:|---|---|---:|")
        for gr in g["rows"]:
            for eng in g["engines"]:
                info = gr["engines"].get(eng)
                if not info:
                    continue
                w(
                    f"| `{gr['row_id']}` | `{eng}` | {_fmt(info['value'], '.6g')} | "
                    f"{'PASS' if info['passed'] else 'FAIL'} | {_fmt(info['both_ok'])} | "
                    f"{_fmt_ms(info['pooled_median_ms'])} |"
                )
        w("")
        w("First passing row per engine (time-to-target):")
        w("")
        w("| Engine | First passing row | Metric value | Pooled median (ms) |")
        w("|---|---|---:|---:|")
        for eng in g["engines"]:
            hit = g["first_hit"].get(eng)
            if hit:
                w(
                    f"| `{eng}` | `{hit['row_id']}` | {_fmt(hit['value'], '.6g')} | "
                    f"{_fmt_ms(hit['pooled_median_ms'])} |"
                )
            else:
                w(f"| `{eng}` | none | — | — |")
        w("")

    # Generic contraction summary
    gen_rows = [r for r in scorecard["rows"] if r["lane"] == "generic_contraction"]
    w("## Generic labeled contraction lane")
    w("")
    w(
        "| Row | Network | Focus | Focus pooled median (ms) | Peer speedups | Verdict |"
    )
    w("|---|---|---|---:|---|---|")
    for r in gen_rows:
        net = r.get("params", {}).get("network", "")
        peers = "; ".join(
            f"`{c['peer']}` {_fmt_sp(c['pooled_speedup'])}× ({c['peer_verdict']})"
            for c in r["comparisons"]
        ) or "—"
        w(
            f"| `{r['row_id']}` | {r['family']}/{net} | `{r['focus_engine']}` | "
            f"{_fmt_ms(r['engine_stats'][r['focus_engine']]['pooled_median_ms'])} | {peers} | **{r['verdict']}** |"
        )
    w("")

    # Solo
    solo_rows = [r for r in scorecard["rows"] if len(r["comparisons"]) == 0]
    w("## Solo measurements (not wins)")
    w("")
    if not solo_rows:
        w("No solo rows.")
    else:
        w("| Row | Focus | Pooled median (ms) | Peak RSS median (MB) | Correctness | Note |")
        w("|---|---|---:|---:|---|---|")
        for r in solo_rows:
            e = r["engine_stats"][r["focus_engine"]]
            w(
                f"| `{r['row_id']}` | `{r['focus_engine']}` | {_fmt_ms(e['pooled_median_ms'])} | "
                f"{_fmt(e['peak_rss_mb_median'], '.1f')} | {'PASS' if e['both_ok'] else 'FAIL'} | "
                f"{_md(r['notes'][:160])} |"
            )
        w("")
        w("Solo rows have no peer engine in this matrix and are reported as `UNKNOWN`, never as wins.")
    w("")

    # Not measured / errors / not offered
    w("## Not measured, not offered, and failed cells")
    w("")
    lines.append("Non-ok cell outcomes across both sessions (errors, wall-timeouts `over_budget`, and `not_offered`):")
    w("")
    w("| Row | Engine | Session 1 | Session 2 | Reason (truncated) |")
    w("|---|---|---|---|---|")
    any_nonok = False
    for r in scorecard["rows"]:
        for eng in r["engines"]:
            e = r["engine_stats"][eng]
            st1, st2 = e["statuses"]["session1"], e["statuses"]["session2"]
            if st1 == "ok" and st2 == "ok":
                continue
            any_nonok = True
            reasons = []
            for sk in ("session1", "session2"):
                if e[sk]["status"] != "ok":
                    reasons.append(str(e["errors"].get(sk) or ""))
            reason = " | ".join(x for x in reasons if x)
            w(f"| `{r['row_id']}` | `{eng}` | {st1} | {st2} | {_md(reason[:400])} |")
    if not any_nonok:
        w("| — | — | — | — | none |")
    w("")
    if scorecard.get("known_not_measured"):
        w("Pre-registered scope exclusions / not-measured notes:")
        w("")
        for item in scorecard["known_not_measured"]:
            w(f"- `{item['row_id']}`: {_md(item['note'])}")
        w("")

    # Limitations
    w("## Limitations")
    w("")
    for lim in scorecard.get("known_limitations", []):
        w(f"- {_md(lim)}")
    w(
        "- Measurements are from a single shared Windows machine with pinned single-thread libraries; "
        "absolute milliseconds may vary across runs, while verdicts rely on paired block medians across two sessions."
    )
    w(
        "- Per-engine timing scopes are specified in each row's notes (e.g., ITensor MPO build includes OpSum "
        "assembly; ITensor MPS expectation uses apply-Z + inner; generic contraction includes framework tensor "
        "construction; MCM includes fresh circuit/qnode construction + run + counts/sample retrieval)."
    )
    w("")

    # Reproduction
    w("## Reproduction")
    w("")
    w("```powershell")
    w(r"cd c:\Users\ASUS\OneDrive\Desktop\sfdocs\superfermion\benchmarks\tensor_networks_head_to_head")
    w(r"D:\sf_bench_venv\Scripts\python.exe prepare_inputs.py")
    w(r"D:\sf_bench_venv\Scripts\python.exe run_head_to_head.py --session all")
    w(r"D:\sf_bench_venv\Scripts\python.exe report.py")
    w("```")
    w("")
    w(
        "Raw records: `results/session1.jsonl`, `results/session2.jsonl`, metas `results/session{1,2}_meta.json`, "
        "worker logs `results/logs/session{1,2}/`, validation `results/validation_report.json`, "
        "scorecard `results/scorecard.json`."
    )
    w("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Validate sessions and generate scorecard/report.")
    ap.add_argument("--results-dir", default=str(C.RESULTS_DIR))
    args = ap.parse_args(argv)

    manifest = C.load_json(C.MANIFEST_PATH)
    mhash = C.manifest_hash(manifest)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    validation, sdata = validate_all(manifest, mhash, results_dir)
    validation_path = results_dir / "validation_report.json"
    C.save_json(validation_path, validation)
    print(
        f"[report] validation ok={validation['ok']} problems={len(validation['problems'])} "
        f"warnings={len(validation['warnings'])} -> {validation_path}",
        flush=True,
    )
    if not validation["ok"]:
        for p in validation["problems"][:80]:
            print("  PROBLEM:", p, file=sys.stderr)
        if len(validation["problems"]) > 80:
            print(f"  ... and {len(validation['problems']) - 80} more problems", file=sys.stderr)
        print("[report] aborting: validation failed, scorecard not written", file=sys.stderr)
        return 1

    scorecard = build_scorecard(manifest, mhash, sdata)
    scorecard_path = results_dir / "scorecard.json"
    C.save_json(scorecard_path, scorecard)
    print(f"[report] wrote {scorecard_path}", flush=True)

    md = render_report(manifest, validation, scorecard)
    report_path = results_dir / "report.md"
    report_path.write_text(md, encoding="utf-8", newline="\n")
    print(f"[report] wrote {report_path}", flush=True)

    vc = scorecard["summary"]["verdict_counts"]
    print(
        "[report] verdicts: "
        + ", ".join(f"{k}={vc.get(k, 0)}" for k in ("WIN", "LOSS", "TIE", "UNKNOWN")),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
