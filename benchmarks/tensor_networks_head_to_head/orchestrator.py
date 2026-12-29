"""Session orchestrator for the head-to-head tensor-network benchmark.

Runs one full session over the pre-registered manifest:

* fresh worker subprocess per (engine, cell, session);
* all workers of a row are spawned before validation; validate + warmups run
  before any timed sample (correctness checked centrally);
* ABBA counterbalanced blocks: odd blocks in manifest engine order, even blocks
  in reverse order; ``samples_per_visit`` consecutive samples per visit;
* per-sample wall timeout kills the worker (status ``over_budget``);
* OS peak RSS captured externally with psutil (plus worker-reported peak);
* every record is appended immediately as canonical JSONL (flush + fsync).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import common as C

JULIA_ENGINES = {"itensor", "itensor_ttn"}
META_SCHEMA = "sf-tn-h2h-session-meta-v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class WorkerError(RuntimeError):
    """Worker died, spoke an invalid protocol, or failed to spawn."""


class WorkerTimeout(WorkerError):
    """A worker command exceeded its wall-clock budget and was killed."""

    def __init__(self, msg: str, peak_rss_mb: Optional[float] = None):
        super().__init__(msg)
        self.peak_rss_mb = peak_rss_mb


def verify_inputs_dir(manifest: Dict[str, Any], inputs_dir: Path) -> Tuple[bool, List[str]]:
    problems: List[str] = []
    table = manifest.get("inputs_sha256", {})
    for rel, expected in table.items():
        path = Path(inputs_dir) / rel
        if not path.is_file():
            problems.append(f"missing input file {rel}")
            continue
        actual = C.sha256_file(path)
        if actual != expected:
            problems.append(f"sha256 mismatch for {rel}: {actual} != {expected}")
    return (len(problems) == 0), problems


def _finite_positive(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)) and float(value) > 0.0:
        return float(value)
    return None


# ---------------------------------------------------------------------------
# Worker process wrapper (JSON-lines over stdin/stdout)
# ---------------------------------------------------------------------------

class WorkerProc:
    """One fresh worker subprocess speaking the @@BENCH@@ JSON-lines protocol."""

    def __init__(self, engine: str, inputs_dir: Path, log_path: Path):
        self.engine = str(engine)
        self.inputs_dir = Path(inputs_dir)
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.log_path.unlink()
        except FileNotFoundError:
            pass
        self._stderr_fh = open(self.log_path, "w", encoding="utf-8", errors="replace")
        self._log_lock = threading.Lock()
        self._next_id = 0
        self._dead = False
        self.peak_rss_mb: Optional[float] = None
        self.proc: Optional[subprocess.Popen] = None
        self._reader: Optional[threading.Thread] = None
        self._q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()

        env = os.environ.copy()
        env.update(C.PINNED_ENV)
        try:
            Path(C.TMP_DIR).mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

        if self.engine in JULIA_ENGINES:
            cmd = [
                C.JULIA_EXE,
                "--project=" + C.JULIA_PROJECT,
                "--startup-file=no",
                "--history-file=no",
                str(BENCH_DIR / "worker_julia.jl"),
                f"--engine={self.engine}",
                f"--inputs={self.inputs_dir}",
            ]
        else:
            cmd = [
                C.PYTHON_EXE,
                "-u",
                str(BENCH_DIR / "worker.py"),
                "--engine",
                self.engine,
                "--inputs",
                str(self.inputs_dir),
            ]
        self.cmd = cmd
        try:
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_fh,
                cwd=str(BENCH_DIR),
                env=env,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except Exception:
            self._stderr_fh.close()
            raise
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()

    def _log(self, text: str) -> None:
        try:
            with self._log_lock:
                with open(self.log_path, "a", encoding="utf-8", errors="replace") as fh:
                    fh.write(text + "\n")
        except Exception:
            pass

    def _capture_rss(self) -> Optional[float]:
        if self.proc is None:
            return self.peak_rss_mb
        try:
            import psutil

            p = psutil.Process(self.proc.pid)
            mi = p.memory_info()
            rss = getattr(mi, "rss", None)
            peak = getattr(mi, "peak_wset", None) or rss
            for val in (rss, peak):
                if val is None:
                    continue
                mb = float(val) / 2 ** 20
                if self.peak_rss_mb is None or mb > self.peak_rss_mb:
                    self.peak_rss_mb = mb
        except Exception:
            pass
        return self.peak_rss_mb

    def _absorb_rss(self, msg: Dict[str, Any]) -> None:
        rss = msg.get("rss")
        if isinstance(rss, dict):
            for key in ("peak_rss_mb", "rss_mb"):
                val = rss.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                    mb = float(val)
                    if mb > 0 and (self.peak_rss_mb is None or mb > self.peak_rss_mb):
                        self.peak_rss_mb = mb
        self._capture_rss()

    def _read_stdout(self) -> None:
        try:
            assert self.proc is not None and self.proc.stdout is not None
            for raw in self.proc.stdout:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                if line.startswith(C.PREFIX):
                    txt = line[len(C.PREFIX):]
                    try:
                        msg = json.loads(txt)
                    except Exception as exc:  # noqa: BLE001
                        self._log(f"[protocol] invalid JSON reply: {type(exc).__name__}: {exc}: {txt[:300]}")
                        continue
                    if isinstance(msg, dict):
                        self._q.put(msg)
                    else:
                        self._log(f"[protocol] non-object reply: {txt[:200]}")
                else:
                    self._log(f"[stdout] {line}")
        except Exception as exc:  # noqa: BLE001
            self._log(f"[reader] {type(exc).__name__}: {exc}")
        finally:
            self._q.put(None)

    def call(self, cmd: str, timeout: float, row: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if self.proc is None or self._dead:
            raise WorkerError("worker is not running")
        if self.proc.poll() is not None:
            self._dead = True
            self._capture_rss()
            raise WorkerError(f"worker exited (code={self.proc.poll()}) before command {cmd!r}")
        self._next_id += 1
        req_id = f"{self.engine}:{self._next_id}"
        req: Dict[str, Any] = {"id": req_id, "cmd": cmd}
        if row is not None:
            req["row"] = row
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write(C.canonical_json(req) + "\n")
            self.proc.stdin.flush()
        except Exception as exc:  # noqa: BLE001
            self._dead = True
            self._capture_rss()
            raise WorkerError(f"failed to write {cmd!r} request: {type(exc).__name__}: {exc}") from exc

        deadline = time.monotonic() + float(timeout)
        while True:
            now = time.monotonic()
            if now >= deadline:
                peak = self._capture_rss()
                self.terminate_now()
                raise WorkerTimeout(f"{cmd} exceeded wall timeout {timeout}s", peak_rss_mb=peak)
            try:
                msg = self._q.get(timeout=min(1.0, max(0.01, deadline - now)))
            except queue.Empty:
                self._capture_rss()
                continue
            if msg is None:
                self._dead = True
                self._capture_rss()
                raise WorkerError(
                    f"worker protocol stream closed before reply to {cmd!r} (exit={self.proc.poll()})"
                )
            if msg.get("id") != req_id:
                self._log(f"[protocol] ignoring reply with unexpected id {msg.get('id')!r}")
                continue
            if msg.get("protocol_version") != C.PROTOCOL_VERSION:
                raise WorkerError(f"protocol version mismatch: {msg.get('protocol_version')!r}")
            self._absorb_rss(msg)
            return msg

    def terminate_now(self) -> None:
        if self.proc is not None and not self._dead:
            self._capture_rss()
        self._dead = True
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.kill()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5)
            except Exception:
                pass

    def close(self) -> Optional[float]:
        if self.proc is None:
            return self.peak_rss_mb
        if self.proc.poll() is None and not self._dead:
            try:
                self.call("shutdown", timeout=15.0)
            except Exception:
                pass
        self._capture_rss()
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except Exception:
            pass
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout=10)
            except Exception:
                try:
                    self.proc.terminate()
                    self.proc.wait(timeout=3)
                except Exception:
                    try:
                        self.proc.kill()
                        self.proc.wait(timeout=3)
                    except Exception:
                        pass
        self._dead = True
        if self._reader is not None:
            try:
                self._reader.join(timeout=5)
            except Exception:
                pass
        try:
            if self.proc.stdout is not None:
                self.proc.stdout.close()
        except Exception:
            pass
        try:
            self._stderr_fh.close()
        except Exception:
            pass
        return self.peak_rss_mb


# ---------------------------------------------------------------------------
# Record helpers
# ---------------------------------------------------------------------------

def _append_record(fh, rec: Dict[str, Any]) -> None:
    text = C.canonical_json(C.sanitize(rec))
    fh.write(text + "\n")
    fh.flush()
    os.fsync(fh.fileno())


def _common_fields(row: Dict[str, Any], engine: str, session: int, mhash: str) -> Dict[str, Any]:
    return {
        "schema": C.SCHEMA_RECORD,
        "protocol_version": C.PROTOCOL_VERSION,
        "manifest_sha256": mhash,
        "session": int(session),
        "row_id": row["id"],
        "family": row["family"],
        "op": row["op"],
        "lane": row["lane"],
        "engine": engine,
        "focus_engine": row["focus_engine"],
        "is_focus": bool(engine == row["focus_engine"]),
        "title": row["title"],
    }


def _prune_incomplete_session(path: Path) -> set:
    """Keep only complete cell groups; return set of completed (row_id, engine)."""
    completed: set = set()
    if not path.exists():
        return completed
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    groups: Dict[Tuple[str, str], List[Tuple[str, Dict[str, Any]]]] = {}
    order: List[Tuple[str, str]] = []
    for ln in raw_lines:
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
        except Exception:
            continue
        if not isinstance(rec, dict) or rec.get("record_type") not in ("cell", "sample"):
            continue
        key = (str(rec.get("row_id")), str(rec.get("engine")))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append((ln, rec))
    kept: List[str] = []
    for key in order:
        recs = groups[key]
        cells = [r for _, r in recs if r.get("record_type") == "cell"]
        if len(cells) == 1 and recs[-1][1].get("record_type") == "cell":
            completed.add(key)
            kept.extend(ln for ln, _ in recs)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(ln + "\n" for ln in kept), encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return completed


# ---------------------------------------------------------------------------
# Cell state and lifecycle
# ---------------------------------------------------------------------------

class EngineCell:
    def __init__(self, row: Dict[str, Any], engine: str, session: int):
        self.row = row
        self.engine = engine
        self.session = int(session)
        self.proc: Optional[WorkerProc] = None
        self.proc_closed = False
        self.status: Optional[str] = None  # None = still alive
        self.error: Optional[str] = None
        self.engine_info: Dict[str, Any] = {}
        self.ping_rss: Optional[Dict[str, Any]] = None
        self.validate: Optional[Dict[str, Any]] = None
        self.warmups: List[Dict[str, Any]] = []
        self.samples: List[Dict[str, Any]] = []
        self.peak_rss_mb: Optional[float] = None
        self.started_utc = utc_now()
        self.finished_utc: Optional[str] = None


def _failed_phase(status: str, dt_s: Any, error: str, metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "status": status,
        "dt_s": dt_s,
        "metrics": {} if metrics is None else metrics,
        "checks_ok": False,
        "check_details": [],
        "error": error,
    }


def _phase_from_response(resp: Dict[str, Any], row: Dict[str, Any], label: str) -> Tuple[Dict[str, Any], Optional[str]]:
    """Convert a worker response into a stored phase record; return (record, fatal_error_or_None)."""
    st = str(resp.get("status", "error"))
    dt_s = resp.get("dt_s")
    metrics = resp.get("metrics") if isinstance(resp.get("metrics"), dict) else {}
    if st == "not_offered":
        err = resp.get("error") or "not offered"
        return _failed_phase("not_offered", dt_s, str(err), metrics), str(err)
    if st != "ok":
        err = resp.get("error") or f"worker status {st}"
        status = "over_budget" if st == "over_budget" else "error"
        return _failed_phase(status, dt_s, str(err), metrics), str(err)
    if not isinstance(dt_s, (int, float)) or isinstance(dt_s, bool) or not math.isfinite(float(dt_s)) or float(dt_s) < 0:
        err = f"invalid dt_s in {label} response: {dt_s!r}"
        return _failed_phase("error", dt_s, err, metrics), err
    ok, details, fail = C.evaluate_checks(row, metrics, label)
    rec = {
        "status": "ok",
        "dt_s": float(dt_s),
        "metrics": metrics,
        "checks_ok": bool(ok),
        "check_details": details,
        "error": None,
    }
    if not ok:
        err = f"{label} checks failed: {fail}"
        rec["error"] = err
        return rec, err
    return rec, None


def _close_cell_proc(cell: EngineCell) -> None:
    if cell.proc is not None and not cell.proc_closed:
        cell.proc_closed = True
        try:
            cell.proc.close()
        except Exception:
            pass


def _spawn_cell(cell: EngineCell, inputs_dir: Path, logs_dir: Path) -> None:
    log_path = logs_dir / f"{cell.row['id']}__{cell.engine}.log"
    try:
        cell.proc = WorkerProc(cell.engine, inputs_dir, log_path)
    except Exception as exc:  # noqa: BLE001
        cell.status = "error"
        cell.error = f"spawn failed: {type(exc).__name__}: {exc}"


def _ping_cell(cell: EngineCell) -> None:
    if cell.proc is None or cell.status is not None:
        return
    ping_timeout = 600.0 if cell.engine in JULIA_ENGINES else 180.0
    try:
        resp = cell.proc.call("ping", timeout=ping_timeout)
        if isinstance(resp.get("engine_info"), dict):
            cell.engine_info = resp["engine_info"]
        if isinstance(resp.get("rss"), dict):
            cell.ping_rss = resp["rss"]
        if resp.get("status") != "ok":
            cell.status = "error"
            cell.error = f"ping failed: {resp.get('error')}"
    except WorkerTimeout as exc:
        cell.status = "over_budget"
        cell.error = f"ping: {exc}"
    except Exception as exc:  # noqa: BLE001
        cell.status = "error"
        cell.error = f"ping: {exc}"


def _validate_cell(cell: EngineCell, row: Dict[str, Any]) -> None:
    if cell.proc is None or cell.status is not None:
        return
    try:
        resp = cell.proc.call("validate", timeout=float(row["warmup_timeout_s"]), row=row)
        rec, err = _phase_from_response(resp, row, "validate")
        cell.validate = rec
        if err is not None:
            cell.status = rec["status"] if rec["status"] in ("not_offered", "over_budget") else "error"
            cell.error = f"validate: {err}"
    except WorkerTimeout as exc:
        cell.status = "over_budget"
        cell.error = f"validate: {exc}"
        cell.validate = _failed_phase("over_budget", None, str(exc))
    except Exception as exc:  # noqa: BLE001
        cell.status = "error"
        cell.error = f"validate: {exc}"
        cell.validate = _failed_phase("error", None, str(exc))


def _warmup_cell(cell: EngineCell, row: Dict[str, Any]) -> None:
    if cell.proc is None or cell.status is not None:
        return
    n_warm = int(row["warmup"])
    for i in range(n_warm):
        try:
            resp = cell.proc.call("warmup", timeout=float(row["warmup_timeout_s"]))
            rec, err = _phase_from_response(resp, row, f"warmup{i}")
            rec["index"] = i
            cell.warmups.append(rec)
            if err is not None:
                cell.status = rec["status"] if rec["status"] == "over_budget" else "error"
                cell.error = f"warmup {i}: {err}"
                return
        except WorkerTimeout as exc:
            cell.status = "over_budget"
            cell.error = f"warmup {i}: {exc}"
            cell.warmups.append({"index": i, **_failed_phase("over_budget", None, str(exc))})
            return
        except Exception as exc:  # noqa: BLE001
            cell.status = "error"
            cell.error = f"warmup {i}: {exc}"
            cell.warmups.append({"index": i, **_failed_phase("error", None, str(exc))})
            return


def _drain_dead(pending: List[EngineCell]) -> None:
    for cell in pending:
        if cell.status is not None:
            _close_cell_proc(cell)


def _run_timed_blocks(pending: List[EngineCell], row: Dict[str, Any], session: int,
                      mhash: str, out_fh) -> None:
    engines_all = list(row["engines"])
    cells_by_engine = {c.engine: c for c in pending}
    blocks = int(row["blocks"])
    spv = int(row["samples_per_visit"])
    for b in range(1, blocks + 1):
        order = engines_all if (b % 2 == 1) else list(reversed(engines_all))
        for order_index, eng in enumerate(order):
            cell = cells_by_engine.get(eng)
            if cell is None or cell.status is not None or cell.proc is None:
                continue
            for si in range(spv):
                try:
                    resp = cell.proc.call("sample", timeout=float(row["timeout_s"]))
                except WorkerTimeout as exc:
                    cell.status = "over_budget"
                    cell.error = f"block {b} sample {si}: {exc}"
                    _close_cell_proc(cell)
                    break
                except Exception as exc:  # noqa: BLE001
                    cell.status = "error"
                    cell.error = f"block {b} sample {si}: {exc}"
                    _close_cell_proc(cell)
                    break
                st = str(resp.get("status", "error"))
                if st != "ok":
                    cell.status = "over_budget" if st == "over_budget" else "error"
                    cell.error = f"block {b} sample {si}: {resp.get('error') or st}"
                    _close_cell_proc(cell)
                    break
                dt_s = resp.get("dt_s")
                if (
                    not isinstance(dt_s, (int, float))
                    or isinstance(dt_s, bool)
                    or not math.isfinite(float(dt_s))
                    or float(dt_s) < 0
                ):
                    cell.status = "error"
                    cell.error = f"block {b} sample {si}: invalid dt_s {dt_s!r}"
                    _close_cell_proc(cell)
                    break
                metrics = resp.get("metrics") if isinstance(resp.get("metrics"), dict) else {}
                ok, details, fail = C.evaluate_checks(row, metrics, "sample")
                rss = resp.get("rss") if isinstance(resp.get("rss"), dict) else {}
                rec = {
                    **_common_fields(row, cell.engine, session, mhash),
                    "record_type": "sample",
                    "block": int(b),
                    "order_index": int(order_index),
                    "sample_index": int(si),
                    "status": "ok",
                    "dt_s": float(dt_s),
                    "metrics": metrics,
                    "checks_ok": bool(ok),
                    "check_details": details,
                    "error": None,
                    "rss_mb": rss.get("rss_mb"),
                    "peak_rss_mb": rss.get("peak_rss_mb"),
                    "timestamp_utc": utc_now(),
                }
                _append_record(out_fh, rec)
                cell.samples.append(rec)
                if not ok:
                    cell.status = "error"
                    cell.error = f"block {b} sample {si} checks failed: {fail}"
                    _close_cell_proc(cell)
                    break


def _finalize_cell(cell: EngineCell, row: Dict[str, Any], session: int, mhash: str, out_fh) -> None:
    _close_cell_proc(cell)
    peaks: List[float] = []
    if cell.proc is not None:
        p = _finite_positive(cell.proc.peak_rss_mb)
        if p is not None:
            peaks.append(p)
    if isinstance(cell.ping_rss, dict):
        for k in ("peak_rss_mb", "rss_mb"):
            p = _finite_positive(cell.ping_rss.get(k))
            if p is not None:
                peaks.append(p)
    for s in cell.samples:
        for k in ("peak_rss_mb", "rss_mb"):
            p = _finite_positive(s.get(k))
            if p is not None:
                peaks.append(p)
    cell.peak_rss_mb = max(peaks) if peaks else None
    if cell.status is None:
        cell.status = "ok"
    if cell.validate is None:
        cell.validate = _failed_phase("error", None, cell.error or "not validated")

    expected = int(row["blocks"]) * int(row["samples_per_visit"])
    n_warm = len(cell.warmups)
    n_timed = len(cell.samples)
    n_ok = sum(1 for s in cell.samples if s.get("checks_ok"))
    validate_ok = bool(cell.validate.get("status") == "ok" and cell.validate.get("checks_ok") is True)
    warmups_ok = bool(
        n_warm == int(row["warmup"])
        and all(w.get("status") == "ok" and w.get("checks_ok") is True for w in cell.warmups)
    )
    samples_ok = bool(n_timed == expected and n_ok == expected)
    correctness_passed = bool(cell.status == "ok" and validate_ok and warmups_ok and samples_ok)
    if cell.status == "ok" and not correctness_passed:
        cell.status = "error"
        cell.error = cell.error or "internal: incomplete or unverified measurements"
    cell.finished_utc = utc_now()

    cell_rec = {
        **_common_fields(row, cell.engine, session, mhash),
        "record_type": "cell",
        "status": cell.status,
        "error": cell.error,
        "validate": cell.validate,
        "warmups": cell.warmups,
        "n_warmup": n_warm,
        "n_timed_samples": n_timed,
        "n_samples_ok": n_ok,
        "timed_samples_expected": expected,
        "blocks": int(row["blocks"]),
        "samples_per_visit": int(row["samples_per_visit"]),
        "correctness_passed": correctness_passed,
        "peak_rss_mb": cell.peak_rss_mb,
        "engine_info": cell.engine_info,
        "ping_rss": cell.ping_rss,
        "started_utc": cell.started_utc,
        "finished_utc": cell.finished_utc,
    }
    _append_record(out_fh, cell_rec)

    dt_ok = [float(s["dt_s"]) for s in cell.samples if s.get("checks_ok")]
    med_ms = statistics.median(dt_ok) * 1e3 if dt_ok else None
    print(
        f"[session {session}] {row['id']} | {cell.engine}: {cell.status} "
        f"samples={n_ok}/{expected} warmups={n_warm} "
        f"median_ms={('%.3f' % med_ms) if med_ms is not None else 'n/a'} "
        f"peak_rss_mb={('%.1f' % cell.peak_rss_mb) if cell.peak_rss_mb else 'n/a'}"
        + (f" error={cell.error[:160]}" if cell.error else ""),
        flush=True,
    )


def _run_row_cells(row: Dict[str, Any], pending: List[EngineCell], session: int, mhash: str,
                   inputs_dir: Path, logs_dir: Path, out_fh) -> None:
    for cell in pending:
        _spawn_cell(cell, inputs_dir, logs_dir)
    for cell in pending:
        _ping_cell(cell)
    _drain_dead(pending)
    for cell in pending:
        _validate_cell(cell, row)
    _drain_dead(pending)
    for cell in pending:
        _warmup_cell(cell, row)
    _drain_dead(pending)
    _run_timed_blocks(pending, row, session, mhash, out_fh)
    for cell in pending:
        _finalize_cell(cell, row, session, mhash, out_fh)


# ---------------------------------------------------------------------------
# Meta + main
# ---------------------------------------------------------------------------

def _write_session_meta(meta_path: Path, session: int, mhash: str, jsonl_path: Path,
                        started_utc: str, rows_filter: str, engines_filter: str) -> None:
    status_counts: Dict[str, int] = {s: 0 for s in C.STATUSES}
    n_records = 0
    n_cells = 0
    n_samples = 0
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            rec = json.loads(ln)
            n_records += 1
            if rec.get("record_type") == "cell":
                n_cells += 1
                st = str(rec.get("status"))
                status_counts[st] = status_counts.get(st, 0) + 1
            elif rec.get("record_type") == "sample":
                n_samples += 1
    meta = {
        "schema": META_SCHEMA,
        "protocol_version": C.PROTOCOL_VERSION,
        "session": int(session),
        "manifest_sha256": mhash,
        "records_file": jsonl_path.name,
        "records_sha256": C.sha256_file(jsonl_path),
        "n_records": n_records,
        "n_cells": n_cells,
        "n_samples": n_samples,
        "status_counts": status_counts,
        "rows_filter": rows_filter,
        "engines_filter": engines_filter,
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "platform": C.platform_info(),
        "pinned_env": C.PINNED_ENV,
        "python_exe": C.PYTHON_EXE,
        "julia_exe": C.JULIA_EXE,
    }
    C.save_json(meta_path, meta)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run one benchmark session (ABBA, fresh workers).")
    ap.add_argument("--session", type=int, choices=(1, 2), required=True)
    ap.add_argument("--rows", default="", help="comma-separated manifest row ids (default: all)")
    ap.add_argument("--engines", default="", help="comma-separated engine filter (default: all in row)")
    ap.add_argument("--inputs", default=str(C.INPUTS_DIR))
    ap.add_argument("--results-dir", default=str(C.RESULTS_DIR))
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--resume", action="store_true", help="keep completed cells and continue")
    grp.add_argument("--force", action="store_true", help="truncate existing session output")
    args = ap.parse_args(argv)

    manifest = C.load_json(C.MANIFEST_PATH)
    if manifest.get("schema") != C.SCHEMA_MANIFEST:
        print(f"[fatal] unexpected manifest schema: {manifest.get('schema')!r}", file=sys.stderr)
        return 2
    if manifest.get("protocol_version") != C.PROTOCOL_VERSION:
        print(f"[fatal] protocol version mismatch: {manifest.get('protocol_version')!r}", file=sys.stderr)
        return 2
    mhash = C.manifest_hash(manifest)
    if mhash != manifest.get("manifest_sha256"):
        print(
            f"[fatal] manifest hash mismatch: computed {mhash} != stored {manifest.get('manifest_sha256')}",
            file=sys.stderr,
        )
        return 2
    inputs_dir = Path(args.inputs).resolve()
    inputs_ok, input_problems = verify_inputs_dir(manifest, inputs_dir)
    if not inputs_ok:
        print("[fatal] prepared inputs failed verification:", file=sys.stderr)
        for p in input_problems:
            print("  -", p, file=sys.stderr)
        return 2

    rows_by_id = {r["id"]: r for r in manifest["workloads"]}
    row_ids = [r["id"] for r in manifest["workloads"]]
    if args.rows.strip():
        row_ids = [x.strip() for x in args.rows.split(",") if x.strip()]
        unknown = [rid for rid in row_ids if rid not in rows_by_id]
        if unknown:
            print(f"[fatal] unknown row ids: {unknown}", file=sys.stderr)
            return 2
    engines_filter = [x.strip() for x in args.engines.split(",") if x.strip()]
    engines_filter_set = set(engines_filter)

    session = int(args.session)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = results_dir / "logs" / f"session{session}"
    logs_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = results_dir / f"session{session}.jsonl"
    meta_path = results_dir / f"session{session}_meta.json"

    completed: set = set()
    if jsonl_path.exists() and jsonl_path.stat().st_size > 0:
        if args.resume:
            completed = _prune_incomplete_session(jsonl_path)
            if completed:
                print(f"[resume] session {session}: {len(completed)} completed cells kept", flush=True)
        elif args.force:
            pass
        else:
            print(f"[fatal] {jsonl_path} already exists; use --resume or --force", file=sys.stderr)
            return 2
    if args.force or not jsonl_path.exists():
        jsonl_path.write_text("", encoding="utf-8")
    try:
        meta_path.unlink()
    except FileNotFoundError:
        pass

    started_utc = utc_now()
    print(
        f"[orchestrator] session {session} manifest={mhash[:12]} rows={len(row_ids)} "
        f"resume={args.resume} force={args.force}",
        flush=True,
    )

    with open(jsonl_path, "a", encoding="utf-8", newline="\n") as out_fh:
        for row in (rows_by_id[rid] for rid in row_ids):
            engines = list(row["engines"])
            if engines_filter_set:
                engines = [e for e in engines if e in engines_filter_set]
            if not engines:
                continue
            pending = [
                EngineCell(row, eng, session)
                for eng in engines
                if (row["id"], eng) not in completed
            ]
            if not pending:
                print(f"[session {session}] {row['id']}: all selected cells already complete (resume)", flush=True)
                continue
            try:
                _run_row_cells(row, pending, session, mhash, inputs_dir, logs_dir, out_fh)
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[error] row {row['id']} aborted unexpectedly: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                for cell in pending:
                    if cell.proc is not None:
                        try:
                            cell.proc.terminate_now()
                            cell.proc.close()
                        except Exception:
                            pass
                raise
            print(f"[session {session}] {row['id']}: row complete", flush=True)

    _write_session_meta(meta_path, session, mhash, jsonl_path, started_utc, args.rows.strip(), args.engines.strip())
    print(f"[orchestrator] session {session} done -> {jsonl_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
