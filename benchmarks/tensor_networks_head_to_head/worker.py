"""Fresh-subprocess benchmark worker for Python engines (JSON-lines protocol).

Protocol: commands arrive on stdin as JSON objects; responses are written to
the original stdout as a single ``@@BENCH@@``-prefixed JSON line. All other
stdout/stderr output is diagnostic and captured by the orchestrator log.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
for p in (str(BENCH_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import common as C
import handlers as H


def _status_from_exc(exc: Exception) -> str:
    if isinstance(exc, H.NotOffered):
        return "not_offered"
    return "error"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--inputs", default=str(C.INPUTS_DIR))
    args = ap.parse_args()

    engine = str(args.engine)
    inputs_dir = Path(args.inputs)

    proto = sys.stdout
    sys.stdout = sys.stderr  # keep protocol channel clean

    def log(msg: str) -> None:
        print(f"[worker {engine}] {msg}", file=sys.stderr, flush=True)

    handler = None
    row = None

    def emit(req_id, cmd: str, status: str, *, dt_s=None, metrics=None, error=None, extra=None) -> None:
        payload = {
            "protocol_version": C.PROTOCOL_VERSION,
            "id": req_id,
            "cmd": cmd,
            "engine": engine,
            "ok": status == "ok",
            "status": status,
            "dt_s": None if dt_s is None else float(dt_s),
            "metrics": {} if metrics is None else metrics,
            "error": error,
            "rss": C.rss_info(),
        }
        if extra:
            payload.update(extra)
        try:
            text = C.canonical_json(C.sanitize(payload))
        except Exception as exc:  # never lose the response on serialization issues
            fallback = {
                "protocol_version": C.PROTOCOL_VERSION,
                "id": req_id if isinstance(req_id, (str, int, float)) or req_id is None else str(req_id),
                "cmd": cmd,
                "engine": engine,
                "ok": False,
                "status": "error",
                "dt_s": None,
                "metrics": {},
                "error": f"response serialization failed: {type(exc).__name__}: {exc}",
                "rss": C.rss_info(),
            }
            text = C.canonical_json(fallback)
        proto.write(C.PREFIX + text + "\n")
        proto.flush()

    def safe_metrics(metrics):
        try:
            cleaned = C.sanitize(metrics)
            if not isinstance(cleaned, dict):
                raise TypeError("metrics must be a dict")
            return cleaned, None
        except Exception as exc:  # non-finite / unserializable metric -> error status
            return {}, f"invalid metrics: {type(exc).__name__}: {exc}"

    log(f"started inputs={inputs_dir}")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:  # noqa: BLE001
            emit(None, "parse", "error", error=f"bad request json: {exc}")
            continue
        req_id = req.get("id")
        cmd = str(req.get("cmd", ""))
        try:
            if cmd == "ping":
                emit(req_id, cmd, "ok", extra={"engine_info": H.engine_info(engine)})
            elif cmd == "validate":
                row = req["row"]
                handler = H.create_handler(engine, row, inputs_dir)
                handler.prepare()
                t0 = time.perf_counter()
                dt, metrics = handler.sample()
                dt = time.perf_counter() - t0 if dt is None else float(dt)
                cleaned, merr = safe_metrics(metrics)
                if merr is not None:
                    emit(req_id, cmd, "error", dt_s=dt, error=merr)
                else:
                    emit(req_id, cmd, "ok", dt_s=dt, metrics=cleaned)
            elif cmd in ("warmup", "sample"):
                if handler is None:
                    emit(req_id, cmd, "error", error="no validated handler")
                else:
                    dt, metrics = handler.sample()
                    cleaned, merr = safe_metrics(metrics)
                    if merr is not None:
                        emit(req_id, cmd, "error", dt_s=float(dt), error=merr)
                    else:
                        emit(req_id, cmd, "ok", dt_s=float(dt), metrics=cleaned)
            elif cmd == "shutdown":
                emit(req_id, cmd, "ok")
                break
            else:
                emit(req_id, cmd, "error", error=f"unknown command {cmd!r}")
        except Exception as exc:  # noqa: BLE001
            log(f"command {cmd!r} failed: {type(exc).__name__}: {exc}")
            traceback.print_exc(file=sys.stderr)
            emit(
                req_id,
                cmd,
                _status_from_exc(exc),
                error=f"{type(exc).__name__}: {exc}",
            )
    log("exiting")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
