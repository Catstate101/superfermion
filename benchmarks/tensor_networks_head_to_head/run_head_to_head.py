"""Top-level runner: run session(s) then validate and render the report."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import List

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import common as C


def _run(cmd: List[str], env: dict) -> int:
    print("[run]", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(BENCH_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the full head-to-head benchmark and report.")
    ap.add_argument("--session", choices=("1", "2", "all"), default="all")
    ap.add_argument("--rows", default="")
    ap.add_argument("--engines", default="")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--skip-report", action="store_true")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--force", action="store_true")
    grp.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)

    env = os.environ.copy()
    env.update(C.PINNED_ENV)
    Path(C.TMP_DIR).mkdir(parents=True, exist_ok=True)

    if not args.report_only:
        sessions = [1, 2] if args.session == "all" else [int(args.session)]
        for s in sessions:
            cmd = [C.PYTHON_EXE, str(BENCH_DIR / "orchestrator.py"), "--session", str(s)]
            if args.rows.strip():
                cmd += ["--rows", args.rows.strip()]
            if args.engines.strip():
                cmd += ["--engines", args.engines.strip()]
            if args.force:
                cmd.append("--force")
            if args.resume:
                cmd.append("--resume")
            rc = _run(cmd, env)
            if rc != 0:
                print(f"[run] orchestrator session {s} failed with exit code {rc}", file=sys.stderr, flush=True)
                return rc

    if not args.skip_report:
        rc = _run([C.PYTHON_EXE, str(BENCH_DIR / "report.py")], env)
        if rc != 0:
            print(f"[run] report.py failed with exit code {rc}", file=sys.stderr, flush=True)
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
