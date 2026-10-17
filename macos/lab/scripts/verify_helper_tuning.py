#!/usr/bin/env python3
"""Plan helper API checks; --run starts the app, whose launcher owns the exclusive model lease."""

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys

from benchmark import JSONDict, wait_ready
from benchmark_signals import cleanup_on_termination, defer_termination
from check_memory import assert_no_model_server
from comparison_evidence import memory_evidence
from engines import verify_engine
from lab import ROOT
from memory_monitor import OwnedProcess
from metal_environment import TUNING, configure, validate_confidence
from trial_support import stop_owned, write


def owned_runtime(process: OwnedProcess | None) -> Path | None:
    active = ROOT / "bench/runtime/active.json"
    if process is None or not active.is_file():
        return None
    value = json.loads(active.read_text())
    if value["pid"] != process.pid:
        return None
    directory = value["log_directory"]
    if not isinstance(directory, str):
        raise ValueError("Owned runtime directory must be a path string")
    runtime: Path = (ROOT / directory).resolve()
    if not runtime.is_relative_to((ROOT / "bench/runtime").resolve()):
        raise ValueError("Owned runtime is outside bench/runtime")
    return runtime


def finalize(
    record: JSONDict,
    folder: Path,
    output: Path,
    process: OwnedProcess | None,
    integration: OwnedProcess | None,
    runtime: Path | None,
    checks_passed: bool,
    engine: str,
) -> None:
    """Save all outcomes even if collection fails; accepted status follows cleanup and postflight."""
    errors = []
    try:
        runtime = runtime or owned_runtime(process)
    except BaseException as error:
        errors.append(f"Runtime discovery: {type(error).__name__}: {error}")
    for child in (integration, process):
        try:
            stop_owned(child, 20, 3)
        except BaseException as error:
            errors.append(f"Child cleanup: {type(error).__name__}: {error}")
    record["exit_code"] = process.poll() if process else None
    try:
        if runtime is None:
            raise RuntimeError("No owned runtime receipt was published")
        shutil.copytree(runtime, folder / "runtime")
        record["command"] = json.loads((runtime / "command.json").read_text())
        record["memory"] = json.loads((runtime / "memory-summary.json").read_text())
        if record["exit_code"] != 0:
            raise RuntimeError(f"Owned launcher did not stop cleanly: {record['exit_code']}")
        memory_evidence(record)
        if verify_engine(engine) != record["engine"]:
            raise RuntimeError("Engine changed during verification")
        assert_no_model_server()
        record["servers_stopped"] = True
    except BaseException as error:
        errors.append(f"Postflight: {type(error).__name__}: {error}")
    if errors:
        record.update(status="failed", cleanup_errors=errors)
        record.setdefault("error", errors[0])
    elif checks_passed and record["status"] != "failed":
        record["status"] = "passed"
    else:
        record["status"] = "failed"
    record["artifacts"] = str(folder.relative_to(ROOT))
    write(output, record)
    print(f"Saved {output}", flush=True)


def integration_evidence(before: set[Path], code: int | None) -> JSONDict:
    added = set((ROOT / "bench/results").glob("*-flash-integration.json")) - before
    if code != 0 or len(added) != 1:
        raise RuntimeError("Real app integration checks failed")
    path = added.pop()
    checks = json.loads(path.read_text())["checks"]
    if not checks or any(c.get("passed") is not True for c in checks):
        raise ValueError("Nonempty passing integration checks required")
    return {"integration": str(path.relative_to(ROOT)), "checks_total": len(checks), "checks_passed": len(checks)}


def launch_command(
    depth: int, threads: int, engine: str, draft_p_min: float | None, tensor_api: str, tuning: str
) -> list[str]:
    command = [
        sys.executable,
        "scripts/run.py",
        "flash",
        "--engine",
        engine,
        "--spec",
        "draft-mtp",
        "--draft-model",
        "mtp_shared_packed_q3",
        "--draft",
        str(depth),
        "--draft-placement",
        "mixed",
        "--draft-threads",
        str(threads),
        "--tensor-api",
        tensor_api,
        "--m5-tuning",
        tuning,
    ]
    if draft_p_min is not None:
        command.extend(["--draft-p-min", str(draft_p_min)])
    return command


@cleanup_on_termination()
def check(
    depth: int,
    threads: int,
    engine: str = "mtp-shared",
    draft_p_min: float | None = None,
    tensor_api: str = "auto",
    tuning: str = "stock",
) -> None:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    prefix = "tuning" if engine == "mtp-shared" else "mma"
    name = f"{stamp}-{prefix}-app-{depth}-{threads}"
    folder = ROOT / "bench/features" / name
    folder.mkdir()
    output = ROOT / "bench/results" / f"{name}.json"
    before = set((ROOT / "bench/results").glob("*-flash-integration.json"))
    command = launch_command(depth, threads, engine, draft_p_min, tensor_api, tuning)
    record: JSONDict = {
        "kind": "helper-tuning-app-proof" if engine == "mtp-shared" else "metal-few-row-app-proof",
        "status": "running",
        "depth": depth,
        "draft_threads": threads,
        "launch_command": command,
        "draft_p_min": draft_p_min,
        "tensor_api": tensor_api,
        "m5_tuning": tuning,
        "note": "Functional API checks only; no speed claim.",
    }
    process = integration = None
    runtime = None
    checks_passed = False
    try:
        record["engine"] = verify_engine(engine)
        models = json.loads((ROOT / "config/models.json").read_text())
        record["models"] = {k: models[k] for k in ("flash", "mtp_shared_packed_q3")}
        assert_no_model_server()
        with (folder / "launcher.log").open("w") as log:
            with defer_termination():
                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=log)
            wait_ready(process, "http://127.0.0.1:8095", timeout=120)
            runtime = owned_runtime(process)
            if runtime is None:
                raise RuntimeError("Active app does not match this test launcher")
            with defer_termination():
                integration = subprocess.Popen(
                    [sys.executable, "scripts/verify_integration.py", "--model", "flash"],
                    cwd=ROOT,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            stdout, _ = integration.communicate(timeout=600)
            (folder / "integration.log").write_text(stdout)
            record.update(integration_evidence(before, integration.returncode))
            checks_passed = True
    except BaseException as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        finalize(record, folder, output, process, integration, runtime, checks_passed, engine)
    if record["status"] != "passed":
        raise RuntimeError(record.get("error", "App or postflight checks failed"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--depths", type=int, nargs="+", default=[1, 3, 4])
    ap.add_argument("--draft-threads", type=int, default=8)
    ap.add_argument("--engine", choices=["mtp-shared", "mtp-mma", "m5-lab", "m5-trace"], default="mtp-shared")
    ap.add_argument("--draft-p-min", type=float)
    ap.add_argument("--tensor-api", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--m5-tuning", choices=TUNING, default="stock")
    ap.add_argument("--run", action="store_true", help="Start model-backed API checks")
    args = ap.parse_args()
    if not args.depths or min(args.depths) < 1 or max(args.depths) > 6 or not 1 <= args.draft_threads <= 18:
        ap.error("Use depths 1-6 and helper thread counts 1-18")
    configure({}, args.engine, args.tensor_api, args.m5_tuning)
    validate_confidence(args.draft_p_min)
    print(f"Helper API plan: {args.engine}, depths {args.depths}, {args.draft_threads} workers; model work needs --run")
    if args.run:
        # run.py acquires and holds the model lease. The parent must not take the same lock.
        for depth in args.depths:
            check(depth, args.draft_threads, args.engine, args.draft_p_min, args.tensor_api, args.m5_tuning)


if __name__ == "__main__":
    main()
