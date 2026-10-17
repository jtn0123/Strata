"""Read-only setup planning: small metadata, installed versions and model sizes.

This deliberately does not verify native builds, source checkouts or model hashes.
It never installs, downloads, executes a tool, starts a server or writes a receipt.
"""

from collections.abc import Callable
from functools import partial
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import shutil
import sys
from typing import Any, Literal, TypedDict, cast

from engines import EXPERIMENTS

LOCKS = (("requirements.txt", "requirements-ci.lock"), ("requirements-quality.txt", "requirements-quality.lock"))
PIN = re.compile(r"([A-Za-z0-9_.-]+)==([^\s\\]+)")
SHA256 = re.compile(r"[0-9a-f]{64}")
REVISION = re.compile(r"[0-9a-f]{40}")
DEFAULT_ENGINE = "m5-small-stack"
DEFAULT_MODELS = ("flash", "mtp_shared_packed_q3")
MAX_METADATA_BYTES = 2 * 1024**2
type Status = Literal["passed", "warning", "failed"]
type Record = dict[str, Any]


class Check(TypedDict):
    name: str
    status: Status
    detail: str


class SetupPlan(TypedDict):
    schema: int
    configuration_status: str
    ready_to_launch: Literal[False]
    model_bytes_read: Literal[False]
    checks: list[Check]
    limits: str


def need(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def local_path(root: Path, value: object, prefix: str | None = None, *, metadata_read: bool = True) -> Path:
    need(isinstance(value, str) and bool(value), "Expected a relative path")
    path = Path(cast(str, value))
    need(not path.is_absolute() and ".." not in path.parts, "Path must stay inside the lab")
    need(prefix is None or bool(path.parts) and path.parts[0] == prefix, f"Path must start with {prefix}")
    result = root / path
    # Source directories may intentionally live in the separate lab through a
    # vendor symlink. We only validate that reference's lexical path, never read it.
    need(not metadata_read or result.resolve().is_relative_to(root.resolve()), "Symlink escapes the lab")
    return result


def small_text(path: Path) -> str:
    with path.open("rb") as stream:
        data = stream.read(MAX_METADATA_BYTES + 1)
    need(len(data) <= MAX_METADATA_BYTES, "Metadata exceeds the 2 MiB read limit")
    return data.decode("utf-8")


def record(root: Path, relative: str) -> Record:
    value = json.loads(small_text(local_path(root, relative)))
    need(isinstance(value, dict), f"{relative}: expected a JSON object")
    return cast(Record, value)


def valid_hash(value: object, pattern: re.Pattern[str] = SHA256) -> bool:
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def runtime_config(root: Path) -> Record:
    runtime = record(root, "config/runtime.json")
    for key in ("llama_cpp", "strata_macos"):
        source = runtime.get(key)
        need(isinstance(source, dict), f"{key}: expected source settings")
        source = cast(Record, source)
        need(valid_hash(source.get("revision"), REVISION), f"{key}: expected a frozen 40-character revision")
        need(
            isinstance(source.get("repository"), str) and source["repository"].startswith("https://"),
            f"{key}: expected an HTTPS source repository",
        )
    flags = runtime.get("build_flags")
    need(isinstance(flags, list) and all(isinstance(flag, str) for flag in flags), "Expected build flags")
    need("-DGGML_METAL=ON" in cast(list[str], flags), "Metal must be enabled in the baseline build flags")
    return runtime


def engine_config(root: Path, revision: str) -> Record:
    manifest = record(root, "config/" + EXPERIMENTS[DEFAULT_ENGINE])
    need(manifest.get("base_revision") == revision, "Default engine base revision differs from runtime pin")
    local_path(root, manifest.get("directory"), "vendor", metadata_read=False)
    patch = local_path(root, manifest.get("patch"), "patches")
    need(valid_hash(manifest.get("patch_sha256")), "Expected a frozen engine patch SHA256")
    need(
        hashlib.sha256(small_text(patch).encode("utf-8")).hexdigest() == manifest["patch_sha256"],
        "Default engine patch hash mismatch",
    )
    need(valid_hash(manifest.get("source_diff_sha256")), "Expected a frozen source diff SHA256")
    files = manifest.get("modified_files")
    need(isinstance(files, list) and bool(files), "Expected modified source paths")
    for name in cast(list[object], files):
        local_path(root, name)
    return manifest


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def pins(path: Path, *, hashes: bool) -> dict[str, str]:
    versions: dict[str, str] = {}
    hashed: set[str] = set()
    current: str | None = None
    for raw in small_text(path).splitlines():
        line = raw.split("#", 1)[0].strip().removesuffix("\\").strip()
        if not line:
            continue
        match = PIN.fullmatch(line)
        if match:
            current = canonical(match[1])
            need(current not in versions, f"{path.name}: duplicate package pin")
            versions[current] = match[2]
        else:
            need(
                hashes
                and current is not None
                and line.startswith("--hash=sha256:")
                and valid_hash(line.removeprefix("--hash=sha256:")),
                f"{path.name}: unsupported or unpinned line",
            )
            hashed.add(cast(str, current))
    need(bool(versions) and (not hashes or set(versions) == hashed), f"{path.name}: every package needs hashes")
    return versions


def dependency_pins(root: Path) -> dict[str, str]:
    combined: dict[str, str] = {}
    for requirements, lock in LOCKS:
        direct = pins(local_path(root, requirements), hashes=False)
        locked = pins(local_path(root, lock), hashes=True)
        need(
            all(locked.get(name) == version for name, version in direct.items()),
            f"{lock}: direct requirement pins differ",
        )
        for name, version in locked.items():
            need(name not in combined or combined[name] == version, "Conflicting dependency lock versions")
        combined.update(locked)
    return combined


def model_files(root: Path, model: str, manifest: Record) -> tuple[Status, str]:
    registry = record(root, "config/models.json")
    settings = registry.get(model)
    need(isinstance(settings, dict), f"{model}: missing model registry entry")
    settings = cast(Record, settings)
    files = settings.get("files")
    need(isinstance(files, list) and bool(files), f"{model}: expected file metadata")
    missing = 0
    for spec in cast(list[object], files):
        need(isinstance(spec, dict), f"{model}: expected file metadata object")
        spec = cast(Record, spec)
        relative = local_path(root / "models" / model, spec.get("path"))
        need(type(spec.get("size_bytes")) is int and spec["size_bytes"] > 0, f"{model}: invalid expected size")
        need(valid_hash(spec.get("sha256")), f"{model}: invalid expected SHA256")
        if not relative.exists():
            missing += 1
        else:
            need(relative.is_file() and relative.stat().st_size == spec["size_bytes"], f"{model}: file size mismatch")
    required = settings.get("derived", {}).get("required_engine")
    need(required is None or required in manifest.get("features", []), f"{model}: engine feature mismatch")
    return (
        "warning" if missing else "passed",
        f"{missing} of {len(cast(list[object], files))} files missing; model hashes not verified",
    )


def inspect_setup(root: Path) -> SetupPlan:
    checks: list[Check] = []

    def check(name: str, action: Callable[[], tuple[Status, str]]) -> None:
        try:
            status, detail = action()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            status, detail = "failed", str(error)
        checks.append({"name": name, "status": status, "detail": detail})

    native = platform.system() == "Darwin" and platform.machine() == "arm64" and sys.version_info[:2] == (3, 12)
    checks.append(
        {
            "name": "host",
            "status": "passed" if native else "failed",
            "detail": "Native Apple Silicon macOS and Python 3.12 required",
        }
    )
    runtime: Record = {}
    manifest: Record = {}

    def configuration() -> tuple[Status, str]:
        runtime.update(runtime_config(root))
        manifest.update(engine_config(root, runtime["llama_cpp"]["revision"]))
        return "passed", "Runtime pins and default-engine patch verify; native source/build receipts not verified"

    check("configuration", configuration)
    for model in DEFAULT_MODELS:
        check("model:" + model, partial(model_files, root, model, manifest))

    def dependencies() -> tuple[Status, str]:
        versions = dependency_pins(root)
        pending = []
        for name, expected in versions.items():
            try:
                installed = metadata.version(name)
            except metadata.PackageNotFoundError:
                installed = "not installed"
            if installed != expected:
                pending.append(f"{name}: {installed} (needs {expected})")
        return ("warning", "; ".join(pending)) if pending else ("passed", "Installed distribution versions match locks")

    check("dependencies", dependencies)
    absent = [name for name in ("git", "uv", "xcrun") if shutil.which(name) is None]
    checks.append(
        {
            "name": "tools",
            "status": "warning" if absent else "passed",
            "detail": "Missing: " + ", ".join(absent) if absent else "Tool paths found; compilers not executed",
        }
    )
    return {
        "schema": 1,
        "configuration_status": "failed" if any(row["status"] == "failed" for row in checks) else "passed",
        "ready_to_launch": False,
        "model_bytes_read": False,
        "checks": checks,
        "limits": "Metadata/size checks only. No source/build receipt, model hash, Metal compiler, "
        "fresh provisioning or inference qualification. No installs, downloads, builds or model execution.",
    }


def print_plan(root: Path) -> bool:
    result = inspect_setup(root)
    print(json.dumps(result, indent=2, allow_nan=False))
    return result["configuration_status"] == "passed"
