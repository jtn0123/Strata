"""Fail closed on incomplete legacy benchmark receipts before calculating speed changes.

These checks consume JSON evidence only. They never open model files or execute a native tool.
Old receipts stay intact; missing evidence requires a new run before a future adoption decision.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
import re

from benchmark import JSONDict
from benchmark_metrics import case_metrics, completion_counts, counter, positive

ANSWER_NAMES = (
    "multiply",
    "different-multiply",
    "sum",
    "extract-json",
    "sort-unique-json",
    "updated-label",
    "ledger",
    "python-function",
)
BASIC_CHECKS = (
    "What is 17 multiplied by 23? Reply with only the number.",
    "The lab's secret label is violet-730. Repeat only that exact label.",
)


def digest(value: object, label: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{label}: missing SHA256 identity")


def required_object(record: Mapping[str, object], key: str) -> JSONDict:
    value = record.get(key)
    if not isinstance(value, dict) or not value:
        raise ValueError(f"Missing nonempty {key} evidence")
    return value


def memory_evidence(record: JSONDict) -> None:
    memory = required_object(record, "memory")
    flags = (
        "monitor_healthy",
        "child_exited",
        "baseline_before_launch",
        "normal_pressure_required",
        "normal_pressure_observed",
    )
    if (
        any(memory.get(key) is not True for key in flags)
        or memory.get("guard", "missing") is not None
        or memory.get("monitor_error", "missing") is not None
    ):
        raise ValueError("Healthy monitoring, clean teardown and normal pressure evidence required")
    if counter(memory.get("swap_growth_bytes"), "swap_growth_bytes") != 0:
        raise ValueError("Any new swap rejects a speed comparison")
    for key in ("live_samples", "pressure_live_samples"):
        if counter(memory.get(key), key) == 0:
            raise ValueError(f"Missing live {key}")


def check_key(check: JSONDict) -> tuple[object, ...]:
    name = check.get("name")
    if name == "cached-ledger":
        return name, counter(check.get("budget"), "check budget"), counter(check.get("repeat"), "check repeat")
    if name is not None:
        temperature = check.get("temperature")
        if type(temperature) not in (int, float) or temperature not in (0, 0.6):
            raise ValueError("Answer-check temperature must be exactly 0 or 0.6")
        return name, temperature
    return (check.get("prompt"),)


def answer_evidence(record: JSONDict, repeats: int, cached: bool) -> None:
    checks = record.get("checks")
    if not isinstance(checks, list) or not checks or any(not isinstance(c, dict) for c in checks):
        raise ValueError("Complete nonempty answer checks required")
    expected: list[tuple[object, ...]] = [(prompt,) for prompt in BASIC_CHECKS]
    expected += [(name, temp) for temp in (0, 0.6) for name in ANSWER_NAMES]
    if cached:
        expected += [("cached-ledger", n, r) for n in (512, 2048) for r in range(repeats + 1)]
    if Counter(check_key(c) for c in checks) != Counter(expected) or any(c.get("passed") is not True for c in checks):
        raise ValueError("Missing, duplicate, unexpected or failed answer check")
    for check in checks:
        if check.get("name") != "cached-ledger":
            response = required_object(check, "response")
            choices = response.get("choices")
            if not isinstance(choices, list) or len(choices) != 1 or choices[0].get("finish_reason") != "stop":
                raise ValueError("Normal-EOS answer checks required")


def model_identities(record: JSONDict, helper: bool) -> None:
    models = required_object(record["model_provenance"], "models")
    ids = [(record["settings"]["model"], record["model"])]
    if helper:
        ids.append((record["settings"]["draft_model"], required_object(record, "draft_model")))
    for model_id, registry in ids:
        observed = required_object(models, model_id)
        if observed.get("registry") != registry or not isinstance(registry.get("files"), list) or not registry["files"]:
            raise ValueError("Model registry is not bound to observed input files")
        files = observed.get("files")
        if not isinstance(files, list) or len(files) != len(registry["files"]):
            raise ValueError("Missing observed model file identities")
        for spec, actual in zip(registry["files"], files, strict=True):
            digest(spec.get("sha256"), "model file")
            if actual.get("sha256") != spec["sha256"] or not actual.get("path"):
                raise ValueError("Observed model file differs from registry")
            identity = required_object(actual, "identity")
            if counter(identity.get("size"), "model size") != counter(spec.get("size_bytes"), "registered size"):
                raise ValueError("Observed model size differs from registry")


def identities(record: JSONDict, helper: bool) -> None:
    for key in ("model", "runtime", "actual_sources", "model_provenance", "selected_engine"):
        required_object(record, key)
    engine = record["selected_engine"]
    if engine.get("engine") != record["settings"]["engine"] or not engine.get("revision"):
        raise ValueError("Selected engine does not identify the planned engine")
    artifacts = required_object(engine, "artifacts")
    if "llama-server" not in artifacts:
        raise ValueError("Missing bound server binary")
    for name, value in artifacts.items():
        digest(value, name)
    digest(engine.get("source_diff_sha256"), "engine source diff")
    digest(record.get("workload_sha256"), "workload")
    model_identities(record, helper)
    for name in ("llama_cpp", "strata_macos"):
        source = required_object(record["actual_sources"], name)
        pin = required_object(record["runtime"], name)
        if not pin.get("revision") or source.get("revision") != pin["revision"] or source.get("dirty") != "":
            raise ValueError("Actual runtime sources must be clean at their pins")


def fresh_evidence(record: JSONDict, repeats: int, real: bool) -> None:
    cases = record.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Missing measured cases")
    lengths: dict[str, set[int]] = {}
    keys = []
    for case in cases:
        name = case.get("workload")
        n = counter(case.get("prompt_tokens"), "prompt_tokens")
        r = counter(case.get("repeat"), "repeat")
        lengths.setdefault(name, set()).add(n)
        keys.append((name, n, r))
        digest(case.get("prompt_sha256"), "prompt")
        case_metrics(case)
        response = required_object(case, "response")
        timings = response["final"]["timings"]
        emitted = completion_counts(timings, response["generated_token_ids"], n, max_new=record["settings"]["predict"])
        if (
            counter(case.get("output_tokens"), "output_tokens") != record["settings"]["predict"]
            or emitted != record["settings"]["predict"]
        ):
            raise ValueError("Fixed output count differs from the plan")
        if (
            case["generation_tok_s"] != timings["predicted_per_second"]
            or case["prompt_tok_s"] != timings["prompt_per_second"]
        ):
            raise ValueError("Published rates differ from native timing evidence")
    expected_lengths = {"synthetic": {512, 2048}}
    if real:
        for name in ("code", "prose"):
            if len(lengths.get(name, set())) != 1:
                raise ValueError(f"Exactly one complete {name} workload required")
            expected_lengths[name] = lengths[name]
    expected = [(name, n, r) for name, ns in expected_lengths.items() for n in ns for r in range(1, repeats + 1)]
    if Counter(keys) != Counter(expected):
        raise ValueError("Missing, duplicate or unexpected workload/repetition")


def cached_evidence(record: JSONDict, repeats: int) -> None:
    cases = record.get("cached_cases")
    if not isinstance(cases, list):
        raise ValueError("Missing cached workload evidence")
    keys = []
    for case in cases:
        n, r = counter(case.get("history_budget"), "history_budget"), counter(case.get("repeat"), "repeat")
        keys.append((n, r))
        if case.get("warmup") is not (r == 0) or case.get("status") != "accepted":
            raise ValueError("Cached warmup or accepted completion evidence differs")
        digest(case.get("prompt_sha256"), "cached prompt")
        case_metrics(case, cached=True)
        completion_counts(case["native_timings"], case["token_ids"], case["prompt_tokens"], cached=True, max_new=96)
    if Counter(keys) != Counter((n, r) for n in (512, 2048) for r in range(repeats + 1)):
        raise ValueError("Missing, duplicate or unexpected cached workload/repetition")


def validate_runs(records: Sequence[JSONDict], *, cached: bool = False) -> None:
    """Validate each launch independently, then bind shared identities and each engine's paired launches."""
    paired: dict[str, JSONDict] = {}
    common = ("model", "runtime", "actual_sources", "workload_sha256") + (("draft_model",) if cached else ())
    try:
        for record in records:
            repeats = counter(record["settings"].get("repeats"), "repeats")
            positive(repeats, "repeats")
            identities(record, cached)
            memory_evidence(record)
            answer_evidence(record, repeats, cached)
            fresh_evidence(record, repeats, cached)
            if cached:
                cached_evidence(record, repeats)
            if any(record[key] != records[0][key] for key in common):
                raise ValueError("Model, runtime, helper or workload identity changed between launches")
            engine = record["settings"]["engine"]
            if engine in paired and record["selected_engine"] != paired[engine]:
                raise ValueError("Engine identity changed between paired launches")
            paired[engine] = record["selected_engine"]
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Incomplete or malformed comparison evidence: {error}") from error
