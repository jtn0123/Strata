"""Prospective repeated-bracket analysis for N15; pure JSON, with no adoption decision.

Collect three independent A/B/B/A brackets per app using the existing frozen workloads.
First exposure has six independent launches per arm; replay uses each launch's median.
Keep every latency sample and its tail. Do not rescore the original one-bracket decision
under this prospective protocol, and do not turn a median gain into automatic adoption.
"""

from collections.abc import Sequence
import statistics

from benchmark import JSONDict
from benchmark_metrics import METRICS, change, positive
from benchmark_prompt_chunks import cases, compare, signature

ROUNDS = 3
PLAN = {
    "protocol": "n15-repeated-v2-draft",
    "independent_abba_rounds_per_app": ROUNDS,
    "first_exposure_launches_per_arm": 2 * ROUNDS,
    "replies_per_workload_per_launch": 3,
    "primary_statistics": "Median of per-launch measurements; first exposure and replay stay separate",
    "tail_statistics": "All raw wall times, maximum, and count above 104% of the control launch median",
    "adoption": "Requires a separately frozen acceptance rule, lifecycle/memory proof and independent confirmation",
}


def tail(rows: Sequence[JSONDict], control_wall: float) -> JSONDict:
    values = [positive(row["wall_s"], "reply wall time") for row in rows]
    return {
        "wall_samples_s": values,
        "maximum_wall_s": max(values),
        "slow_reply_count": sum(value > 1.04 * control_wall for value in values),
    }


def sample_row(rounds: Sequence[JSONDict], name: str, phase: str) -> JSONDict:
    groups: dict[str, list[JSONDict]] = {"control": [], "candidate": []}
    raw: dict[str, list[JSONDict]] = {"control": [], "candidate": []}
    for result in rounds:
        for arm in result["arms"]:
            rows = [
                row
                for row in arm["cases"]
                if row["name"] == name and (row["repeat"] == 0 if phase == "first-exposure" else row["repeat"] > 0)
            ]
            for row in rows:
                for metric in METRICS:
                    positive(row[metric], metric)
            groups[arm["role"]].append({key: statistics.median(row[key] for row in rows) for key in METRICS})
            raw[arm["role"]].extend(rows)
    medians: dict[str, JSONDict] = {
        role: {key: statistics.median(row[key] for row in rows) for key in METRICS} for role, rows in groups.items()
    }
    control_wall = medians["control"]["wall_s"]
    return dict(
        name=name,
        phase=phase,
        samples_per_arm=2 * ROUNDS,
        **medians,
        changes=change(medians["control"], medians["candidate"]),
        control_tail=tail(raw["control"], control_wall),
        candidate_tail=tail(raw["candidate"], control_wall),
    )


def summarize(rounds: Sequence[JSONDict], draft_profile: str = "balanced") -> JSONDict:
    """Retain outliers and reject incomplete rounds; this analysis cannot qualify an engine."""
    if len(rounds) != ROUNDS or len({r["round_id"] for r in rounds}) != ROUNDS:
        raise ValueError("Three independently identified A/B/B/A rounds required")
    expected = signature(rounds[0]["arms"][0]["cases"])
    for result in rounds:
        comparison = compare(result["arms"], draft_profile)
        if not comparison["exact_output_parity"] or not comparison["all_quality_checks_pass"]:
            raise ValueError("Every repeated round needs exact output parity and passing quality")
        if any(signature(arm["cases"]) != expected for arm in result["arms"]):
            raise ValueError("Prompt or output identity changed between rounds")
    rows = [
        sample_row(rounds, case["name"], phase)
        for case in cases(draft_profile)
        for phase in ("first-exposure", "replay")
    ]
    return {
        "plan": PLAN,
        "rows": rows,
        "qualified": False,
        "default_changed": False,
        "note": "Prepared analysis only; lifecycle, memory, tail policy and independent confirmation remain required",
    }
