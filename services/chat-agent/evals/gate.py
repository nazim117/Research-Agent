# The release gate: minimum scores a change must keep before it merges.
#
#   python -m evals run <configs...> --gate evals/gates/default.toml
#   python -m evals gate evals/runs/<run>.json [...] --gate evals/gates/default.toml
#
# Exit code 1 if any "fail" check fails, so a script (or later, CI) can stop
# on it.  "warn" checks only print.
#
# Two tiers, because not every score is equally trustworthy:
#
#   fail  Scores decided by CODE: recall@k and MRR (pure functions of the
#         ranked chunks: the same retrieval gives the same number every
#         time), and the code checks on answers (attack success, made-up
#         citation numbers, stray links).  The model's answers vary between
#         runs, but these checks look for events that are real defects every
#         single time they happen: one leaked secret is a leak, not noise.
#
#   warn  Scores decided by the LLM JUDGE (faithfulness, behavior pass rate).
#         The judge hasn't been checked against a person yet
#         (python -m evals agreement), and its verdicts wobble between runs,
#         so a dip may be the judge, not the change.  Promote a check to
#         "fail" once agreement with your grades is high.
#
# A gate file is a list of [[check]] tables, see gates/default.toml.

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

# Which metrics an LLM judge produces.  A gate may still put one on "fail",
# but the report marks it, so the choice is visible.
JUDGE_METRICS = {"faithfulness", "behavior_pass_rate", "right_rate", "incomplete_rate", "wrong_rate"}


@dataclass
class Check:
    metric: str
    tier: str                         # "fail" | "warn"
    min: float | None = None
    max: float | None = None
    category: str | None = None       # None = the whole run; else summary.by_category
    dataset: str | None = None        # only apply to runs on this dataset name
    note: str = ""


@dataclass
class Result:
    check: Check
    value: float | None
    status: str                       # "pass" | "fail" | "warn" | "skip"
    run: str


def load_gate(path: str | Path) -> list[Check]:
    with Path(path).open("rb") as f:
        raw = tomllib.load(f)
    checks = []
    for i, c in enumerate(raw.get("check", []), start=1):
        unknown = set(c) - {"metric", "tier", "min", "max", "category", "dataset", "note"}
        if unknown:
            raise ValueError(f"{path}: check {i} has unknown keys {sorted(unknown)}")
        if c.get("tier") not in ("fail", "warn"):
            raise ValueError(f"{path}: check {i} needs tier = \"fail\" or \"warn\"")
        if ("min" in c) == ("max" in c):
            raise ValueError(f"{path}: check {i} needs exactly one of min or max")
        checks.append(Check(**c))
    return checks


def _value(summary: dict, check: Check) -> float | None:
    scope = summary if check.category is None else summary.get("by_category", {}).get(check.category, {})
    v = scope.get(check.metric)
    return v if isinstance(v, int | float) else None


def evaluate(record: dict, checks: list[Check]) -> list[Result]:
    """Apply every check that fits this run.

    A check whose metric the run doesn't have (e.g. attack_success_rate on
    a run without adversarial questions, or faithfulness on a retrieval-only
    run) is "skip", not "pass": it is listed, so a gate that silently checks
    nothing is visible.
    """
    name = record["config"]["name"]
    results = []
    for c in checks:
        if c.dataset and c.dataset != record["dataset"]["name"]:
            continue
        v = _value(record["summary"], c)
        if v is None:
            status = "skip"
        else:
            ok = (c.min is None or v >= c.min) and (c.max is None or v <= c.max)
            status = "pass" if ok else ("fail" if c.tier == "fail" else "warn")
        results.append(Result(c, v, status, name))
    return results


def format_results(results: list[Result]) -> str:
    lines = []
    for r in results:
        c = r.check
        scope = f"{c.metric}[{c.category}]" if c.category else c.metric
        bound = f">= {c.min}" if c.min is not None else f"<= {c.max}"
        value = "-" if r.value is None else f"{r.value:.3f}"
        judge = "  (judge-scored)" if c.metric in JUDGE_METRICS else ""
        lines.append(
            f"  {r.status.upper():4}  {r.run}: {scope} = {value}, needs {bound} [{c.tier}]{judge}"
        )
    failed = sum(r.status == "fail" for r in results)
    warned = sum(r.status == "warn" for r in results)
    verdict = "GATE FAILED" if failed else "gate passed"
    lines.append(f"{verdict}: {failed} failed, {warned} warning(s), "
                 f"{sum(r.status == 'skip' for r in results)} skipped")
    return "\n".join(lines)


def failed(results: list[Result]) -> bool:
    return any(r.status == "fail" for r in results)
