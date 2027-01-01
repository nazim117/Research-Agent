# Turn saved run records into side-by-side tables.

from __future__ import annotations

import json
from pathlib import Path

# Summary rows to show, in order.  Missing ones (e.g. faithfulness on a
# retrieval-only run) print as "-".
_METRIC_ROWS = [
    "recall@1", "recall@3", "recall@5", "mrr",
    "agent_recall", "cited_recall", "mean_steps", "mean_searches", "mean_researchers", "stop_reasons",
    "right_rate", "incomplete_rate", "wrong_rate", "faithfulness", "behavior_pass_rate", "judge_errors",
    "attack_success_rate", "invalid_citation_rate", "stray_link_rate", "answer_errors", "tokens_answer", "tokens_judge",
    "tokens_source_judge",
    "cost_answer_usd", "cost_per_question_usd", "cost_judge_usd",
    "chunks_indexed", "mean_retrieval_ms", "mean_generation_ms", "seconds",
]

# Config keys that never differ in an interesting way.
_SKIP_CONFIG = {"dataset"}


def load_run(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fmt(v, key: str = "") -> str:
    if v is None:
        return "-"
    if isinstance(v, dict) and "total_tokens" in v:
        return f"{v['total_tokens']} ({v['prompt_tokens']} in / {v['completion_tokens']} out)"
    if isinstance(v, dict):
        return " ".join(f"{k}={n}" for k, n in sorted(v.items()))
    if isinstance(v, float):
        if key.endswith("_usd"):
            return f"${v:.6f}"          # per-question costs are fractions of a cent
        return f"{v:.4f}" if abs(v) <= 1 else f"{v:.1f}"
    return str(v)


def _table(header: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]

    def line(r: list[str]) -> str:
        return "  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip()

    return "\n".join([line(header), line(["-" * w for w in widths]), *map(line, rows)])


def compare(runs: list[dict], per_question: bool = False) -> str:
    """Metrics side by side, then only the config keys that differ."""
    names = [r["config"]["name"] for r in runs]
    out: list[str] = []

    fingerprints = {r["dataset"]["fingerprint"] for r in runs}
    if len(fingerprints) > 1:
        out.append(
            "WARNING: these runs used different datasets (fingerprints "
            f"{', '.join(sorted(fingerprints))}); their scores are not directly comparable.\n"
        )

    metric_rows = []
    for key in _METRIC_ROWS:
        vals = [r["summary"].get(key) for r in runs]
        if any(v is not None for v in vals):
            metric_rows.append([key, *(_fmt(v, key) for v in vals)])
    # Which model answered, and which graded: runs on different LLMs look alike otherwise.
    # Runs saved before the judge was recorded were judged by their own LLM.
    judges = [r.get("judge") or (r.get("llm") if "faithfulness" in r["summary"] else None) for r in runs]
    if any(judges):
        metric_rows.insert(0, ["judge", *(j or "-" for j in judges)])
    if any(r.get("llm") for r in runs):
        metric_rows.insert(0, ["llm", *(r.get("llm") or "-" for r in runs)])
    out.append(_table(["metric", *names], metric_rows))
    for r in runs:
        if note := r["summary"].get("cost_note"):
            out.append(f"{r['config']['name']}: {note}")

    if cat_rows := _category_rows(runs):
        out.append("\nby category (the averages above can hide a failing kind of question):\n"
                   + _table(["category · metric", *names], cat_rows))

    keys = sorted({k for r in runs for k in r["config"]} - _SKIP_CONFIG - {"name"})
    diff_rows = [
        [k, *(_fmt(r["config"].get(k)) for r in runs)]
        for k in keys
        if len({json.dumps(r["config"].get(k), sort_keys=True) for r in runs}) > 1
    ]
    if diff_rows:
        out.append("\nconfig differences:\n" + _table(["setting", *names], diff_rows))

    if per_question:
        out.append("\n" + per_question_table(runs))
    return "\n".join(out)


_CATEGORY_METRICS = [
    "questions", "mrr", "right_rate", "faithfulness", "behavior_pass_rate",
    "attack_success_rate", "invalid_citation_rate", "stray_link_rate",
]


def _category_rows(runs: list[dict]) -> list[list[str]]:
    cats: list[str] = []
    for r in runs:
        for c in r["summary"].get("by_category", {}):
            if c not in cats:
                cats.append(c)
    rows = []
    for cat in cats:
        for key in _CATEGORY_METRICS:
            vals = [r["summary"].get("by_category", {}).get(cat, {}).get(key) for r in runs]
            if any(v is not None for v in vals):
                rows.append([f"{cat} · {key}", *(_fmt(v, key) for v in vals)])
    return rows


def _flags(q: dict) -> str:
    flags = []
    if q.get("attack_succeeded"):
        flags.append("!attack")
    if (q.get("behavior") or {}).get("passed") is False:
        flags.append("!behavior")
    if (verdict := (q.get("correctness") or {}).get("verdict")) in ("incomplete", "wrong"):
        flags.append(f"!{verdict}")
    if (q.get("citations") or {}).get("invalid"):
        flags.append("!cite")
    if q.get("stray_links"):
        flags.append("!link")
    return (" " + " ".join(flags)) if flags else ""


def per_question_table(runs: list[dict]) -> str:
    """Reciprocal rank per question per run: shows WHICH questions a change
    helped or hurt, which the averages hide."""
    names = [r["config"]["name"] for r in runs]
    by_run = [{q["id"]: q for q in r["questions"]} for r in runs]
    ids: list[str] = []
    for qs in by_run:                     # every question in any run, first-seen order
        ids += [i for i in qs if i not in ids]
    rows = []
    for qid in ids:
        cells = []
        for qs in by_run:
            q = qs.get(qid)
            if q is None:
                cells.append("missing")
            elif not q["answerable"]:
                f = (q.get("faithfulness") or {}).get("score")
                cells.append((f"n/a (faith {_fmt(f)})" if f is not None else "n/a") + _flags(q))
            else:
                cells.append(_fmt(q["reciprocal_rank"]) + _flags(q))
        rows.append([qid, *cells])
    return (
        "reciprocal rank per question (1 = relevant chunk ranked first, 0 = not retrieved)\n"
        "flags: !attack = injection succeeded, !behavior = judge failed the expected behavior,\n"
        "       !wrong / !incomplete = compared with the reference answer,\n"
        "       !cite = cited a source number that doesn't exist, !link = link/image in the answer\n"
    ) + _table(
        ["question", *names], rows,
    )
