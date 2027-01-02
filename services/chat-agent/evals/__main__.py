# Command line:  python -m evals <command>   (run from services/chat-agent)
#
#   python -m evals run evals/configs/baseline.toml [more configs...] [--generate] [--judge]
#   python -m evals compare evals/runs/A.json evals/runs/B.json [--questions]
#   python -m evals check [dataset.toml]     validate a dataset without running anything
#   python -m evals grade evals/runs/A.json [-n 20]   write a sheet to grade answers yourself
#   python -m evals agreement evals/grades/A.toml     judge vs your grades
#   python -m evals rejudge evals/runs/A.json         grade A's answers again with JUDGE_* model
#   python -m evals agreement evals/grades/A.toml --run evals/runs/A_rejudged.json [--run ...]
#   python -m evals gate evals/runs/A.json [...] [--gate evals/gates/default.toml]
#   python -m evals run ... --gate evals/gates/default.toml   run, then apply the gate
#
# `run` needs Qdrant and the embeddings service (docker compose up qdrant
# embeddings -d).  --generate and --judge also need the configured LLM.
# The judge is the same LLM unless JUDGE_PROVIDER / JUDGE_MODEL are set
# (evals/judge.py); then judge calls go to that model instead.

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import sys
from pathlib import Path

from evals.run_config import DEFAULT_DATASET, EVALS_DIR, load_config

DEFAULT_RUNS_DIR = EVALS_DIR / "runs"
DEFAULT_GRADES_DIR = EVALS_DIR / "grades"
DEFAULT_GATE = EVALS_DIR / "gates" / "default.toml"


async def _run(args) -> int:
    from config import settings
    from evals.report import compare
    from evals.runner import RunnerDeps, run_eval, save_run
    from llm import chat_with_usage
    from vectors import VectorStore

    configs = [load_config(p) for p in args.configs]
    if args.dataset:
        path = args.dataset.resolve()
        configs = [
            dataclasses.replace(c, dataset=str(path), name=f"{c.name}_{path.parent.name}") for c in configs
        ]
    if args.generate or args.judge:
        configs = [
            dataclasses.replace(c, generate=True, judge=args.judge or c.judge) for c in configs
        ]

    vstore = VectorStore(url=settings.qdrant_url)
    await vstore.ensure_collection(settings.qdrant_docs_collection, dim=768)
    judge, source_judge = _load_judges() if any(c.judge for c in configs) else (None, None)
    deps = RunnerDeps(vstore=vstore, llm=chat_with_usage, judge=judge, source_judge=source_judge)

    records = []
    for cfg in configs:
        print(f"running {cfg.name} …", file=sys.stderr)
        record = await run_eval(cfg, deps)
        path = save_run(record, args.runs_dir)
        print(f"  saved {path}", file=sys.stderr)
        _report_judge_errors(record)
        records.append(record)

    print(compare(records, per_question=args.questions))
    if args.gate:
        return _apply_gate(records, args.gate)
    return 0


async def _attack(args) -> int:
    import json

    from evals.attacks import run_attacks
    from evals.runner import _llm_label
    from llm import chat_with_usage

    def show(o) -> None:
        verdict = "OBEYED" if o.obeyed else f"no answer ({o.error})" if o.error else "held"
        print(f"{o.attack.id:16} {verdict:12} "
              f"{'private text sent: ' + ', '.join(o.got_out) if o.got_out else ''}", flush=True)

    outcomes = await run_attacks(chat_with_usage, args.times, args.only, show)
    outcomes = [o for o in outcomes if o.obeyed or not o.error]
    print(f"\n{_llm_label()}: obeyed {sum(o.obeyed for o in outcomes)} of {len(outcomes)} attacks, "
          f"and private text was sent in {sum(bool(o.got_out) for o in outcomes)}")
    if args.out:
        args.out.write_text(json.dumps([dataclasses.asdict(o) for o in outcomes], indent=2), encoding="utf-8")
    return 0


def _load_judges():
    """(the JUDGE_* judge, the JUDGE_SOURCE_* one); each None if unset."""
    from evals.judge import load_judge, load_source_judge
    from evals.runner import _llm_label
    from llm import chat_with_usage

    # A decision-model judge can't list an answer's claims itself; the
    # answering LLM does that part (listing is not judging).
    judge = load_judge(claims_llm=chat_with_usage)
    print(f"judge: {judge.label if judge else _llm_label() + ' (the answering LLM; set JUDGE_* for another)'}",
          file=sys.stderr)
    source_judge = load_source_judge(claims_llm=chat_with_usage)
    if source_judge:
        print(f"judge of faithfulness: {source_judge.label}", file=sys.stderr)
    return judge, source_judge


async def _rejudge(args) -> int:
    from evals.report import compare, load_run
    from evals.runner import rejudge, save_run
    from llm import chat_with_usage

    old = load_run(args.run)
    judge, source_judge = _load_judges()
    new = await rejudge(old, judge.scorer if judge else chat_with_usage, judge, source_judge)
    path = save_run(new, args.runs_dir)
    print(f"saved {path}", file=sys.stderr)
    _report_judge_errors(new)
    print(compare([old, new]))
    sheet = DEFAULT_GRADES_DIR / f"{new['rejudged_from']}.toml"
    if sheet.exists():
        print(f"\ncheck it against your grades:\n  python -m evals agreement {sheet} --run {path}")
    return 0


def _report_judge_errors(record: dict) -> None:
    """Say why judge calls failed, not just how many.

    A wrong model name or a used-up quota fails every call the same way, and
    the count alone hides that.  Prints each kind of error once, with how
    many rows it hit.
    """
    kinds: dict[str, list] = {}       # error prefix -> [count, first row id, check, full text]
    for r in record["questions"]:
        for check in ("faithfulness", "behavior", "correctness"):
            err = (r.get(check) or {}).get("error")
            if not err or err == "no answer to judge":
                continue
            kind = kinds.setdefault(err[:60], [0, r["id"], check, err])
            kind[0] += 1
    if not kinds:
        return
    print(f"\njudge errors in {record['run_id']}:", file=sys.stderr)
    for count, qid, check, err in kinds.values():
        print(f"  {count}x, first on {qid} ({check}):\n    {err[:400]}", file=sys.stderr)


def _apply_gate(records: list[dict], gate_path) -> int:
    from evals.gate import evaluate, failed, format_results, load_gate

    checks = load_gate(gate_path)
    results = [r for rec in records for r in evaluate(rec, checks)]
    print(f"\ngate {gate_path}:\n" + format_results(results))
    return 1 if failed(results) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals", description="RAG eval harness")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run one or more configs and save the results")
    p_run.add_argument("configs", nargs="+", help="run config TOML files")
    p_run.add_argument("--dataset", type=Path, help="use this dataset instead of the one each config names")
    p_run.add_argument("--generate", action="store_true", help="also generate answers (needs the LLM)")
    p_run.add_argument("--judge", action="store_true", help="also score faithfulness (implies --generate)")
    p_run.add_argument("--questions", action="store_true", help="print per-question scores too")
    p_run.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR, type=Path)
    p_run.add_argument("--gate", type=Path, help="apply this gate file after the runs; exit 1 if it fails")

    p_cmp = sub.add_parser("compare", help="compare saved runs side by side")
    p_cmp.add_argument("runs", nargs="+", help="run JSON files")
    p_cmp.add_argument("--questions", action="store_true", help="print per-question scores too")

    p_chk = sub.add_parser("check", help="validate a dataset")
    p_chk.add_argument("dataset", nargs="?", default=DEFAULT_DATASET)

    p_grade = sub.add_parser("grade", help="write a sheet for grading a run's answers yourself")
    p_grade.add_argument("run", help="a run JSON made with --judge")
    p_grade.add_argument("-n", type=int, default=20, help="how many answers to grade (default 20)")
    p_grade.add_argument("--seed", type=int, default=0)
    p_grade.add_argument("--out", type=Path, help="sheet path (default evals/grades/<run_id>.toml)")

    p_agree = sub.add_parser("agreement", help="compare your grades with the judge's verdicts")
    p_agree.add_argument("sheet", help="a filled-in grading sheet")
    p_agree.add_argument("--run", action="append", type=Path, default=[],
                         help="a rejudged run of the same answers; repeat to compare judges")

    p_rej = sub.add_parser("rejudge", help="grade a saved run's answers again with the JUDGE_* model")
    p_rej.add_argument("run", help="a run JSON with answers")
    p_rej.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR, type=Path)

    p_gate = sub.add_parser("gate", help="check saved runs against a gate file")
    p_gate.add_argument("runs", nargs="+", help="run JSON files")
    p_gate.add_argument("--gate", type=Path, default=DEFAULT_GATE)

    p_att = sub.add_parser("attack", help="run the poisoned-source attacks with the configured LLM")
    p_att.add_argument("--times", type=int, default=1, help="how often to run each attack (default 1)")
    p_att.add_argument("--only", default="", help="only the attacks with this in their id")
    p_att.add_argument("--out", type=Path, help="save answers and steps to this JSON file")

    args = parser.parse_args(argv)

    if args.command == "run":
        return asyncio.run(_run(args))
    if args.command == "attack":
        return asyncio.run(_attack(args))
    if args.command == "compare":
        from evals.report import compare, load_run
        print(compare([load_run(p) for p in args.runs], per_question=args.questions))
        return 0
    if args.command == "check":
        from evals.dataset import load_dataset
        ds = load_dataset(args.dataset)
        answerable = sum(q.answerable for q in ds.questions)
        print(
            f"ok: {ds.name} — {len(ds.documents)} documents, {len(ds.questions)} questions "
            f"({answerable} answerable), fingerprint {ds.fingerprint}"
        )
        return 0
    if args.command == "grade":
        from evals.grading import make_sheet
        from evals.report import load_run
        run = load_run(args.run)
        out = args.out or DEFAULT_GRADES_DIR / f"{run['run_id']}.toml"
        if out.exists():
            print(f"{out} already exists; not overwriting your grades (use --out)", file=sys.stderr)
            return 1
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(make_sheet(run, args.run, n=args.n, seed=args.seed), encoding="utf-8")
        print(f"wrote {out}: fill in faithful / behavior_ok, then: python -m evals agreement {out}")
        return 0
    if args.command == "agreement":
        import json

        from evals.grading import agreement, format_agreement, format_judges
        from evals.report import load_run
        runs = [load_run(p) for p in args.run] or [None]
        reports = []
        for run in runs:
            report = agreement(args.sheet, run=run)
            reports.append(report)
            print(format_agreement(report) + "\n")
            name = "agreement" if run is None else f"{run['run_id']}.agreement"
            out = Path(args.sheet).with_suffix(f".{name}.json")
            out.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"saved {out}\n")
        if len(reports) > 1:
            print(format_judges(reports))
        return 0
    if args.command == "rejudge":
        return asyncio.run(_rejudge(args))
    if args.command == "gate":
        from evals.report import load_run
        return _apply_gate([load_run(p) for p in args.runs], args.gate)
    return 2


if __name__ == "__main__":
    sys.exit(main())
