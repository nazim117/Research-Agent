# Command line:  python -m evals <command>   (run from services/chat-agent)
#
#   python -m evals run evals/configs/baseline.toml [more configs...] [--generate] [--judge]
#   python -m evals compare evals/runs/A.json evals/runs/B.json [--questions]
#   python -m evals check [dataset.toml]     validate a dataset without running anything
#   python -m evals grade evals/runs/A.json [-n 20]   write a sheet to grade answers yourself
#   python -m evals agreement evals/grades/A.toml     judge vs your grades
#   python -m evals gate evals/runs/A.json [...] [--gate evals/gates/default.toml]
#   python -m evals run ... --gate evals/gates/default.toml   run, then apply the gate
#
# `run` needs Qdrant and the embeddings service (docker compose up qdrant
# embeddings -d).  --generate and --judge also need the configured LLM.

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
    if args.generate or args.judge:
        configs = [
            dataclasses.replace(c, generate=True, judge=args.judge or c.judge) for c in configs
        ]

    vstore = VectorStore(url=settings.qdrant_url)
    await vstore.ensure_collection(settings.qdrant_docs_collection, dim=768)
    deps = RunnerDeps(vstore=vstore, llm=chat_with_usage)

    records = []
    for cfg in configs:
        print(f"running {cfg.name} …", file=sys.stderr)
        record = await run_eval(cfg, deps)
        path = save_run(record, args.runs_dir)
        print(f"  saved {path}", file=sys.stderr)
        records.append(record)

    print(compare(records, per_question=args.questions))
    if args.gate:
        return _apply_gate(records, args.gate)
    return 0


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

    p_gate = sub.add_parser("gate", help="check saved runs against a gate file")
    p_gate.add_argument("runs", nargs="+", help="run JSON files")
    p_gate.add_argument("--gate", type=Path, default=DEFAULT_GATE)

    args = parser.parse_args(argv)

    if args.command == "run":
        return asyncio.run(_run(args))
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

        from evals.grading import agreement, format_agreement
        report = agreement(args.sheet)
        print(format_agreement(report))
        out = Path(args.sheet).with_suffix(".agreement.json")
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nsaved {out}")
        return 0
    if args.command == "gate":
        from evals.report import load_run
        return _apply_gate([load_run(p) for p in args.runs], args.gate)
    return 2


if __name__ == "__main__":
    sys.exit(main())
