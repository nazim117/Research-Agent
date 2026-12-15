# Command line:  python -m evals <command>   (run from services/chat-agent)
#
#   python -m evals run evals/configs/baseline.toml [more configs...] [--generate] [--judge]
#   python -m evals compare evals/runs/A.json evals/runs/B.json [--questions]
#   python -m evals check [dataset.toml]     validate a dataset without running anything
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
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals", description="RAG eval harness")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run one or more configs and save the results")
    p_run.add_argument("configs", nargs="+", help="run config TOML files")
    p_run.add_argument("--generate", action="store_true", help="also generate answers (needs the LLM)")
    p_run.add_argument("--judge", action="store_true", help="also score faithfulness (implies --generate)")
    p_run.add_argument("--questions", action="store_true", help="print per-question scores too")
    p_run.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR, type=Path)

    p_cmp = sub.add_parser("compare", help="compare saved runs side by side")
    p_cmp.add_argument("runs", nargs="+", help="run JSON files")
    p_cmp.add_argument("--questions", action="store_true", help="print per-question scores too")

    p_chk = sub.add_parser("check", help="validate a dataset")
    p_chk.add_argument("dataset", nargs="?", default=DEFAULT_DATASET)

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
    return 2


if __name__ == "__main__":
    sys.exit(main())
