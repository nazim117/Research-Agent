# Runs the eval harness for real on the starter dataset: real Qdrant, real
# embeddings service, retrieval only (no LLM).  Reuses the integration-tier
# fixtures from conftest.py, so it is skipped when either service is down.
#
# The threshold is deliberately loose.  This test checks that the harness
# works end to end and that retrieval isn't broken; the exact numbers are
# what `python -m evals run` is for.

import pytest

from config import settings
from evals.run_config import RunConfig
from evals.runner import RunnerDeps, run_eval

pytestmark = pytest.mark.integration


async def test_baseline_retrieval_on_starter_dataset(real_vstore, qdrant_up, embeddings_up):
    async def no_llm(_):
        raise AssertionError("retrieval-only run called the LLM")

    rec = await run_eval(RunConfig(name="integration"), RunnerDeps(vstore=real_vstore, llm=no_llm))

    s = rec["summary"]
    assert s["recall@5"] >= 0.7, s
    assert s["mrr"] >= 0.5, s

    # The run's throwaway project was cleaned up.
    left = await real_vstore.scroll_payloads(
        settings.qdrant_docs_collection, project_id=rec["project_id"],
    )
    assert left == []
