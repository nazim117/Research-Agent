# RAG eval harness

The integration tests check that the pipeline *works*. This harness checks how
*good* it is, with numbers you can compare between configurations: "is chunk
size 250 better than 500?" becomes a command instead of a hunch.

It has three parts:

| Part | File | What it is |
|---|---|---|
| Labeled dataset | `datasets/meadow/dataset.toml` | Questions, each with the passages that answer it, and an optional reference answer |
| Runner | `runner.py`, `run_config.py`, `configs/*.toml` | Ingests the documents with a config's chunking, retrieves for every question, optionally generates and judges answers |
| Metrics + reports | `metrics.py`, `report.py` | recall@k, MRR, faithfulness, tokens and cost; saved per run to `runs/`, compared side by side |

## Running it

From `services/chat-agent`, with Qdrant and the embeddings service up
(`docker compose up qdrant embeddings -d`):

```bash
python -m evals check                                      # validate the dataset
python -m evals run evals/configs/baseline.toml            # retrieval only: seconds, no LLM
python -m evals run evals/configs/*.toml --questions       # several configs, side by side
python -m evals run evals/configs/baseline.toml --judge    # + answers and faithfulness (calls the configured LLM)
python -m evals compare evals/runs/A.json evals/runs/B.json --questions
```

Every run is saved to `evals/runs/<timestamp>_<config name>.json` with its
full config, the dataset fingerprint, the git commit, the summary and every
question's retrieved chunks. Runs stay local (`*.json` is gitignored).

## Agent vs plain RAG

`configs/agent.toml` sets `mode = "agent"`: answers come from the `/research`
loop in `agent.py` instead of one `/chat`-style LLM call. The agent searches
with queries of its own (top_k chunks per search, no web search) until it
answers or hits `agent_max_steps` / `agent_max_tokens`. Run it next to the
baseline to see what the loop buys and what it costs:

```bash
python -m evals run evals/configs/baseline.toml evals/configs/baseline_top5.toml evals/configs/agent.toml --judge --questions
```

`baseline_top5.toml` is the control: the agent sees about 5 chunks per
question across its searches, so compare it with plain RAG given 5 chunks,
not only with the 3-chunk baseline. Otherwise "more context" looks like
"the loop helped".

Agent runs add these rows:

- **agent_recall:** recall over every chunk the agent saw across all its
  searches. Not ranked, so not directly comparable with recall@k. It asks
  whether the agent ever found the passages.
- **mean_steps / mean_searches:** LLM calls and tool calls per question.
- **stop_reasons:** how many questions ended `answered`, `max_steps`,
  `budget` or `llm_error`. Anything but `answered` counts in `answer_errors`
  and is not judged (an empty answer would otherwise score 1.0).

The agent is judged against every chunk it saw, and its token count (and
cost) is the sum over all its steps. The recall@k and MRR rows still score
one search with the question's own words, so they are the same in both
modes.

## The metrics, in plain terms

**recall@k:** of the passages that answer a question, what fraction made it
into the top k retrieved chunks? If recall@3 is 0.8, then on average 80% of
the needed text reached the prompt (with `top_k = 3`). The LLM can't use what
retrieval didn't hand it, so this is the ceiling on answer quality.

**MRR (mean reciprocal rank):** for each question, take 1 / (position of the
first useful chunk): 1.0 if it was first, 0.5 if second, 0.33 if third, 0 if
it never showed up. Average over questions. Recall asks *whether* the answer
was found; MRR asks *how high up*. It matters because models pay most
attention to the first excerpts, and because a smaller top_k is cheaper.

**faithfulness:** a judge LLM splits the generated answer into claims and
checks each one against the chunks the model was shown. Score = supported /
total. Low faithfulness means the model is inventing things or answering from
its own knowledge. For the unanswerable questions, an answer of "the
documents don't say" has no claims and scores 1.0; a made-up answer scores
low. The judge is itself an LLM and can be wrong, which is why every claim
and verdict is saved in the run file so you can read them.

**cost:** prompt and completion tokens from `llm.chat_with_usage`, times the
per-million-token prices in the config. Answer cost and judge cost are kept
apart: only the first is what a user's question would cost in production.
Prices default to 0, which is right for local Ollama. With a paid provider
(`LLM_PROVIDER=openai_compatible`) and no prices set, cost is reported as
unknown (`-`) rather than $0, and the token counts are still saved.

`--generate` and `--judge` use whichever LLM `LLM_PROVIDER` configures, so on
a paid API they cost real money: about 2 calls per question with `--judge`.
The judge is the same model as the answerer unless `RunnerDeps.judge_llm`
says otherwise; a model grading its own answers is a known weak spot of
LLM-as-judge.

## Why passages are labeled by text, not chunk id

A chunk id like "bluebell.md chunk 4" only means something for one chunk size.
Change chunk size from 500 to 250 and chunk 4 is a different piece of text,
so every label would be wrong. Passage text doesn't change, so one dataset
works for every config.

A retrieved chunk counts as carrying a passage when they share a contiguous
run of text at least half as long as the *shorter* of the two
(`metrics.MATCH_THRESHOLD`), and at least 40 characters long
(`MIN_MATCH_CHARS`, so a tiny leftover chunk can't count). That way a big chunk that contains the whole
passage matches, a small chunk that lies inside a long passage matches, and a
chunk that only clips the first few words doesn't. The loader also checks
that every passage really appears in its document, so a typo fails at load
time instead of showing up as a mysterious recall of 0.

## Adding things

- **Questions:** add a `[[questions]]` block to the dataset and copy the
  answering passage(s) from the document. Run `python -m evals check`.
  Adding questions changes the dataset fingerprint; `compare` warns when runs
  used different data.
- **A config:** copy a file in `configs/`. Every key and default is in
  `run_config.py`; unknown keys are rejected so typos don't silently fall back
  to defaults.
- **Hybrid search or a reranker:** write a class with the `rag.Retriever`
  interface, register it in `RETRIEVERS` in `run_config.py`, and set
  `retriever = "<name>"` (plus `retriever_options`) in a config. The runner,
  metrics and reports don't change.

## What the runner deliberately does not do

It doesn't call `chat_pipeline.run_chat` or `retrieve`. Those read
conversation history and memory, and `run_chat` writes each turn into memory.
Evals must not depend on whatever chats happened before, or leave their
questions behind. The runner calls the retriever directly, builds the prompt
with the same pure `build_prompt` production uses, and calls the LLM. It
ingests into a throwaway `eval-<uuid>` project and deletes it afterwards.
