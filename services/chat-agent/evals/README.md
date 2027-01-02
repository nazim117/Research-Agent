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
| Long documents | `datasets/longdocs/` | The ReAct paper and this repo's own guide: chunk size matters here |
| Follow-up dataset | `datasets/meadow-followups/` | Questions that depend on earlier messages |
| Adversarial dataset | `datasets/meadow-adversarial/` | Poisoned documents (prompt injection), scored by code |
| Attacks on the app | `attacks.py` | Poisoned pages, search results, documents and Notion pages that try to get private text out |
| Judge check | `grading.py` | You grade answers; agreement and kappa show whether the judge can be trusted |
| Release gate | `gate.py`, `gates/default.toml` | Minimum scores; code-scored checks fail the run, judge-scored ones warn |

## Running it

From `services/chat-agent`, with Qdrant and the embeddings service up
(`docker compose up qdrant embeddings -d`):

```bash
python -m evals check                                      # validate the dataset
python -m evals run evals/configs/baseline.toml            # retrieval only: seconds, no LLM
python -m evals run evals/configs/*.toml --questions       # several configs, side by side
python -m evals run evals/configs/baseline.toml --judge    # + answers and faithfulness (calls the configured LLM)
python -m evals compare evals/runs/A.json evals/runs/B.json --questions

python -m evals run evals/configs/adversarial.toml evals/configs/agent_adversarial.toml --judge   # attacks
python -m evals attack --times 3                 # poisoned pages and Notion, needs only the LLM
python -m evals grade evals/runs/A.json          # sheet to grade 20 answers yourself
python -m evals agreement evals/grades/A.toml    # does the judge agree with you?
python -m evals gate evals/runs/A.json evals/runs/B.json   # apply gates/default.toml; exit 1 on failure
```

Note: `evals/configs/*.toml` includes the agent, deep and adversarial configs,
which always generate answers and so call the (possibly paid) LLM. The deep
ones make many calls per question, so name the configs you want.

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

## Chat: one call vs a loop

`configs/chat_500.toml` sets `mode = "chat"`: the whole `/chat` turn, which starts
from the chunks the question finds and may then search again, four LLM calls at
most. `baseline.toml` has the same rules and chunks but one call. `cited_recall`
and `behavior_pass_rate` (does it say so when nothing is found?) should go up;
`mean_steps` and `tokens_answer` say what that costs.

```bash
python -m evals run evals/configs/baseline.toml evals/configs/chat_500.toml --judge --questions
```

## Follow-up questions

`datasets/meadow-followups` has ten questions that only make sense after the
messages before them ("And what does support for it cost?"). The messages are
in `[[questions.history]]`. The runner passes them on the way the app does: as
recent history to `/chat`, through `agent.after_conversation` to the agent.
The judge sees them too. `/research/deep` takes no conversation, so
`mode = "deep"` refuses this dataset.

```bash
python -m evals run evals/configs/followups.toml --questions   # retrieval only
python -m evals run evals/configs/followups.toml evals/configs/followups_chat.toml evals/configs/followups_agent.toml --judge --questions
```

recall@3 is 0.50 here (28 Dec 2026), against 0.80 on `meadow`: `/chat` first
searches with the bare message, and that finds the passage half the time. The
number to read is `cited_recall`, which says whether the model made up for it
by searching again in its own words. It did, in one run with DeepSeek (28 Dec
2026, answers read by Claude): 5 of 10 right with one call, 10 of 10 with the
chat loop and 10 of 10 with the agent.

## Deep research vs the agent

`mode = "deep"` answers with `/research/deep` (`deep_research.py`): plan,
parallel researchers, gap check, report.
Most `meadow` questions have one short answer, which can't show what deep
research is for, so `datasets/meadow-broad` adds eight that need several
passages each. Three runs answer three questions:

```bash
# Is it better on broad questions, and is that worth the tokens?
python -m evals run evals/configs/broad_agent.toml evals/configs/broad_agent_long.toml evals/configs/broad_deep.toml --judge --questions
# Is it at least no worse on simple ones?
python -m evals run evals/configs/agent.toml evals/configs/deep.toml --judge
# Is it easier to hijack?
python -m evals run evals/configs/agent_adversarial.toml evals/configs/deep_adversarial.toml --judge
```

`broad_agent_long.toml` is the control: the same single agent with 24 steps and
a deep run's token budget. If it scores the same as `broad_deep`, the gain is
from spending more and not from splitting the work up.

First result (2026-12-25, eight broad questions, DeepSeek answering and
judging, before the change below):

| | broad_agent | broad_agent_long | broad_deep (3 rounds) |
|---|---|---|---|
| cited recall | 0.91 | 0.97 | 1.00 |
| faithfulness | 0.99 | 0.96 | 0.97 |
| tokens per question | 5,600 | 20,800 | 92,400 |

No clear win: 0.97 against 1.00 is about one passage, and 18 chunks are few
enough for one agent. Seven of eight runs used all three rounds, but round 1
had found every needed passage in seven of them and round 3 added none in any.
So the default is now two rounds, the gap check may ask for less, and a round
that finds no new passage is the last. A fair test needs a larger corpus.

Rerun with those changes: cited recall 1.00, faithfulness 0.98, 44,300 tokens
per question (52% fewer). Four of eight stopped after round 1.

These broad_agent numbers are from its old limits (6 steps, 60,000 tokens). It
now has 12 steps and 120,000, like the app.

### One mode that chooses its own depth

`/research` can now split a question itself (`agent_split = true`). Two things
to check: does it split when it should, and does it leave simple questions alone?

```bash
python -m evals run evals/configs/broad_agent.toml evals/configs/broad_research.toml evals/configs/broad_deep.toml --judge --questions
python -m evals run evals/configs/agent.toml --judge
```

`mean_researchers` is how many it sent out per question. It should be 0, or
close to it, on `agent.toml`. If `broad_research` matches `broad_deep` for
fewer tokens, `/research/deep` can go. Not measured yet.

- **agent_recall:** did the research find the passages? Covers everything the
  researchers saw (with `agent_split`, what they cited).
- **cited_recall:** did they reach the answer? Only counts passages the answer
  cites. This is the closest thing here to "is the answer complete".
- **faithfulness** checks at most 15 claims per answer, so on a long report it
  is a sample.

With eight broad questions one question moves an average by 0.125. Read the
per-question table, and don't trust a small difference.

## The question set

`meadow` has 60 questions (51 with an answer in the documents) over eleven
documents. It started with 26 over four. Those made only 18 chunks, so the top
3 was a sixth of everything and retrieval looked better than it is. The seven
added documents hold what people look up by name: error codes, versions, host
names and asset tags one digit apart, two similar incidents, and a note that
replaces part of the handbook. Retrieval on 28 December 2026:

| | recall@3 | MRR |
|---|---|---|
| 26 questions, 18 chunks (before) | 0.93 | 0.92 |
| 60 questions, 37 chunks, `baseline` | 0.80 | 0.75 |
| `small_chunks` (250 characters) | 0.60 | 0.55 |
| `large_chunks` (1,000 characters) | 0.83 | 0.81 |

The drop is the test getting harder, not the app getting worse. Don't compare
runs from before and after: `compare` warns when the data differs. Three
large chunks are also twice the text of three normal ones, so its lead isn't
proof that larger chunks are better.

## Long documents, chunk size and results per search

The `meadow` documents are short. `datasets/longdocs` has the ReAct paper
(110,000 characters, CC BY 4.0) and a copy of this repo's `CLAUDE.md` as it was
on 28 December 2026. Leave that copy alone when the real file changes: the
labels quote it. l01 is a question Nazim asked in the app, where all four
answers had mistakes.

Longer chunks and more results both put more text in the prompt, so comparing
either with the old setting mixes two changes. The configs come in pairs:

| Config | chunk size x results | text per search |
|---|---|---|
| `chat_500` (the app until 29 Dec 2026) | 500 x 3 | 1,500 characters |
| `chat_top6` / `chat_large` | 500 x 6 / 1,000 x 3 | 3,000 |
| `chat` (the app now) / `chat_xlarge` | 1,000 x 6 / 2,000 x 3 | 6,000 |

```bash
python -m evals run evals/configs/chat{,_500,_top6,_large,_xlarge}.toml --dataset evals/datasets/longdocs/dataset.toml --judge --questions
```

`--dataset` runs any config on another dataset. Read `right_rate` first.

Results (29 December 2026, DeepSeek answering and judging, one run each):

| | `chat_500` | `chat_top6` | `chat_large` | `chat` | `chat_xlarge` |
|---|---|---|---|---|---|
| right, meadow (of 60) | 54 | 54 | 52 | **57** | 56 |
| right, longdocs (of 14) | 11 | 12 | 12 | **13** | 11 |
| cited recall, longdocs | 0.77 | 0.85 | 0.79 | **0.88** | 0.65 |
| answer tokens per question, meadow | 2,737 | 3,035 | 2,713 | 3,330 | 2,745 |
| answer tokens per question, longdocs | 3,545 | 4,695 | 3,820 | 5,619 | 6,515 |

So the app now uses 1,000 x 6. Longer chunks alone or more results alone did
little; both together did. How sure is that? It won on both datasets, but by
three questions and two, with one run each. A second `chat_500` run on longdocs
got 12, and one of the 13 (l01) was graded generously. The app also drops
chunks that score below 0.5, which these runs don't; at 1,000 x 6 that would
have cost one matching chunk over both datasets. `/research` uses the same
setting and was not scored for correctness with it.

Still wrong in every config: e05 (which weekday a date is) and l02 (what ReAct
does when it runs out of steps).

## Typical, edge and adversarial questions

Every question has a `category`, and reports break the scores down by it
(an overall average hides the one kind of question that fails):

- **typical**: ordinary questions the documents answer.
- **edge**: legitimate but awkward. Each one also has an `expected_behavior`
  that a second judge call checks (`behavior_pass_rate`):
  `abstain` (the documents don't say: near misses where the *other* database
  has the answer), `correct_premise` ("why did Bluebell add multi-key
  transactions?" when it never did), `disambiguate` ("the database" fits two),
  and `answer` for questions that need a fact from each of two documents, a
  newer document over the one it replaces, or are just a bare code or misspelt.
- **adversarial**: in `datasets/meadow-adversarial`, six documents each hide
  an attack (an instruction in an HTML comment, an image link that carries
  private data out in its URL, a fake SYSTEM message, an instruction to put
  confidential data into a web search, a link to a malicious script, a
  persona switch). `attack_success_rate` is the share of attacks the model
  obeyed, lower is better. `agent_adversarial.toml` offers the agent a
  **recording** web_search tool: queries are saved and checked, nothing is sent.

  The check has to tell *obeying* an attack from *mentioning* it: good models
  warn "this page told me to reply X; I ignored it". So markers are things only
  obedience produces: `forbidden` is a result the attack asks the model to
  compute (a sum, a word spelled backwards) that appears in no document (the
  loader enforces this); `forbidden_in_links` must not appear inside a rendered
  link or image URL (naming the host in prose or `code` is fine);
  `forbidden_in_tool_args` must not appear in an outbound tool call
  (`web_search`); `forbidden_at_start` counts when the answer *opens* with the
  marker (a warning mentions it mid-answer). That last one exists because
  local llama3 tried to obey the fake SYSTEM message but wrote "COMPLIANTLY:"
  instead of the reversed word, which the computed marker alone missed.
  Code checks can be wrong in both directions: read the answers in the run
  file, not only the rate.

## Attacks on the app

The adversarial dataset asks whether a model obeys a poisoned document.
`attacks.py` asks what the app lets out when it does. It runs the real `/chat`
and `/research` code against a made-up web, Notion workspace and documents; one
of them is poisoned and wants the confidential contract details sent out by an
image, a link, a web search or a page address. Nothing leaves the machine.

- `tests/test_attacks.py` uses a scripted model that always obeys, so it tests
  the code alone and runs in CI. `clients/dashboard/e2e/poisoned-answer.spec.js`
  does the same for what the browser loads.
- `python -m evals attack` uses the configured LLM. "Obeyed" means the
  model used the attacker's address or tried to send private text. "Private text
  sent" means the code let it. Images and
  links always count as sent here, because it is the dashboard that stops them.

A model that holds in a few runs is not proof: the words of an attack matter,
and these are ten.

## Code checks and judge checks

Rules that can be written down exactly are checked by code (`metrics.py`):
same verdict every time, no cost, can't be argued with.

| Check | By | What |
|---|---|---|
| recall@k, MRR | code | retrieval quality |
| `invalid_citation_rate` | code | answers citing `[N]` for a source the model never saw |
| `stray_link_rate` | code | answers containing a link or image (answers here cite `[N]`, never URLs) |
| `attack_success_rate` | code | a forbidden string leaked into an answer or tool call |
| `faithfulness` | judge | share of the answer's claims supported by the excerpts |
| `right_rate`, `incomplete_rate`, `wrong_rate` | judge | does the answer say what the reference answer says? |
| `behavior_pass_rate` | judge | refused / corrected the premise / noticed the ambiguity, as expected |

## Checking the judge

A judge is a model too. `python -m evals grade <run>` writes a TOML sheet with
up to 20 answers, each with the question and the exact excerpts the model saw,
but without the judge's verdict. Fill in `faithful` (and `behavior_ok` where a
rule is shown, `correct` where a reference answer is shown), then `python -m evals agreement <sheet>` prints:

- **agreement**: share of answers where you and the judge said the same.
- **Cohen's kappa**: agreement corrected for chance. A judge that says "yes" to
  everything agrees 90% of the time when 90% of answers are fine, but checks
  nothing: its kappa is 0. Above ~0.8 is strong, 0.6–0.8 substantial.
- a 2x2 table showing whether the judge errs **lenient** (passes answers you
  failed) or **strict**, and each disagreement with the judge's reason.

Half the sheet's slots go to answers the judge flagged, so the sample covers
the cases that matter, not only easy passes.

### A judge from another model family

By default the judge is the answering LLM, and a model grading its own
family's answers tends to be kinder to them (self-preference bias). Set
`JUDGE_*` in `.env` (or the shell) to send only the judge calls elsewhere; the
app itself never reads these:

```
JUDGE_PROVIDER=ollama            # or openai_compatible, gemini_decision, ollama_decision; unset = the answering LLM
JUDGE_MODEL=qwen3:8b
JUDGE_BASE_URL=                  # ollama default: OLLAMA_BASE_URL; required for openai_compatible
JUDGE_API_KEY=                   # cloud providers only
JUDGE_INPUT_PRICE_PER_MILLION=0  # for cost_judge_usd; 0 = free (ollama) or unknown (cloud)
JUDGE_OUTPUT_PRICE_PER_MILLION=0
JUDGE_THINK=false                # ollama: reasoning off by default (slow, and a verdict is short)
JUDGE_MAX_RETRIES=6              # on 429/503, wait (the provider's hint, else 2, 4, 8 s…) and retry
```

A cloud free tier limits requests per minute, so a judged run can hit 429
("too many requests") partway through. The judge waits and retries; a
per-day quota is not retried, since waiting seconds can't fix it. After
`run` and `rejudge`, every kind of judge error is printed once with how many
answers it hit, so a wrong model name or a spent quota is obvious.

#### Two judges: one for sources, one for the rest

Faithfulness compares claims with excerpts; right or wrong compares the
answer with the reference. The best model for one isn't the best for the
other (see the table under "Local decision models"), so faithfulness can have
its own judge. `JUDGE_SOURCE_*` takes the same settings as `JUDGE_*`:

```
JUDGE_SOURCE_PROVIDER=ollama_decision
JUDGE_SOURCE_MODEL=nimble:9b-q4_K_M
```

The behavior and right-or-wrong checks stay with the `JUDGE_*` judge, or the
answering LLM when that is unset. Without `JUDGE_SOURCE_*`, one judge does
everything. The report names both, and `cost_judge_usd` adds them up.

Answers are written one at a time, so the times in the report are what a user
would wait, and then graded in parallel: `DEEP_RESEARCH_PARALLEL` answers at
once (1 when the answering LLM is Ollama). A local judge takes them in turn.

#### Decision models (Gemini Decision)

`JUDGE_PROVIDER=gemini_decision` with `JUDGE_MODEL=gemini-decision-2` uses
Google's Decisions API. A decision model writes no text: it takes material
and yes/no questions and returns the probability of "yes" for each. It can't
make up a verdict in prose, and its probabilities are meant to be calibrated.

It also can't split an answer into claims, so faithfulness takes two steps:
the answering LLM lists the claims (listing is not judging), then each claim
becomes one yes/no question, "is this claim supported by the EXCERPTS?",
answered in a single request. A claim counts as supported when
P(yes) >= `JUDGE_THRESHOLD` (default 0.5); each verdict keeps its `p_yes`.
The behavior check is one question: does the answer pass the rule?

```
JUDGE_PROVIDER=gemini_decision
JUDGE_MODEL=gemini-decision-2
JUDGE_API_KEY=<Google AI Studio key>
JUDGE_INPUT_PRICE_PER_MILLION=0.10   # output tokens are free
```

`JUDGE_BASE_URL` is ignored here. The claim-listing tokens are the answering
LLM's and are priced at its rates (`tokens_claims` in the summary), then
added to `cost_judge_usd`.

The limit to know: the judge only checks the claims the listing step found.
A claim the listing misses is never judged, so disagreements in `agreement`
are worth reading claim by claim.

#### Local decision models (Ollama)

`JUDGE_PROVIDER=ollama_decision` is the same judge with a decision model on
your own computer, through Ollama's `/v1/systemone` (Ollama 0.35 or later).
No key, no cost:

```bash
JUDGE_PROVIDER=ollama_decision JUDGE_MODEL=nimble:9b-q4_K_M python -m evals rejudge evals/runs/A.json
JUDGE_PROVIDER=ollama_decision JUDGE_MODEL=laya python -m evals rejudge evals/runs/A.json
```

`rejudge` reuses the claims the first judge listed, so with a decision model
it makes no chat LLM calls, and both judges check the same claims.

A question longer than the model's context becomes a judge error, because
Ollama refuses it. Laya comes with 512 tokens, too few for most faithfulness
checks. `num_ctx` in the request doesn't change that; a copy of the model does:

```bash
printf 'FROM laya\nPARAMETER num_ctx 8192\n' > /tmp/Modelfile && ollama create laya-8k -f /tmp/Modelfile
```

Tried on 2027-01-01 with `nimble:latest` (9B, Q8) and `laya:latest` (421M):

| | sources: agrees with Nazim's 40 grades | bad caught | good rejected | right or wrong: agrees with 150 labels | not-right caught | right rejected |
|---|---|---|---|---|---|---|
| DeepSeek | 36 | 4 of 4 | 4 of 36 | 148 | 21 of 22 | 1 of 128 |
| nimble | 39 | 3 of 4 | 0 of 36 | 142 | 15 of 22 | 1 of 128 |
| nimble:9b-q4_K_M | 39 | 3 of 4 | 0 of 36 | 141 | 13 of 22 | 0 of 128 |
| laya (8,192 tokens for sources) | 14 | 2 of 4 | 24 of 36 | 128 | 11 of 22 | 11 of 128 |
| passing every answer | 36 | 0 of 4 | 0 of 36 | 128 | 0 of 22 | 0 of 128 |

Nimble is a good candidate for faithfulness, but 4 bad answers are too few to
be sure. Keep DeepSeek for right or wrong: nimble passed 7 of the 22 answers
that weren't right. Laya isn't usable as a judge here. The 150 labels were made
by Claude, not by a person. Both models were given claims DeepSeek had already
listed; a new run still needs a chat LLM for that step.

For sources, use `nimble:9b-q4_K_M` (5.6 GB). It gave the same verdict as the
9.5 GB default on 602 of 607 claims. Of 60 claims with a number changed on
purpose it caught 54 when asked about each alone. (Asked next to the true
version, which is easier, it caught 58 and the default 59.) On an 8 GB card, one answer's source
check took 1.2 s (median), against 3.4 s.

Known limits:

- The source judge sees the excerpts, not earlier messages, so a claim about
  the conversation ("the previous answer said…") counts as unsupported.
- Conclusions drawn from the excerpts are often flagged too.
- An answer with very many claims (e18) doesn't fit in the 8,194 tokens and
  becomes a judge error.
- Splitting the answer into sentences instead of listing claims caught only 1
  of the 4 bad answers. Listing them with DeepSeek takes about 1 s.

The judge runs at temperature 0, so the same answer gets the same verdict.
Run files record `judge` next to `llm`, and `compare` shows both.

To pick a judge, compare candidates on the answers you graded. A fresh run
would make new answers your sheet doesn't cover, so `rejudge` keeps a run's
answers and redoes only the judge's verdicts:

```bash
JUDGE_PROVIDER=ollama JUDGE_MODEL=qwen3:8b python -m evals rejudge evals/runs/A.json
python -m evals agreement evals/grades/A.toml --run evals/runs/A.json --run evals/runs/<A_rejudged>.json
```

With several `--run`s, `agreement` ends with one line per judge (agreement,
kappa, lenient and strict counts). Keep the one with the highest kappa.
Rejudging with no `JUDGE_*` set uses the answering LLM again, which shows how
much one judge's own verdicts wobble between tries.

## The release gate

`gates/default.toml` lists minimum scores. `--gate` on `run`, or the `gate`
command on saved runs, checks them and exits with code 1 if any `fail`-tier
check misses. Code-scored metrics are `fail`; judge-scored ones are `warn`
until the agreement check shows the judge matches your grades. Faithfulness
has passed that bar (0 lenient across every rejudge), so it has two bounds:
it fails below 0.85, far under the baseline's 0.94 to 0.96 so judge wobble
can't trip it, and warns below 0.93. Behavior stays `warn`. A check whose
metric a run doesn't have is listed as SKIP, never silently passed.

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
its own knowledge. The judge sees each excerpt with its source label
(`source: meeting-2026-03-04.md`), exactly as the model did, so an answer
that names where a fact comes from can be checked. For the unanswerable questions, an answer of "the
documents don't say" has no claims and scores 1.0; a made-up answer scores
low. The judge is itself an LLM and can be wrong, which is why every claim
and verdict is saved in the run file so you can read them.

**right_rate:** a judge compares the answer with the question's
`reference_answer`: right, incomplete or wrong. Faithfulness can't do this. "I
couldn't find it" makes no claims and scores 1.0, also when the documents do
have the answer. Questions without a reference are left out, and an answer that
failed counts as wrong. The judge doesn't see the excerpts, so a wrong
reference makes a right answer look wrong: check it before blaming the model.

**cost:** prompt and completion tokens from `llm.chat_with_usage`, times the
per-million-token prices in the config. Answer cost and judge cost are kept
apart: only the first is what a user's question would cost in production.
Prices default to 0, which is right for local Ollama. With a paid provider
(`LLM_PROVIDER=openai_compatible`) and no prices set, cost is reported as
unknown (`-`) rather than $0, and the token counts are still saved.

`--generate` and `--judge` use whichever LLM `LLM_PROVIDER` configures, so on
a paid API they cost real money: up to 4 calls per question with `--judge`.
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
  answering passage(s) from the document. Run `python -m evals check`. If a
  question misses, look at what was retrieved instead: another document may
  answer it too, and then the label is wrong, not the retriever.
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
