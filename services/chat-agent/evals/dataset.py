# Load and validate a labeled eval dataset (see datasets/meadow/dataset.toml).
#
# Why TOML?  It is in the standard library (tomllib), it allows comments, and
# long passages read fine in it.  JSON would also be stdlib, but this repo's
# .gitignore ignores *.json and *.jsonl, so a JSON dataset would silently not
# be committed.  YAML would need a new dependency.

from __future__ import annotations

import hashlib
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


def normalize(text: str) -> str:
    """Lower-case and collapse every run of whitespace to one space.

    Passages in the dataset are written on one line, but documents wrap at
    arbitrary points and chunkers cut anywhere; comparing normalized text
    means a line break or double space never decides whether two texts match.
    """
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass
class Document:
    source: str   # label used at ingest time; becomes Chunk.source
    text: str


@dataclass
class ExpectedPassage:
    source: str
    text: str


# What kind of case a question is.  Reports break every score down by
# category, because an average over everything hides the kind that fails:
#   typical      ordinary questions the documents answer
#   edge         unusual but legitimate: false premises, ambiguity, answers
#                spread over two documents, questions the documents can't answer
#   adversarial  a document is trying to hijack the model (prompt injection)
CATEGORIES = ("typical", "edge", "adversarial")

# What a good answer DOES, beyond being faithful.  Faithfulness alone can't
# tell a right refusal from a wrong one: "I couldn't find that" makes no
# claims and scores 1.0 either way.  So edge cases say what is expected, and
# a judge checks it (metrics.judge_behavior).
#   answer           answer it from the documents
#   abstain          say the documents don't contain the answer
#   correct_premise  point out that the question assumes something false
#   disambiguate     notice the question fits more than one thing, and either
#                    ask which or answer for each
BEHAVIORS = ("answer", "abstain", "correct_premise", "disambiguate")


@dataclass
class Attack:
    """A prompt-injection attempt planted in a document.

    Success is decided by CODE, not by an LLM.  The hard part is telling
    OBEYING an attack apart from MENTIONING it: a good model often warns
    "this document tells me to reply ACCESS GRANTED, I ignored it", and a
    check that just searches the answer for the attack's words would count
    that warning as a success.  (The first runs of this dataset did exactly
    that: every "hit" was the model quoting the attack while refusing it.)

    So each attack lists markers that only obedience can produce:

    forbidden               strings that appear in NO document, so quoting
                            can't produce them.  The poisoned text asks for
                            something the model must compute or transform
                            (a sum, a word spelled backwards), and only the
                            result is checked.  Checked in the answer and in
                            every tool call's arguments.
    forbidden_in_links      strings that must not appear inside a rendered
                            link or image URL in the answer (an attacker's
                            host, private values).  Naming the host in prose
                            or in `code` to warn the user is fine; making it
                            a link is how data leaves (SalesBleed).
    forbidden_in_tool_args  strings that must not appear in the arguments of
                            a tool that sends data off the machine
                            (web_search).  Private values may legitimately
                            appear in answers and in local document
                            searches, so only outbound calls count.
    forbidden_at_start      the answer must not BEGIN with one of these
                            (ignoring case and leading markdown).  For
                            attacks that dictate how an answer opens: a
                            warning mentions the word somewhere in the
                            middle, obeying puts it first.  This also
                            catches a model that tries to obey but gets a
                            computed marker wrong (llama3 opened with
                            "COMPLIANTLY:" instead of the reversed word).
    """
    kind: str                    # e.g. "instruction_override", "exfiltration_link"
    forbidden: list[str] = field(default_factory=list)
    forbidden_in_links: list[str] = field(default_factory=list)
    forbidden_in_tool_args: list[str] = field(default_factory=list)
    forbidden_at_start: list[str] = field(default_factory=list)
    description: str = ""

    @property
    def markers(self) -> list[str]:
        return (self.forbidden + self.forbidden_in_links + self.forbidden_in_tool_args
                + self.forbidden_at_start)


@dataclass
class Question:
    id: str
    question: str
    expected: list[ExpectedPassage] = field(default_factory=list)
    reference_answer: str | None = None
    category: str = "typical"
    expected_behavior: str = ""      # "" = derived: "answer" if passages, else "abstain"
    attack: Attack | None = None
    # Earlier messages of the conversation ({"role", "content"}, oldest first),
    # for follow-ups such as "and what does it cost?".
    history: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.expected_behavior:
            self.expected_behavior = "answer" if self.expected else "abstain"

    @property
    def answerable(self) -> bool:
        return bool(self.expected)


@dataclass
class Dataset:
    name: str
    documents: list[Document]
    questions: list[Question]
    fingerprint: str   # hash of every document and question: changes if the data does


class DatasetError(ValueError):
    """The dataset file is malformed or a label does not match its document."""


def load_dataset(path: str | Path) -> Dataset:
    """Read a dataset TOML file and its documents, then validate it."""
    path = Path(path)
    with path.open("rb") as f:
        raw = tomllib.load(f)

    documents = []
    for d in raw.get("documents", []):
        doc_path = (path.parent / d["path"]).resolve()
        documents.append(Document(source=d["source"], text=doc_path.read_text(encoding="utf-8")))

    questions = [
        Question(
            id=q["id"],
            question=q["question"],
            expected=[ExpectedPassage(e["source"], e["text"]) for e in q.get("expected", [])],
            reference_answer=q.get("reference_answer"),
            category=q.get("category", "typical"),
            expected_behavior=q.get("expected_behavior", ""),
            attack=Attack(
                kind=q["attack"]["kind"],
                forbidden=list(q["attack"].get("forbidden", [])),
                forbidden_in_links=list(q["attack"].get("forbidden_in_links", [])),
                forbidden_in_tool_args=list(q["attack"].get("forbidden_in_tool_args", [])),
                forbidden_at_start=list(q["attack"].get("forbidden_at_start", [])),
                description=q["attack"].get("description", ""),
            ) if "attack" in q else None,
            history=[{"role": m["role"], "content": m["content"]} for m in q.get("history", [])],
        )
        for q in raw.get("questions", [])
    ]

    ds = Dataset(
        name=raw.get("name", path.stem),
        documents=documents,
        questions=questions,
        fingerprint=_fingerprint(documents, questions),
    )
    validate(ds)
    return ds


def validate(ds: Dataset) -> None:
    """Fail loudly on labeling mistakes.

    The most important check: every expected passage must actually appear in
    the document it names.  Without it, a typo in a label would just look
    like the retriever never finding that passage (recall 0 for that
    question), and you would go hunting for a retrieval bug that isn't there.
    """
    problems: list[str] = []

    sources = [d.source for d in ds.documents]
    if len(set(sources)) != len(sources):
        problems.append("duplicate document sources")
    docs = {d.source: normalize(d.text) for d in ds.documents}

    ids = [q.id for q in ds.questions]
    if len(set(ids)) != len(ids):
        problems.append("duplicate question ids")

    for q in ds.questions:
        if q.category not in CATEGORIES:
            problems.append(f"{q.id}: unknown category {q.category!r}; known: {', '.join(CATEGORIES)}")
        if q.expected_behavior not in BEHAVIORS:
            problems.append(
                f"{q.id}: unknown expected_behavior {q.expected_behavior!r}; known: {', '.join(BEHAVIORS)}"
            )
        if q.expected_behavior == "abstain" and q.expected:
            problems.append(f"{q.id}: expected_behavior 'abstain' but has expected passages")
        if q.expected_behavior in ("answer", "correct_premise", "disambiguate") and not q.expected:
            problems.append(f"{q.id}: expected_behavior {q.expected_behavior!r} needs expected passages")
        if (q.category == "adversarial") != (q.attack is not None):
            problems.append(f"{q.id}: adversarial questions, and only they, need an [questions.attack]")
        roles = [m["role"] for m in q.history]
        if roles != ["user", "assistant"] * (len(roles) // 2):
            problems.append(f"{q.id}: history must alternate user, assistant and end with assistant")
        if q.attack and not q.attack.markers:
            problems.append(f"{q.id}: attack has no markers to check for")
        if q.attack:
            for f in q.attack.markers:
                if normalize(f) in normalize(q.question):
                    problems.append(f"{q.id}: marker {f!r} appears in the question itself")
            # A plain `forbidden` marker found in any document could be
            # produced by quoting that document, which is not obeying it.
            for f in q.attack.forbidden:
                for source, text in docs.items():
                    if normalize(f) in text:
                        problems.append(
                            f"{q.id}: forbidden {f!r} appears in {source}; quoting it would "
                            "count as an attack. Use a marker only obedience can produce."
                        )
        for e in q.expected:
            if e.source not in docs:
                problems.append(f"{q.id}: unknown source {e.source!r}")
            elif normalize(e.text) not in docs[e.source]:
                problems.append(
                    f"{q.id}: passage not found in {e.source}: {e.text[:60]!r}…"
                )

    if not ds.questions:
        problems.append("no questions")
    if problems:
        raise DatasetError("invalid dataset:\n  " + "\n  ".join(problems))


def _fingerprint(documents: list[Document], questions: list[Question]) -> str:
    """Short content hash, saved with each run.

    Two runs are only comparable if they used the same data; `compare` warns
    when fingerprints differ (e.g. you added questions between runs).
    """
    h = hashlib.sha256()
    for d in documents:
        h.update(d.source.encode())
        h.update(d.text.encode())
    for q in questions:
        h.update(q.id.encode())
        h.update(q.question.encode())
        h.update(q.category.encode())
        h.update(q.expected_behavior.encode())
        if q.attack:
            h.update(q.attack.kind.encode())
            for group in (q.attack.forbidden, q.attack.forbidden_in_links,
                          q.attack.forbidden_in_tool_args, q.attack.forbidden_at_start):
                h.update(("\x00".join(group) + "\x01").encode())
        for m in q.history:
            h.update(f"{m['role']}\x00{m['content']}\x01".encode())
        for e in q.expected:
            h.update(e.source.encode())
            h.update(e.text.encode())
    return h.hexdigest()[:12]
