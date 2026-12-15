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


@dataclass
class Question:
    id: str
    question: str
    expected: list[ExpectedPassage] = field(default_factory=list)
    reference_answer: str | None = None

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
        for e in q.expected:
            h.update(e.source.encode())
            h.update(e.text.encode())
    return h.hexdigest()[:12]
