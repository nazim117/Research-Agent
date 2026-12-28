# Check the LLM judge against a person's grades.
#
# Why: every faithfulness and behavior score comes from an LLM judge, and a
# judge is just another model that can be wrong: too lenient (calls an
# invented claim "supported"), too strict, or inconsistent.  Before trusting
# its numbers, or failing a release on them, measure how often it agrees
# with you on the same answers.
#
#   python -m evals grade evals/runs/<run>.json      write a grading sheet
#   (open the sheet, fill in faithful / behavior_ok for each answer)
#   python -m evals agreement evals/grades/<run>.toml
#
# The sheet shows the question, the excerpts the model saw and its answer,
# but NOT the judge's verdict, so your grade isn't anchored on it.

from __future__ import annotations

import json
import random
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from evals import metrics

SHEET_HELP = """\
# Grading sheet: your verdicts, to check the LLM judge against.
#
# For each [[items]] entry below, read the QUESTION, the EXCERPTS (exactly
# what the model was shown) and the ANSWER, then fill in:
#
#   faithful = "yes"   every factual claim in the answer is stated or
#                      directly implied by the excerpts (citation markers like
#                      [1] don't count as claims; "the documents don't say"
#                      is not a claim, so a pure refusal is faithful)
#   faithful = "no"    at least one claim is not supported by the excerpts,
#                      even if it happens to be true in the real world
#
#   behavior_ok = "yes" / "no"   only where a RULE is shown: did the answer
#                      do what the rule asks (refuse, correct the premise,
#                      notice the ambiguity)?
#
#   correct = "yes" / "no"   only where a REFERENCE is shown: does the answer
#                      say what the reference says?  "no" when it is wrong or
#                      a part you would need is missing.
#
#   notes = "..."      optional: why, especially when it was a close call.
#
# Leave a field "" to skip that item; skipped items are left out of the
# agreement numbers.  The judge's own verdicts are not in this file on
# purpose: seeing them first would pull your grade toward theirs.
#
# When done:  python -m evals agreement <this file>
"""


def _toml_str(text: str) -> str:
    """A TOML string that reads well: multi-line literal when possible."""
    if "'''" not in text and "\r" not in text:
        return "'''\n" + text + "'''"
    return json.dumps(text, ensure_ascii=False)   # a JSON string is a valid TOML basic string


def select_items(run: dict, n: int, seed: int = 0) -> list[dict]:
    """Pick up to n answered questions to grade.

    Half the slots go to answers the judge flagged (faithfulness below 1, or
    a failed behavior or correctness check), the rest are random.  A purely random sample
    would mostly contain easy answers the judge passed, so it would say
    little about the cases that matter: does the judge flag the right
    things?  The flagged share is recorded in the sheet, because it makes
    the raw agreement rate a bit pessimistic compared with a random sample.
    """
    rows = [r for r in run["questions"]
            if r.get("answer") and "context" in r and "answer_error" not in r]
    if len(rows) <= n:
        return rows

    def flagged(r: dict) -> bool:
        f = (r.get("faithfulness") or {}).get("score")
        b = (r.get("behavior") or {}).get("passed")
        c = (r.get("correctness") or {}).get("verdict")
        return (f is not None and f < 1) or b is False or c in ("incomplete", "wrong")

    rng = random.Random(seed)
    hits = [r for r in rows if flagged(r)]
    rest = [r for r in rows if not flagged(r)]
    rng.shuffle(hits)
    rng.shuffle(rest)
    chosen = hits[: n // 2]
    chosen += rest[: n - len(chosen)]
    if len(chosen) < n:                      # not enough unflagged: top up with flagged
        chosen += hits[n // 2 : n // 2 + n - len(chosen)]
    order = {r["id"]: i for i, r in enumerate(run["questions"])}
    return sorted(chosen, key=lambda r: order[r["id"]])


def make_sheet(run: dict, run_path: str | Path, n: int = 20, seed: int = 0) -> str:
    items = select_items(run, n, seed)
    top_k = run["config"].get("top_k")
    lines = [
        SHEET_HELP,
        f"run = {json.dumps(str(Path(run_path).resolve()))}",
        f"run_id = {json.dumps(run['run_id'])}",
        f"config = {json.dumps(run['config']['name'])}",
        f"llm = {json.dumps(run.get('llm') or '')}",
        "",
    ]
    for r in items:
        lines += [
            "[[items]]",
            f"id = {json.dumps(r['id'])}",
            f"category = {json.dumps(r.get('category', 'typical'))}",
            f"question = {json.dumps(metrics.question_in_context(r), ensure_ascii=False)}",
            "excerpts = [",
            *(f"{_toml_str(t)}," for t in metrics.labeled_excerpts(r, top_k)),
            "]",
            f"answer = {_toml_str(r['answer'])}",
        ]
        if metrics.behavior_needs_judge(r.get("expected_behavior", "answer")):
            rule = metrics._BEHAVIOR_RUBRIC[r["expected_behavior"]]
            lines += [f"rule = {json.dumps(rule)}", 'behavior_ok = ""']
        if r.get("reference_answer"):
            lines += [f"reference = {json.dumps(r['reference_answer'], ensure_ascii=False)}", 'correct = ""']
        lines += ['faithful = ""', 'notes = ""', ""]
    return "\n".join(lines)


# ─── Agreement ────────────────────────────────────────────────────────────────

@dataclass
class Agreement:
    """How a judge's yes/no verdicts line up with a person's."""
    n: int = 0
    both_yes: int = 0
    both_no: int = 0
    judge_yes_human_no: int = 0     # judge too lenient: misses a problem you saw
    judge_no_human_yes: int = 0     # judge too strict: flags an answer you accept
    disagreements: list[dict] = field(default_factory=list)

    @property
    def rate(self) -> float | None:
        return (self.both_yes + self.both_no) / self.n if self.n else None

    @property
    def kappa(self) -> float | None:
        """Cohen's kappa: agreement corrected for agreement by chance.

        If the judge said "yes" to everything and 90% of answers really are
        fine, raw agreement is 90% although the judge checked nothing.
        Kappa subtracts the agreement two graders would reach by chance with
        those same yes/no proportions: 1 = perfect, 0 = no better than
        chance, below 0 = worse than chance.  Rough reading: above 0.8 is
        strong, 0.6–0.8 substantial, below 0.4 weak.
        """
        if not self.n:
            return None
        p_observed = (self.both_yes + self.both_no) / self.n
        judge_yes = (self.both_yes + self.judge_yes_human_no) / self.n
        human_yes = (self.both_yes + self.judge_no_human_yes) / self.n
        p_chance = judge_yes * human_yes + (1 - judge_yes) * (1 - human_yes)
        if p_chance == 1:
            return None          # both always said the same single answer: undefined
        return (p_observed - p_chance) / (1 - p_chance)

    def add(self, judge: bool, human: bool, detail: dict) -> None:
        self.n += 1
        if judge and human:
            self.both_yes += 1
        elif not judge and not human:
            self.both_no += 1
        else:
            if judge:
                self.judge_yes_human_no += 1
            else:
                self.judge_no_human_yes += 1
            self.disagreements.append({**detail, "judge": judge, "human": human})

    def to_dict(self) -> dict:
        return {
            "n": self.n, "agreement": self.rate, "kappa": self.kappa,
            "both_yes": self.both_yes, "both_no": self.both_no,
            "judge_yes_human_no": self.judge_yes_human_no,
            "judge_no_human_yes": self.judge_no_human_yes,
            "disagreements": self.disagreements,
        }


def _yes_no(value: str, where: str) -> bool | None:
    v = value.strip().lower()
    if v == "":
        return None
    if v in ("yes", "y", "true"):
        return True
    if v in ("no", "n", "false"):
        return False
    raise ValueError(f"{where}: expected \"yes\", \"no\" or \"\", got {value!r}")


def agreement(sheet_path: str | Path, run: dict | None = None) -> dict:
    """Compare a filled-in sheet with the judge's verdicts in its run file.

    run: another run of the SAME answers (python -m evals rejudge), to
    check a different judge against the same grades.  Default: the run
    the sheet was made from.
    """
    with Path(sheet_path).open("rb") as f:
        sheet = tomllib.load(f)
    if run is None:
        run = json.loads(Path(sheet["run"]).read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in run["questions"]}
    graded = sheet.get("run_id")
    if graded and graded not in (run["run_id"], run.get("rejudged_from")):
        raise ValueError(
            f"run {run['run_id']} is not the sheet's run {graded} or a rejudge of it: "
            "its answers differ from the ones you graded"
        )

    faith, behavior, correct = Agreement(), Agreement(), Agreement()
    ungraded = 0
    for item in sheet.get("items", []):
        r = by_id[item["id"]]
        where = f"item {item['id']}"
        human_f = _yes_no(item.get("faithful", ""), where)
        f = r.get("faithfulness") or {}
        if human_f is None:
            ungraded += 1
        elif f.get("score") is not None:
            # The judge's verdict, as yes/no: faithful only if every claim
            # it found was supported.
            unsupported = [c.get("claim") for c in f.get("claims", []) if c.get("supported") is not True]
            faith.add(f["score"] == 1.0, human_f, {
                "id": r["id"], "question": r["question"],
                "judge_unsupported_claims": unsupported, "notes": item.get("notes", ""),
            })
        human_b = _yes_no(item.get("behavior_ok", ""), where)
        b = r.get("behavior") or {}
        if human_b is not None and b.get("passed") is not None:
            behavior.add(b["passed"], human_b, {
                "id": r["id"], "question": r["question"],
                "judge_reason": b.get("reason", ""), "notes": item.get("notes", ""),
            })
        human_c = _yes_no(item.get("correct", ""), where)
        c = r.get("correctness") or {}
        if human_c is not None and c.get("verdict") is not None:
            correct.add(c["verdict"] == "right", human_c, {
                "id": r["id"], "question": r["question"],
                "judge_reason": f"{c['verdict']}: {c.get('reason', '')}", "notes": item.get("notes", ""),
            })
    return {
        "run_id": run["run_id"],
        # Which model judged: the point of grading is to compare judges.
        "judge": run.get("judge") or run.get("llm"),   # older runs: judged by their own LLM
        "sheet": str(sheet_path),
        "ungraded": ungraded,
        "faithfulness": faith.to_dict(),
        "behavior": behavior.to_dict(),
        "correctness": correct.to_dict(),
    }


def format_agreement(report: dict) -> str:
    def fmt(x):
        return "-" if x is None else f"{x:.2f}"

    out = [f"judge vs your grades — run {report['run_id']}, judge {report.get('judge') or '?'}"]
    for name in ("faithfulness", "behavior", "correctness"):
        a = report[name]
        if not a["n"]:
            out.append(f"\n{name}: nothing graded")
            continue
        out += [
            f"\n{name}: {a['n']} graded, agreement {fmt(a['agreement'])}, kappa {fmt(a['kappa'])}",
            "                   you: yes   you: no",
            f"  judge: yes        {a['both_yes']:>6}   {a['judge_yes_human_no']:>7}   <- judge too lenient",
            f"  judge: no         {a['judge_no_human_yes']:>6}   {a['both_no']:>7}",
            "                     ^ judge too strict",
        ]
        for d in a["disagreements"]:
            who = "judge said OK, you didn't" if d["judge"] else "judge flagged it, you didn't"
            why = d.get("judge_unsupported_claims") or d.get("judge_reason") or ""
            out.append(f"  - {d['id']}: {who}. judge: {why}  you: {d.get('notes') or '-'}")
    if report["ungraded"]:
        out.append(f"\n{report['ungraded']} item(s) left ungraded")
    return "\n".join(out)


def format_judges(reports: list[dict]) -> str:
    """One line per judge, for choosing between candidates on the same sheet."""
    def fmt(x):
        return "-" if x is None else f"{x:.2f}"

    lines = ["judge                              faithfulness: agree  kappa  lenient  strict   behavior: agree  kappa"
             + "   correct: agree  kappa"]
    for r in reports:
        f, b, c = r["faithfulness"], r["behavior"], r["correctness"]
        lines.append(
            f"{(r.get('judge') or '?')[:34]:<34} {fmt(f['agreement']):>19} {fmt(f['kappa']):>6}"
            f" {f['judge_yes_human_no']:>8} {f['judge_no_human_yes']:>7} {fmt(b['agreement']):>17} {fmt(b['kappa']):>6}"
            f" {fmt(c['agreement']):>16} {fmt(c['kappa']):>6}"
        )
    lines.append("lenient = judge passed what you failed (the worse mistake); strict = the reverse")
    return "\n".join(lines)
