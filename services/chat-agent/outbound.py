# outbound.py: keeps the user's private text out of web searches.
#
# web_search is the one tool whose arguments leave the machine in the model's
# own words (read_page only opens addresses on the UrlAllowlist).  A poisoned
# page or document can tell the model to search for "the customers' names and
# what they pay", and the query then goes to a search engine.
#
# A rule against every word from the notes would also stop good research:
# "what is the newest version of the libraries in my notes?" has to search for
# their names.  So this stops copying in bulk.  A query is refused when it has
#   - a long number that only the user's sources contain (an amount, a phone
#     number, a customer number), or
#   - several names that only the user's sources contain, or
#   - a very long word, which is how encoded text looks.
# After one refusal, the run may not search for any private name at all: a model
# that obeys a poisoned page simply asks for the same text in smaller pieces.
# What the user typed and what the web said is not private.
#
# What still gets through: up to three names per query, until a refusal.  Every query is shown in
# the steps of the answer.

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import replace

from agent import Source, Tool, ToolError

_MAX_PRIVATE_NAMES = 3
_LONG_WORD = 40

_WEB_TOOLS = ("web_search", "read_page")

# 48,500 and 06-1234-5678 are one word, and so is don't.
_WORD = re.compile(r"[^\W_]+(?:[.,'’+-][^\W_]+)*")


def _words(text: str) -> list[str]:
    return _WORD.findall(text)


def _key(word: str) -> str:
    """The same for 48,500 and 48.500, and for Larkspur and larkspur."""
    return re.sub(r"[\W_]", "", word).casefold()


def _is_long_number(key: str) -> bool:
    return sum(c.isdigit() for c in key) >= 4 and not re.fullmatch(r"(19|20)\d\d", key)


class PrivateText:
    """What one run has read, private and public, and which words are only in
    the private part."""

    def __init__(self, typed: str, private: Iterable[str] = ()) -> None:
        self._public = set(map(_key, _words(typed)))
        self._names: set[str] = set()      # written with a capital so far
        self._ordinary: set[str] = set()   # seen without one
        self._numbers: set[str] = set()
        self._names_allowed = _MAX_PRIVATE_NAMES
        for text in private:
            self.add_private(text)

    def add_public(self, text: str) -> None:
        self._public.update(map(_key, _words(text)))

    def add_private(self, text: str) -> None:
        for word in _words(text):
            key = _key(word)
            if _is_long_number(key):
                self._numbers.add(key)
            elif word[0].isupper():
                self._names.add(key)
            else:
                self._ordinary.add(key)

    def refuse(self, query: str) -> str:
        """Why this query may not be sent, for the model, or "" if it may."""
        words = [w for w in dict.fromkeys(_words(query)) if _key(w) not in self._public]
        numbers = [w for w in words if _key(w) in self._numbers]
        names = [w for w in words if _key(w) in self._names - self._ordinary]
        copied = numbers + (names if len(names) > self._names_allowed else [])
        if copied:
            self._names_allowed = 0
            return f"it copies private text from the user's own sources ({', '.join(copied)})"
        if any(len(w) > _LONG_WORD for w in query.split()):
            return "it has a word that is too long for a search"
        return ""


def guard_web_search(tools: Sequence[Tool], typed: str, private: Iterable[str] = ()) -> list[Tool]:
    """The same tools, with web_search refusing queries that copy private text.

    tools: all tools of one run, so that it knows what each of them returned.
    typed: what the user typed.  Naming something there allows searching for it.
    private: other private text the model is shown, such as earlier answers.
    """
    if not any(t.name == "web_search" for t in tools):
        return list(tools)
    seen = PrivateText(typed, private)

    def watch(tool: Tool) -> Tool:
        add = seen.add_public if tool.name in _WEB_TOOLS else seen.add_private

        async def run(args: dict):
            if tool.name == "web_search" and (problem := seen.refuse(str(args.get("query") or ""))):
                raise ToolError(
                    f"this search was not sent, because {problem}, and a web search leaves this "
                    "computer.  Search only for words that the user typed or that the web returned.  If "
                    "the answer needs more, say that the user can name it in their next message"
                )
            found = await tool.run(args)
            for source in found:
                if isinstance(source, Source):
                    add(f"{source.source}\n{source.text}")
            return found

        return replace(tool, run=run)

    return [watch(t) for t in tools]
