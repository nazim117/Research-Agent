"""Unit tests for weekdays.py."""

import pytest

from agent import Source, _Numbers
from source_check import number_excerpts
from weekdays import with_weekdays


@pytest.mark.parametrize("text, expected", [
    ("Due 10 April 2026.", "Due 10 April 2026 (Friday)."),
    ("Due April 10th, 2026.", "Due April 10th, 2026 (Friday)."),
    ("date: 2026-04-10", "date: 2026-04-10 (Friday)"),
    ("4 Mar 2026: moved to 10 April", "4 Mar 2026 (Wednesday): moved to 10 April (Friday in 2026)"),
    # No year, or more than one to choose from: don't guess.
    ("Due 10 April.", "Due 10 April."),
    ("Between 1 May 2025 and 1 May 2026, not 10 April.",
     "Between 1 May 2025 (Thursday) and 1 May 2026 (Friday), not 10 April."),
    # It says so already.
    ("Friday, 10 April 2026", "Friday, 10 April 2026"),
    ("10 April 2026 (Friday)", "10 April 2026 (Friday)"),
    ("31 April 2026", "31 April 2026"),
    ("released in April 2026, version 1.3.2", "released in April 2026, version 1.3.2"),
    ("id 2026-04-10-77 and v12.2026-04-10", "id 2026-04-10-77 and v12.2026-04-10"),
])
def test_with_weekdays(text, expected):
    assert with_weekdays(text) == expected
    assert with_weekdays(expected) == expected


def test_the_model_and_the_judges_see_weekdays_but_citations_keep_the_text():
    numbers = _Numbers([])
    assert "10 April 2026 (Friday)" in numbers.show([Source("plan.md", 0, "10 April 2026")], "search_documents")
    assert numbers.citations[0].text == "10 April 2026"
    assert number_excerpts(["10 April 2026"]) == "[1] 10 April 2026 (Friday)"
