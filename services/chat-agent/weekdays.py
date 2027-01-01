# Adds the weekday to the dates in a passage, for the model only.
#
# Small models get weekdays wrong ("10 April 2026 is a Thursday"), and no
# source says them.  What the user sees, the citations, keeps the original text.

import re
from datetime import date

_MONTHS = {
    name: number for number, names in enumerate((
        ("January", "Jan"), ("February", "Feb"), ("March", "Mar"), ("April", "Apr"), ("May",), ("June", "Jun"),
        ("July", "Jul"), ("August", "Aug"), ("September", "Sept", "Sep"), ("October", "Oct"), ("November", "Nov"),
        ("December", "Dec"),
    ), start=1) for name in names
}
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DAY = r"(?:0?[1-9]|[12]\d|3[01])"
_YEAR = r"(?:19|20)\d\d"
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

_DATE = re.compile(
    rf"(?<![\w.-])(?:"
    rf"(?P<iso_y>{_YEAR})-(?P<iso_m>0[1-9]|1[0-2])-(?P<iso_d>0[1-9]|[12]\d|3[01])(?![\w-])"
    rf"|(?P<d1>{_DAY})(?:st|nd|rd|th)?\s(?P<m1>{_MONTH})\b(?:,?\s(?P<y1>{_YEAR})\b)?"
    rf"|(?P<m2>{_MONTH})\s(?P<d2>{_DAY})(?:st|nd|rd|th)?\b(?![.:]\d)(?:,?\s(?P<y2>{_YEAR})\b)?"
    rf")"
)
# "Friday, 10 April" and "10 April (Friday)" say it already.
_SAID_BEFORE = re.compile(r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*,?\s(?:the\s)?$")
_SAID_AFTER = re.compile(r"\s?[(,]?\s?(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day\b")


def _parts(m: re.Match) -> tuple[int | None, int, int]:
    """(year or None, month, day)"""
    if m["iso_y"]:
        return int(m["iso_y"]), int(m["iso_m"]), int(m["iso_d"])
    year = m["y1"] or m["y2"]
    return int(year) if year else None, _MONTHS[m["m1"] or m["m2"]], int(m["d1"] or m["d2"])


def with_weekdays(text: str) -> str:
    """"10 April 2026" becomes "10 April 2026 (Friday)".  A date without a year
    gets "(Friday in 2026)" when the passage's other dates name one year."""
    years = {year for m in _DATE.finditer(text) if (year := _parts(m)[0])}

    def add(m: re.Match) -> str:
        year, month, day = _parts(m)
        if _SAID_BEFORE.search(text[max(0, m.start() - 16):m.start()]) or _SAID_AFTER.match(text, m.end()):
            return m[0]
        if year is None and len(years) != 1:
            return m[0]
        try:
            weekday = _WEEKDAYS[date(year or min(years), month, day).weekday()]
        except ValueError:        # 31 April
            return m[0]
        return f"{m[0]} ({weekday})" if year else f"{m[0]} ({weekday} in {min(years)})"

    return _DATE.sub(add, text)
