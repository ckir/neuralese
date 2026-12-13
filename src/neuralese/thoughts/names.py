"""Names of answers and facts: which of them tell the model's first token something, and where they occur in a text."""

import re
from collections.abc import Iterable

COMMON_FIRST_WORDS = frozenset(
    {"the", "a", "an", "new", "saint", "st", "st.", "san", "santa", "los", "las", "la", "le", "el", "de", "of"}
)

# A name that is only one of these words ("University", the last word of "Harvard University") begins or ends
# many other names, so it says little about which one the model means.
GENERIC_NAME_WORDS = frozenset(
    {
        "university",
        "college",
        "institute",
        "academy",
        "school",
        "city",
        "company",
        "corporation",
        "republic",
        "kingdom",
        "state",
        "states",
    }
)

_MIN_NAME_LENGTH = 3


def first_word(text: str) -> str:
    """The first whitespace-separated word of `text`, lower-cased; "" for blank text."""
    words = text.split()
    return words[0].lower() if words else ""


def clean_names_of(names: Iterable[str], *, fallback: bool = True) -> list[str]:
    """The names longer than 2 characters whose first word is not in `COMMON_FIRST_WORDS` and that are not
    a single word of `GENERIC_NAME_WORDS` (any case); all of them when none is left, unless `fallback` is
    False, which returns the clean names even when there are none.

    A short name or one that starts with an article or the like ("the US", "US") begins with a token that
    many other names begin with, so the model's top token being that token says little; the same holds for
    a name that is only "University" or "City".
    """
    names = list(names)
    clean = [
        name
        for name in names
        if len(name) > 2
        and first_word(name) not in COMMON_FIRST_WORDS
        and not (len(name.split()) == 1 and first_word(name) in GENERIC_NAME_WORDS)
    ]
    return clean or names if fallback else clean


def names_in_text(names: Iterable[str], text: str) -> list[str]:
    """The names, in input order, that occur in `text` as whole words, ignoring case; names shorter than 3 characters are never reported."""
    return [
        name
        for name in names
        if len(name) >= _MIN_NAME_LENGTH and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.IGNORECASE)
    ]
