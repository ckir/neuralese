"""Token positions: where in a tokenised prompt a hidden fact should be found."""

from neuralese.thoughts.model import LoadedModel, _encode


class PositionError(ValueError):
    """A phrase or index does not point at exactly one token of the prompt."""


def _occurrences(prompt: str, phrase: str) -> list[int]:
    """Start of every occurrence of `phrase` in `prompt`, ignoring case; overlapping ones count."""
    text, wanted = prompt.lower(), phrase.lower()
    starts = []
    at = text.find(wanted)
    while at != -1:
        starts.append(at)
        at = text.find(wanted, at + 1)
    return starts


def phrase_end(lm: LoadedModel, prompt: str, phrase: str) -> int:
    """Index of the token whose character span ends exactly where `phrase` ends in `prompt`.

    The index counts over the tokenised prompt as `capture` tokenises it, including any start token.
    """
    if not phrase:
        raise PositionError("the phrase is empty")
    starts = _occurrences(prompt, phrase)
    if not starts:
        raise PositionError(f"phrase {phrase!r} does not occur in the prompt")
    if len(starts) > 1:
        raise PositionError(f"phrase {phrase!r} occurs {len(starts)} times in the prompt")
    end = starts[0] + len(phrase)
    _, offsets = _encode(lm, prompt)
    ending = [i for i, (start, stop) in enumerate(offsets) if stop == end and start < stop]
    if not ending:
        raise PositionError("no token ends at the end of the phrase")
    if end == len(prompt):
        raise PositionError("phrase must be followed by more words")
    return ending[-1]


def resolve_position(
    lm: LoadedModel, prompt: str, *, index: int | None = None, phrase: str | None = None
) -> int:
    """A non-negative token position: the end of `phrase`, or `index` (may be negative), or the last token."""
    if index is not None and phrase is not None:
        raise PositionError("give an index or a phrase, not both")
    if phrase is not None:
        return phrase_end(lm, prompt, phrase)
    size = _encode(lm, prompt)[0].shape[1]
    if index is None:
        return size - 1
    if not -size <= index < size:
        raise PositionError(f"index {index} is outside -{size}..{size - 1}")
    return index % size
