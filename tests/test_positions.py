import pytest

from neuralese.thoughts.model import capture
from neuralese.thoughts.positions import PositionError, phrase_end, resolve_position

PROMPT = "The author of Dune was born in"


def test_phrase_end_points_at_last_phrase_token(tiny_lm):
    i = phrase_end(tiny_lm, PROMPT, "the author of Dune")
    c = capture(tiny_lm, PROMPT)
    assert PROMPT[: c.offsets[i][1]].lower().endswith("the author of dune")
    assert i == 3  # The(0) author(1) of(2) Dune(3): the tiny tokenizer adds no start token


def test_phrase_end_is_not_the_last_token(tiny_lm):
    c = capture(tiny_lm, PROMPT)
    assert phrase_end(tiny_lm, PROMPT, "the author of Dune") < len(c.offsets) - 1


def test_phrase_missing_raises(tiny_lm):
    with pytest.raises(PositionError):
        phrase_end(tiny_lm, PROMPT, "the capital of France")


def test_phrase_twice_raises(tiny_lm):
    with pytest.raises(PositionError):
        phrase_end(tiny_lm, "the city of the city of", "the city of")


def test_phrase_at_prompt_end_raises(tiny_lm):
    with pytest.raises(PositionError, match="phrase must be followed by more words"):
        phrase_end(tiny_lm, PROMPT, "was born in")


def test_phrase_ending_inside_a_token_raises(tiny_lm):
    with pytest.raises(PositionError, match="no token ends at the end of the phrase"):
        phrase_end(tiny_lm, PROMPT, "the author of Du")


def test_empty_phrase_raises(tiny_lm):
    with pytest.raises(PositionError):
        phrase_end(tiny_lm, PROMPT, "")


def test_default_is_last_token(tiny_lm):
    c = capture(tiny_lm, PROMPT)
    assert resolve_position(tiny_lm, PROMPT) == len(c.input_ids) - 1


def test_index_and_phrase_resolve_to_a_non_negative_position(tiny_lm):
    assert resolve_position(tiny_lm, PROMPT, index=2) == 2
    assert resolve_position(tiny_lm, PROMPT, phrase="the author of Dune") == 3


def test_negative_index(tiny_lm):
    n = len(capture(tiny_lm, PROMPT).input_ids)
    assert resolve_position(tiny_lm, PROMPT, index=-1) == n - 1
    assert resolve_position(tiny_lm, PROMPT, index=-n) == 0


def test_out_of_range_and_both_given_raise(tiny_lm):
    n = len(capture(tiny_lm, PROMPT).input_ids)
    for index in (n, -n - 1):
        with pytest.raises(PositionError):
            resolve_position(tiny_lm, PROMPT, index=index)
    with pytest.raises(PositionError):
        resolve_position(tiny_lm, PROMPT, index=0, phrase="the author of Dune")


def test_phrase_end_is_not_shifted_by_a_dotted_capital_i(tiny_lm):
    prompt = "İstiklâl Marş\u0131. The spouse of Barack Obama was born in"
    i = phrase_end(tiny_lm, prompt, "The spouse of Barack Obama")
    c = capture(tiny_lm, prompt)
    assert c.offsets[i][1] == prompt.index("Obama") + len("Obama")


def test_resolve_position_rejects_an_empty_prompt(tiny_lm):
    # the tiny tokenizer adds no start token, so an empty prompt has no tokens at all
    with pytest.raises(PositionError):
        resolve_position(tiny_lm, "")
