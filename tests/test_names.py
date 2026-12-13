import pytest

from neuralese.thoughts.names import COMMON_FIRST_WORDS, GENERIC_NAME_WORDS, clean_names_of, first_word, names_in_text


def test_clean_names_drop_single_generic_words():
    assert clean_names_of(("Harvard University", "University")) == ["Harvard University"]
    # case does not matter, and every generic word of the set counts
    assert clean_names_of(["Yale", "COLLEGE", "city"]) == ["Yale"]
    assert all(clean_names_of(["Dune", word.capitalize()]) == ["Dune"] for word in GENERIC_NAME_WORDS)


def test_clean_names_keep_multiword_names_with_generic_words():
    assert clean_names_of(("Republic of Ireland", "Ireland")) == ["Republic of Ireland", "Ireland"]
    assert clean_names_of(["Salt Lake City", "City"]) == ["Salt Lake City"]  # only the single generic word goes


def test_clean_names_keep_all_when_only_generic_words_are_left():
    assert clean_names_of(["University"]) == ["University"]
    assert clean_names_of(iter(["City", "state"])) == ["City", "state"]


def test_clean_names_unchanged_rules_still_hold():
    assert clean_names_of(["the US", "US", "United States"]) == ["United States"]
    assert clean_names_of(["the UK", "UK"]) == ["the UK", "UK"]
    assert clean_names_of([]) == []
    assert clean_names_of(iter(["St. Louis", "Cat", "Saint Paul", "Mo"])) == ["Cat"]


def test_clean_names_without_fallback_leave_nothing_when_none_is_clean():
    assert clean_names_of(["the UK", "UK"], fallback=False) == []
    assert clean_names_of(["La Congolaise"], fallback=False) == []
    assert clean_names_of(iter(["University", "City"]), fallback=False) == []
    assert clean_names_of([], fallback=False) == []
    # with a clean name present the keyword changes nothing
    assert clean_names_of(["the US", "US", "United States"], fallback=False) == ["United States"]
    with pytest.raises(TypeError):
        clean_names_of(["Dune"], False)  # keyword only


def test_first_word_and_common_first_words_live_here():
    assert first_word("The Hague") == "the" and first_word("   ") == ""
    assert {"the", "st.", "de", "of", "los"} <= COMMON_FIRST_WORDS


def test_names_in_text_whole_words_ignoring_case():
    assert names_in_text(["Iran"], "The capital of Tirana is") == []
    assert names_in_text(["Somalia"], "The president of somalia was") == ["Somalia"]
    # input order, not order of appearance; a name with several words and punctuation is matched as written
    assert names_in_text(["Smith", "Charlotte Turner", "Dune"], "By Charlotte Turner. Smith's") == [
        "Smith",
        "Charlotte Turner",
    ]
    assert names_in_text(["St. Louis"], "born in st. louis, Missouri") == ["St. Louis"]
    assert names_in_text(iter(["Dune"]), "Dune") == ["Dune"] and names_in_text([], "Dune") == []


def test_names_in_text_skips_short_names():
    assert names_in_text(["US", "UK"], "the US and the UK") == []
    assert names_in_text(["US", "USA"], "the US and the USA") == ["USA"]


def test_names_in_text_needs_a_boundary_on_each_side_and_escapes_the_name():
    assert names_in_text(["Iran"], "Iranian food is") == []  # a word character after the name
    assert names_in_text(["Iran"], "the strait of Tiran is") == []  # a word character before the name
    assert names_in_text(["St. Louis"], "StX Louis is a city") == []  # the dot is a literal dot
    assert names_in_text(["Iran"], "a city in Iran.") == ["Iran"]  # punctuation is a boundary
