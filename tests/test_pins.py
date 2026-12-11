from neuralese import pins


def test_pins_are_exact():
    assert pins.CORPUS_SHA256 == "5bd3567703b9b8e954112710a53688bd4020dc3413b2149fb067bd8f6b87a508"
    assert pins.TWOHOP_SHA256 == "522d3764eba5c297f9fc630073ce5e897eac134e1d04824fed4d5349e605e338"
    assert "667923562bc263f71b81fadb94b1224eef7da3b8" in pins.CORPUS_URL
    assert "59a84cd883f71641a03fb6fa50da92a9603e7845" in pins.TWOHOP_URL
    assert pins.MODELS == {
        "qwen": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
        "pythia": ("EleutherAI/pythia-410m", "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"),
    }


def test_stage0_choice_is_pinned():
    assert pins.THOUGHTS_MODEL == "qwen"
    assert pins.THOUGHTS_MODEL in pins.MODELS
    assert pins.THOUGHTS_FORMAT == "float32"
    assert pins.DEV_MODEL == "pythia"
    assert pins.CONCENTRATED_CATEGORIES == ("person-birthcity-cntry", "univ-hqcity-cntry")
