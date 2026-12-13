import json
import re
from dataclasses import asdict, fields, replace
from pathlib import Path

import pytest

from neuralese.records import StoredRecord
from neuralese.scoring import record as record_module
from neuralese.scoring.compare import Comparison, compare
from neuralese.scoring.record import (
    BareScoreError,
    FinalExistsError,
    ScoreRecord,
    make_record,
    render,
    to_json,
    write_final,
)

GOOD = [1.0, 0.9, 1.0, 0.8, 1.0, 0.9, 1.0, 0.95]
BAD = [0.1, 0.0, 0.2, 0.1, 0.0, 0.1, 0.2, 0.1]


def _comparison(name, kind, *, passed, rule="beats") -> Comparison:
    return Comparison(
        name=name,
        kind=kind,
        translator=0.8,
        other=0.5 if passed else 0.9,
        margin=0.3 if passed else -0.1,
        seed_figure=0.01,
        item_figure=0.02,
        rule=rule,
        passed=passed,
    )


def _record(comparisons, *, split="development", what="messages/transfer/target", translator=0.8) -> ScoreRecord:
    return make_record(
        what=what,
        split=split,
        n_items=8,
        translator=translator,
        comparisons=comparisons,
        deciding="overall",
        parts={"held-out": 0.75, "seen": 0.85},
        model={"id": "tiny-model", "revision": "abc123"},
        data_sha256="0" * 64,
        number_format="float32",
        seeds=(0, 1, 2),
    )


def _passing():
    return [
        _comparison("direct", "baseline", passed=True),
        _comparison("random", "control", passed=True),
    ]


def test_refuses_without_control():
    with pytest.raises(BareScoreError, match="a translator score is never reported on its own"):
        _record([_comparison("direct", "baseline", passed=True)])


def test_refuses_without_baseline():
    with pytest.raises(BareScoreError, match="a translator score is never reported on its own"):
        _record([_comparison("random", "control", passed=True)])


def test_refuses_no_comparisons():
    with pytest.raises(BareScoreError):
        _record([])


def test_reference_and_earlier_stage_alone_do_not_satisfy_the_requirement():
    with pytest.raises(BareScoreError):
        _record(
            [
                _comparison("a", "reference", passed=True),
                _comparison("b", "earlier-stage", passed=True),
            ]
        )


def test_rejects_unknown_split():
    with pytest.raises(ValueError):
        _record(_passing(), split="train")


def test_verdict_true_when_every_gate_passes():
    assert _record(_passing()).verdict is True


def test_verdict_needs_every_gate():
    rec = _record(
        [
            _comparison("direct", "baseline", passed=False),
            _comparison("other-baseline", "baseline", passed=True),
            _comparison("random", "control", passed=True),
        ]
    )
    assert rec.verdict is False


def test_failed_control_fails_the_verdict():
    rec = _record(
        [
            _comparison("direct", "baseline", passed=True),
            _comparison("random", "control", passed=False),
        ]
    )
    assert rec.verdict is False
    assert "not better than random" in render(rec)


def test_reference_does_not_affect_verdict():
    failing_reference = _record([*_passing(), _comparison("ceiling", "reference", passed=False)])
    assert failing_reference.verdict is True
    rendered = render(failing_reference)
    assert "PASS" in rendered
    assert "not better than ceiling" not in rendered

    passing_reference = _record(
        [
            _comparison("direct", "baseline", passed=False),
            _comparison("random", "control", passed=True),
            _comparison("ceiling", "reference", passed=True),
        ]
    )
    assert passing_reference.verdict is False


def test_failed_earlier_stage_comparison_fails_the_verdict():
    rec = _record([*_passing(), _comparison("stage-0", "earlier-stage", passed=False, rule="not_worse")])
    assert rec.verdict is False
    rendered = render(rec)
    assert "not as good as stage-0" in rendered
    assert "not better than stage-0" not in rendered


def test_passing_earlier_stage_keeps_the_verdict():
    rec = _record([*_passing(), _comparison("stage-0", "earlier-stage", passed=True, rule="not_worse")])
    assert rec.verdict is True


def test_render_names_the_failed_baseline():
    rec = _record(
        [
            _comparison("direct", "baseline", passed=False),
            _comparison("random", "control", passed=True),
        ]
    )
    rendered = render(rec)
    assert "not better than direct" in rendered
    assert "PASS" not in rendered


def test_render_names_every_failed_comparison_in_order():
    rec = _record(
        [
            _comparison("direct", "baseline", passed=False),
            _comparison("random", "control", passed=False),
            _comparison("stage-0", "earlier-stage", passed=False, rule="not_worse"),
        ]
    )
    rendered = render(rec)
    first = rendered.index("not better than direct")
    second = rendered.index("not better than random")
    third = rendered.index("not as good as stage-0")
    assert first < second < third


def test_render_prints_pass_when_verdict_is_true():
    rendered = render(_record(_passing()))
    assert "PASS" in rendered
    assert "not better than" not in rendered
    assert "not as good as" not in rendered


def test_render_lists_every_comparison_score():
    comparisons = [
        Comparison("direct", "baseline", 0.8, 0.4125, 0.3875, 0.011, 0.022, "beats", True),
        Comparison("random", "control", 0.8, 0.0625, 0.7375, 0.033, 0.044, "beats", True),
        Comparison("ceiling", "reference", 0.8, 0.9375, -0.1375, 0.055, 0.066, "beats", False),
    ]
    rendered = render(_record(comparisons))
    lines = rendered.splitlines()
    for comparison in comparisons:
        (line,) = [line for line in lines if comparison.name in line and "vs" in line]
        assert f"{comparison.other:.4f}" in line
        assert f"{comparison.margin:+.4f}" in line
        assert f"{comparison.seed_figure:.4f}" in line
        assert f"{comparison.item_figure:.4f}" in line
    translator_lines = [line for line in lines if line.startswith("translator")]
    assert len(translator_lines) == 1
    assert "0.8000" in translator_lines[0]


def test_render_translator_line_precedes_comparison_lines():
    lines = render(_record(_passing())).splitlines()
    translator_at = next(i for i, line in enumerate(lines) if line.startswith("translator"))
    direct_at = next(i for i, line in enumerate(lines) if "direct" in line)
    assert translator_at < direct_at


def test_render_prints_provenance():
    rec = _record(_passing())
    rendered = render(rec)
    assert rec.code_version in rendered
    assert rec.data_sha256 in rendered
    assert rec.number_format in rendered
    assert "tiny-model" in rendered
    assert "0, 1, 2" in rendered
    for name, version in rec.library_versions.items():
        assert name in rendered
        assert version in rendered


def test_render_refuses_a_bare_record():
    rec = _record(_passing())
    bare = ScoreRecord(**{**{f.name: getattr(rec, f.name) for f in fields(rec)}, "comparisons": ()})
    with pytest.raises(BareScoreError):
        render(bare)


def test_make_record_stamps_provenance():
    rec = _record(_passing())
    assert rec.code_version
    assert set(rec.library_versions) == {"python", "torch", "transformers"}
    assert rec.seeds == (0, 1, 2)
    assert isinstance(rec.comparisons, tuple)


def test_works_with_real_comparisons():
    comparisons = [
        compare("direct", "baseline", GOOD, BAD, per_seed_scores=[0.8, 0.82, 0.81]),
        compare("random", "control", GOOD, BAD, per_seed_scores=[0.8, 0.82, 0.81]),
    ]
    rec = _record(comparisons, translator=sum(GOOD) / len(GOOD))
    assert rec.verdict is True
    assert "PASS" in render(rec)


def test_model_may_hold_a_stored_record():
    stored = StoredRecord(
        part_type="listener",
        role="scoring listener",
        split="none",
        seed=None,
        number_format="float32",
        code_version="abc",
        inputs={"base_model": "m"},
    )
    rec = make_record(
        what="x/y",
        split="development",
        n_items=1,
        translator=0.8,
        comparisons=_passing(),
        deciding="overall",
        parts={},
        model=asdict(stored),
        data_sha256="0" * 64,
        number_format="float32",
        seeds=(0,),
    )
    assert json.loads(to_json(rec))["model"]["inputs"] == {"base_model": "m"}


def test_json_round_trips_all_fields():
    rec = _record([*_passing(), _comparison("ceiling", "reference", passed=False)], split="test")
    data = json.loads(to_json(rec))
    assert set(data) == {field.name for field in fields(ScoreRecord)}
    assert data["split"] == "test"
    assert data["deciding"] == "overall"
    assert data["what"] == rec.what
    assert data["n_items"] == rec.n_items
    assert data["translator"] == rec.translator
    assert data["verdict"] is True
    assert data["parts"] == rec.parts
    assert data["model"] == rec.model
    assert data["data_sha256"] == rec.data_sha256
    assert data["number_format"] == rec.number_format
    assert data["seeds"] == [0, 1, 2]
    assert data["code_version"] == rec.code_version
    assert data["library_versions"] == rec.library_versions
    assert data["comparisons"] == [asdict(c) for c in rec.comparisons]


def test_write_final_writes_named_file(tmp_path):
    rec = _record(_passing(), split="test")
    path = write_final(rec, tmp_path)
    assert path == tmp_path / "messages_transfer_target.final.json"
    assert json.loads(path.read_text()) == json.loads(to_json(rec))


def test_write_final_once(tmp_path):
    rec = _record(_passing(), split="test")
    path = write_final(rec, tmp_path)
    original = path.read_text()
    with pytest.raises(FinalExistsError, match=r"messages_transfer_target\.final\.json"):
        write_final(rec, tmp_path)
    assert path.read_text() == original


def test_write_final_rejects_development(tmp_path):
    rec = _record(_passing(), split="development")
    with pytest.raises(ValueError):
        write_final(rec, tmp_path)
    assert list(tmp_path.iterdir()) == []


def _bare(rec: ScoreRecord) -> ScoreRecord:
    return replace(rec, comparisons=(_comparison("direct", "baseline", passed=True),))


@pytest.mark.parametrize("kind", ["Baseline", "controls", "earlier_stage", "", "ceiling"])
def test_make_record_rejects_an_unknown_comparison_kind(kind):
    with pytest.raises(ValueError, match=repr(kind)):
        _record([*_passing(), _comparison("typo", kind, passed=False)])


def test_unknown_kind_is_not_a_bare_score_error():
    with pytest.raises(ValueError) as caught:
        _record([*_passing(), _comparison("typo", "Baseline", passed=True)])
    assert not isinstance(caught.value, BareScoreError)


def test_failed_comparison_of_unlisted_kind_fails_the_verdict_and_is_named():
    rec = _record(_passing())
    forged = replace(rec, comparisons=(*rec.comparisons, _comparison("typo", "Baseline", passed=False)))
    with pytest.raises(ValueError, match="verdict does not match comparisons"):
        render(forged)
    consistent = replace(forged, verdict=False)
    assert "not better than typo" in render(consistent)
    assert "PASS" not in render(consistent)


def test_to_json_refuses_a_bare_record():
    with pytest.raises(BareScoreError, match="a translator score is never reported on its own"):
        to_json(_bare(_record(_passing())))


def test_write_final_refuses_a_bare_record_and_creates_no_file(tmp_path):
    with pytest.raises(BareScoreError):
        write_final(_bare(_record(_passing(), split="test")), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_render_refuses_a_stored_verdict_that_contradicts_the_comparisons():
    rec = _record(
        [
            _comparison("direct", "baseline", passed=False),
            _comparison("random", "control", passed=True),
        ]
    )
    with pytest.raises(ValueError, match="verdict does not match comparisons"):
        render(replace(rec, verdict=True))


def test_to_json_refuses_a_stored_verdict_that_contradicts_the_comparisons():
    rec = _record(_passing())
    with pytest.raises(ValueError, match="verdict does not match comparisons"):
        to_json(replace(rec, verdict=False))


def test_write_final_refuses_a_contradicting_verdict_and_creates_no_file(tmp_path):
    rec = _record(_passing(), split="test")
    with pytest.raises(ValueError, match="verdict does not match comparisons"):
        write_final(replace(rec, verdict=False), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_write_final_leaves_no_file_when_serialisation_fails(tmp_path):
    rec = replace(_record(_passing(), split="test"), model={"id": object()})
    with pytest.raises(TypeError):
        write_final(rec, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_to_json_refuses_nan():
    rec = replace(_record(_passing()), translator=float("nan"))
    with pytest.raises(ValueError):
        to_json(rec)


def test_failed_final_write_does_not_block_a_later_good_one(tmp_path):
    good = _record(_passing(), split="test")
    with pytest.raises(TypeError):
        write_final(replace(good, model={"id": object()}), tmp_path)
    assert write_final(good, tmp_path).exists()


def _with_comparison(rec: ScoreRecord, index: int, **changes) -> ScoreRecord:
    comparisons = list(rec.comparisons)
    comparisons[index] = replace(comparisons[index], **changes)
    return replace(rec, comparisons=tuple(comparisons))


def test_make_record_rejects_a_headline_that_differs_from_a_comparisons_translator():
    comparisons = [
        replace(_comparison("direct", "baseline", passed=True), translator=0.5),
        replace(_comparison("random", "control", passed=True), translator=0.7),
    ]
    with pytest.raises(ValueError, match="direct"):
        _record(comparisons, translator=0.99)


def test_make_record_names_the_comparison_whose_translator_differs():
    comparisons = [
        _comparison("direct", "baseline", passed=True),
        replace(_comparison("random", "control", passed=True), translator=0.7),
    ]
    with pytest.raises(ValueError, match="random"):
        _record(comparisons)


def test_a_reference_comparison_may_have_its_own_translator_mean():
    reference = replace(_comparison("ceiling", "reference", passed=False), translator=0.123, other=0.223)
    assert _record([*_passing(), reference]).verdict is True


def test_translator_is_compared_within_tolerance():
    near = [replace(c, translator=0.8 + 1e-12) for c in _passing()]
    assert _record(near).verdict is True


@pytest.mark.parametrize("n_items", [0, -1])
def test_make_record_rejects_fewer_than_one_item(n_items):
    with pytest.raises(ValueError, match="n_items"):
        make_record(
            what="x/y",
            split="development",
            n_items=n_items,
            translator=0.8,
            comparisons=_passing(),
            deciding="overall",
            parts={},
            model={},
            data_sha256="0" * 64,
            number_format="float32",
            seeds=(0,),
        )


def test_make_record_rejects_a_passed_that_does_not_match_its_margin():
    lying = replace(_comparison("direct", "baseline", passed=True), other=0.9, margin=-0.1)
    with pytest.raises(ValueError, match="comparison direct: passed does not match its margin"):
        _record([lying, _comparison("random", "control", passed=True)])


def test_passed_is_re_derived_for_a_not_worse_rule():
    inside = replace(_comparison("stage-0", "earlier-stage", passed=True, rule="not_worse"), other=0.81, margin=-0.01)
    assert _record([*_passing(), inside]).verdict is True
    outside = replace(inside, other=0.83, margin=-0.03)
    with pytest.raises(ValueError, match="comparison stage-0: passed does not match its margin"):
        _record([*_passing(), outside])


def test_a_reference_comparisons_passed_is_also_re_derived():
    lying = replace(_comparison("ceiling", "reference", passed=False), other=0.3, margin=0.5)
    with pytest.raises(ValueError, match="comparison ceiling: passed does not match its margin"):
        _record([*_passing(), lying])


def test_render_and_to_json_refuse_a_headline_that_differs_from_a_comparison():
    rec = _record(_passing())
    forged = replace(rec, translator=0.99)
    with pytest.raises(ValueError, match="direct"):
        render(forged)
    with pytest.raises(ValueError, match="direct"):
        to_json(forged)


def test_render_and_to_json_refuse_a_passed_that_does_not_match_its_margin():
    rec = _with_comparison(_record(_passing()), 0, other=0.9, margin=-0.1)
    with pytest.raises(ValueError, match="comparison direct: passed does not match its margin"):
        render(rec)
    with pytest.raises(ValueError, match="comparison direct: passed does not match its margin"):
        to_json(rec)


def test_render_and_to_json_refuse_no_items():
    rec = replace(_record(_passing()), n_items=0)
    with pytest.raises(ValueError, match="n_items"):
        render(rec)
    with pytest.raises(ValueError, match="n_items"):
        to_json(rec)


def test_record_rejects_a_margin_that_is_not_the_difference():
    wrong = replace(_comparison("direct", "baseline", passed=True), margin=0.25)
    with pytest.raises(ValueError, match=r"comparison direct: margin 0\.25 is not translator - other"):
        _record([wrong, _comparison("random", "control", passed=True)])


def test_record_rejects_an_unknown_rule():
    odd = _comparison("direct", "baseline", passed=True, rule="beat")
    with pytest.raises(ValueError, match="comparison direct: unknown rule 'beat'"):
        _record([odd, _comparison("random", "control", passed=True)])


def test_record_rejects_a_negative_noise_figure():
    message = "comparison direct: seed_figure and item_figure must be finite and not negative"
    for change in (
        {"seed_figure": -0.5},
        {"item_figure": -0.5},
        {"seed_figure": float("nan")},
        {"item_figure": float("inf")},
    ):
        bad = replace(_comparison("direct", "baseline", passed=True), **change)
        with pytest.raises(ValueError, match=message):
            _record([bad, _comparison("random", "control", passed=True)])


def test_write_final_creates_the_folder(tmp_path):
    rec = _record(_passing(), split="test")
    path = write_final(rec, tmp_path / "a" / "b")
    assert path.parent == tmp_path / "a" / "b" and json.loads(path.read_text()) == json.loads(to_json(rec))


def test_write_final_leaves_no_temporary_file(tmp_path):
    rec = _record(_passing(), split="test")
    write_final(rec, tmp_path)
    with pytest.raises(FinalExistsError):
        write_final(rec, tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["messages_transfer_target.final.json"]


def test_record_rejects_an_infinite_translator_score():
    with pytest.raises(ValueError, match="the translator score must be finite, got inf"):
        _record(_passing(), translator=float("inf"))
    with pytest.raises(ValueError, match="the translator score must be finite, got nan"):
        _record(_passing(), translator=float("nan"))


def test_record_rejects_a_comparison_with_an_infinite_mean():
    for change in (
        {"other": float("-inf"), "margin": float("inf")},
        {"margin": float("nan")},
        {"translator": float("inf")},
    ):
        bad = replace(_comparison("direct", "baseline", passed=True), **change)
        with pytest.raises(ValueError, match="comparison direct: translator, other and margin must be finite"):
            _record([bad, _comparison("random", "control", passed=True)])


def test_write_final_leaves_nothing_when_the_write_fails(tmp_path, monkeypatch):
    rec = _record(_passing(), split="test")

    def failing(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(record_module.os, "link", failing)
    with pytest.raises(OSError):
        write_final(rec, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_record_rejects_a_non_finite_part():
    for value in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match=r"part 'seen' must be finite, got "):
            make_record(
                what="messages/transfer/target",
                split="development",
                n_items=8,
                translator=0.8,
                comparisons=_passing(),
                deciding="overall",
                parts={"held-out": 0.75, "seen": value},
                model={"id": "tiny-model", "revision": "abc123"},
                data_sha256="0" * 64,
                number_format="float32",
                seeds=(0, 1, 2),
            )


def test_render_and_to_json_reject_a_part_made_non_finite_after_the_record():
    record = make_record(
        what="messages/transfer/target",
        split="development",
        n_items=8,
        translator=0.8,
        comparisons=_passing(),
        deciding="overall",
        parts={"held-out": 0.75, "seen": 0.5},
        model={"id": "tiny-model", "revision": "abc123"},
        data_sha256="0" * 64,
        number_format="float32",
        seeds=(0, 1, 2),
    )
    for changed in (replace(record, parts={"seen": float("nan")}), replace(record, parts={"seen": float("inf")})):
        with pytest.raises(ValueError, match=r"part 'seen' must be finite, got "):
            render(changed)
        with pytest.raises(ValueError, match=r"part 'seen' must be finite, got "):
            to_json(changed)


def test_a_beats_pass_inside_the_seed_spread_is_refused():
    beats = replace(_comparison("direct", "baseline", passed=True), seed_figure=0.4, item_figure=0.02)  # margin 0.3
    assert beats.item_figure < beats.margin < beats.seed_figure and beats.rule == "beats"
    control = _comparison("random", "control", passed=True)
    with pytest.raises(ValueError, match="comparison direct: passed does not match its margin"):
        _record([beats, control])
    accepted = _record([replace(beats, passed=False), control])
    assert accepted.verdict is False


def test_a_not_worse_tie_is_a_pass():
    tie = replace(
        _comparison("stage-0", "earlier-stage", passed=True, rule="not_worse"),
        other=0.8,
        margin=0.0,
        seed_figure=0.0,
        item_figure=0.0,
    )
    assert tie.margin == 0 and tie.passed is True
    assert _record([*_passing(), tie]).verdict is True
    with pytest.raises(ValueError, match="comparison stage-0: passed does not match its margin"):
        _record([*_passing(), replace(tie, passed=False)])


def test_a_beats_margin_equal_to_the_noise_is_not_a_pass():
    level = replace(
        _comparison("direct", "baseline", passed=False), other=0.3, margin=0.5, seed_figure=0.5, item_figure=0.25
    )
    assert level.margin == max(level.seed_figure, level.item_figure) and level.rule == "beats"
    control = _comparison("random", "control", passed=True)
    assert _record([level, control]).verdict is False
    with pytest.raises(ValueError, match="comparison direct: passed does not match its margin"):
        _record([replace(level, passed=True), control])


def test_to_json_refuses_nan_in_the_model_metadata():
    rec = _record(_passing())
    fine = replace(rec, model={"id": "tiny-model", "revision": "abc123", "extra": 1.5})
    assert json.loads(to_json(fine))["model"]["extra"] == 1.5
    with pytest.raises(ValueError):
        to_json(replace(rec, model={"id": "tiny-model", "revision": "abc123", "extra": float("nan")}))


def test_render_shows_the_header_the_deciding_measure_and_every_part():
    rec = _record(_passing())
    assert len(rec.parts) >= 2
    lines = render(rec).splitlines()
    assert (
        lines[0].startswith("translator (")
        and rec.what in lines[0]
        and rec.split in lines[0]
        and f"{rec.n_items} items" in lines[0]
    )
    assert "deciding measure: overall" in lines
    assert "part held-out: 0.7500" in lines
    assert "part seen: 0.8500" in lines
    assert f"deciding measure: {rec.deciding}" in lines
    for name, value in rec.parts.items():
        assert f"part {name}: {value:.4f}" in lines


def test_a_comparison_with_zero_noise_figures_is_accepted():
    handmade = replace(_comparison("direct", "baseline", passed=True), seed_figure=0.0, item_figure=0.0)
    rec = _record([handmade, replace(_comparison("random", "control", passed=True), seed_figure=0.0, item_figure=0.0)])
    assert rec.verdict is True and json.loads(to_json(rec))["comparisons"][0]["seed_figure"] == 0.0
    # identical items, run deterministically: both figures come out as exactly zero
    comparisons = [
        compare("direct", "baseline", GOOD, GOOD, deterministic=True),
        compare("random", "control", GOOD, GOOD, deterministic=True),
    ]
    assert all(c.seed_figure == 0.0 and c.item_figure == 0.0 for c in comparisons)
    tied = _record(comparisons, translator=sum(GOOD) / len(GOOD))
    assert tied.verdict is False  # a tie does not beat anything
    assert json.loads(to_json(tied))["comparisons"][0]["item_figure"] == 0.0


def test_render_of_a_failed_record_lists_only_the_failed_comparisons():
    rec = _record(
        [
            _comparison("direct", "baseline", passed=True),
            _comparison("random", "control", passed=False),
            _comparison("stage-0", "earlier-stage", passed=True, rule="not_worse"),
            _comparison("stage-1", "earlier-stage", passed=False, rule="not_worse"),
        ]
    )
    assert rec.verdict is False
    rendered = render(rec)
    assert "not better than random" in rendered
    assert "not as good as stage-1" in rendered
    assert "not better than direct" not in rendered
    assert "not as good as stage-0" not in rendered
    assert "not better than stage-0" not in rendered and "PASS" not in rendered


def test_to_json_sorts_keys_and_indents_two_spaces():
    rec = _record(_passing())
    text = to_json(rec)
    lines = text.splitlines()
    assert lines[0] == "{" and lines[-1] == "}" and text.endswith("}\n")
    top = [m[1] for line in lines if (m := re.match(r'^  "(\w+)":', line))]
    assert top == [
        "code_version", "comparisons", "data_sha256", "deciding", "library_versions", "model",
        "n_items", "number_format", "parts", "seeds", "split", "translator", "verdict", "what",
    ]  # fmt: skip
    # one more level, two more spaces: the model, a part, and the fields of a comparison, each with sorted keys
    assert '    "id": "tiny-model",' in lines and '    "revision": "abc123"' in lines
    assert lines.index('    "id": "tiny-model",') + 1 == lines.index('    "revision": "abc123"')
    assert '    "held-out": 0.75,' in lines and '    "seen": 0.85' in lines
    assert lines[lines.index('  "comparisons": [') + 1] == "    {"
    first = lines.index("    {")
    fields_of_first = [m[1] for line in lines[first + 1 : first + 10] if (m := re.match(r'^      "(\w+)":', line))]
    assert fields_of_first == [
        "item_figure",
        "kind",
        "margin",
        "name",
        "other",
        "passed",
        "rule",
        "seed_figure",
        "translator",
    ]
    assert all(len(line) - len(line.lstrip(" ")) in (0, 2, 4, 6) for line in lines)


def test_the_headline_may_differ_from_a_comparisons_mean_by_a_rounding_error_near_zero():
    # |0.0 - 5e-10| is inside the absolute tolerance 1e-9, though not inside 1e-9 of 0.0 relative to it
    near_zero = [replace(c, translator=0.0, other=-0.5, margin=0.5, passed=True) for c in _passing()]
    assert _record(near_zero, translator=5e-10).verdict is True
    with pytest.raises(ValueError, match="comparison direct: its translator mean"):
        _record(near_zero, translator=2e-9)  # beyond the absolute tolerance


def test_a_margin_may_differ_from_the_difference_by_a_rounding_error_near_zero():
    # translator - other is exactly 0.0; a margin of 5e-10 is a rounding error, one of 2e-9 is not
    tiny = [replace(c, translator=0.8, other=0.8, margin=5e-10, passed=False) for c in _passing()]
    assert _record(tiny).verdict is False
    off = [replace(c, margin=2e-9) for c in tiny]
    with pytest.raises(ValueError, match="comparison direct: margin 2e-09 is not translator - other"):
        _record(off)


def test_a_final_score_is_written_through_a_part_file_beside_it(tmp_path, monkeypatch):
    rec = _record(_passing(), split="test")
    directory = tmp_path / "scores"
    sources = []
    real_link = record_module.os.link

    def spy(source, destination):
        sources.append((Path(source), Path(destination)))
        real_link(source, destination)

    monkeypatch.setattr(record_module.os, "link", spy)
    path = write_final(rec, directory)
    ((source, destination),) = sources
    assert destination == path
    assert source.parent == directory  # the same folder, so the link cannot cross file systems
    assert source.name.startswith(path.name + ".") and source.name.endswith(".part")
    assert source != path and not source.exists()
    assert [entry.name for entry in directory.iterdir()] == [path.name]


def test_a_part_file_that_has_vanished_does_not_hide_the_real_failure(tmp_path, monkeypatch):
    rec = _record(_passing(), split="test")

    def refusing(source, destination):
        Path(source).unlink()  # e.g. a temp-folder cleaner got there first
        raise OSError("link refused")

    monkeypatch.setattr(record_module.os, "link", refusing)
    with pytest.raises(OSError, match="link refused"):
        write_final(rec, tmp_path)
    assert list(tmp_path.iterdir()) == []
