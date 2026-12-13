import dataclasses
import json
import os
import re
import warnings
from pathlib import Path

import pytest

from neuralese import records
from neuralese.records import RecordError, StoredRecord, check_record, write_record


def _record(**changes) -> StoredRecord:
    base = StoredRecord(
        part_type="listener",
        role="scoring listener",
        split="train",
        seed=1,
        number_format="float32",
        code_version="abc1234",
        inputs={"base_model": "m", "corpus_sha256": "aaa"},
    )
    return dataclasses.replace(base, **changes)


def _artifact(tmp_path):
    artifact = tmp_path / "listener.pt"
    artifact.write_bytes(b"x")
    return artifact


def test_round_trip(tmp_path):
    artifact = _artifact(tmp_path)
    record = _record()
    path = write_record(artifact, record)
    assert path == tmp_path / "listener.pt.record.json"
    assert path.exists()
    assert check_record(artifact, record, remedy="x") == record


def test_record_file_is_json_with_sorted_keys(tmp_path):
    artifact = _artifact(tmp_path)
    path = write_record(artifact, _record())
    text = path.read_text()
    data = json.loads(text)
    assert data["inputs"] == {"base_model": "m", "corpus_sha256": "aaa"}
    assert list(data) == sorted(data)
    assert list(data["inputs"]) == sorted(data["inputs"])


def test_missing_artifact_message(tmp_path):
    artifact = tmp_path / "listener.pt"
    with pytest.raises(RecordError) as e:
        check_record(artifact, _record(), remedy="neuralese messages train")
    assert str(e.value) == f"{artifact} is missing. Run: neuralese messages train"


def test_missing_record_message(tmp_path):
    artifact = _artifact(tmp_path)
    with pytest.raises(RecordError) as e:
        check_record(artifact, _record(), remedy="neuralese messages train")
    assert str(e.value) == f"{artifact} has no stored record. Run: neuralese messages train"


def test_field_mismatch_names_field_and_both_values(tmp_path):
    artifact = _artifact(tmp_path)
    write_record(artifact, _record(seed=1))
    with pytest.raises(RecordError) as e:
        check_record(artifact, _record(seed=2), remedy="redo it")
    assert "field 'seed' expected 2, found 1" in str(e.value)
    assert str(e.value) == (
        f"{artifact}: stored record field 'seed' expected 2, found 1. Run: redo it"
    )


def test_first_differing_field_in_declaration_order_is_reported(tmp_path):
    artifact = _artifact(tmp_path)
    write_record(artifact, _record(split="train", number_format="float32"))
    with pytest.raises(RecordError) as e:
        check_record(
            artifact, _record(split="test", number_format="bfloat16"), remedy="x"
        )
    assert "field 'split' expected 'test', found 'train'" in str(e.value)


def test_input_mismatch_names_the_key(tmp_path):
    artifact = _artifact(tmp_path)
    write_record(artifact, _record())
    expected = _record(inputs={"base_model": "m", "corpus_sha256": "bbb"})
    with pytest.raises(RecordError) as e:
        check_record(artifact, expected, remedy="x")
    assert "field 'inputs.corpus_sha256' expected 'bbb', found 'aaa'" in str(e.value)


def test_input_key_absent_from_stored_record_is_a_mismatch(tmp_path):
    artifact = _artifact(tmp_path)
    write_record(artifact, _record(inputs={"base_model": "m"}))
    with pytest.raises(RecordError) as e:
        check_record(artifact, _record(), remedy="x")
    assert "field 'inputs.corpus_sha256' expected 'aaa', found None" in str(e.value)


def test_input_key_absent_from_expected_record_is_a_mismatch(tmp_path):
    artifact = _artifact(tmp_path)
    write_record(artifact, _record())
    with pytest.raises(RecordError) as e:
        check_record(artifact, _record(inputs={"base_model": "m"}), remedy="x")
    assert "field 'inputs.corpus_sha256' expected None, found 'aaa'" in str(e.value)


def test_none_seed_round_trips(tmp_path):
    artifact = _artifact(tmp_path)
    record = _record(seed=None, split="none")
    write_record(artifact, record)
    assert check_record(artifact, record, remedy="x") == record


def test_role_distinguishes_two_listeners(tmp_path):
    artifact = _artifact(tmp_path)
    write_record(artifact, _record(role="scoring listener"))
    with pytest.raises(RecordError) as e:
        check_record(artifact, _record(role="translator's listener"), remedy="x")
    assert "field 'role'" in str(e.value)


def test_code_version_mismatch_warns_and_loads(tmp_path):
    artifact = _artifact(tmp_path)
    write_record(artifact, _record(code_version="abc1234"))
    with pytest.warns(
        records.RecordWarning, match="made by code version abc1234, now running def5678"
    ) as caught:
        got = check_record(
            artifact, _record(code_version="def5678"), remedy="x"
        )
    assert got.code_version == "abc1234"
    assert str(caught[0].message) == (
        f"{artifact}: made by code version abc1234, now running def5678"
    )


def test_matching_code_version_does_not_warn(tmp_path):
    artifact = _artifact(tmp_path)
    write_record(artifact, _record())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_record(artifact, _record(), remedy="x")


def test_code_version_mismatch_does_not_hide_another_mismatch(tmp_path):
    artifact = _artifact(tmp_path)
    write_record(artifact, _record(code_version="abc1234", seed=1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a warning here would fail the test
        with pytest.raises(RecordError) as e:
            check_record(
                artifact, _record(code_version="def5678", seed=2), remedy="x"
            )
    assert "field 'seed' expected 2, found 1" in str(e.value)


def test_record_warning_is_a_user_warning():
    assert issubclass(records.RecordWarning, UserWarning)
    assert issubclass(RecordError, RuntimeError)


def _unreadable_message(artifact, reason_pattern, remedy):
    return (
        rf"{re.escape(str(artifact))}: stored record is unreadable \({reason_pattern}\)\. "
        rf"Run: {re.escape(remedy)}"
    )


def _stored_data(**changes):
    data = dataclasses.asdict(_record())
    data.update(changes)
    return data


def _write_raw(artifact, text):
    path = artifact.with_name(artifact.name + ".record.json")
    path.write_text(text)
    return path


def test_truncated_record_file_stops_with_a_remedy(tmp_path):
    artifact = _artifact(tmp_path)
    text = json.dumps(_stored_data())
    _write_raw(artifact, text[: len(text) // 2])
    with pytest.raises(RecordError, match=_unreadable_message(artifact, ".+", "redo it")) as e:
        check_record(artifact, _record(), remedy="redo it")
    assert str(e.value).endswith("). Run: redo it")
    assert str(e.value).startswith(f"{artifact}: stored record is unreadable (")


def test_empty_record_file_stops_with_a_remedy(tmp_path):
    artifact = _artifact(tmp_path)
    _write_raw(artifact, "")
    with pytest.raises(RecordError, match=_unreadable_message(artifact, ".+", "redo it")):
        check_record(artifact, _record(), remedy="redo it")


@pytest.mark.parametrize("text", ["[]", "3", "null", '"text"'])
def test_record_file_that_is_not_an_object_stops_with_a_remedy(tmp_path, text):
    artifact = _artifact(tmp_path)
    _write_raw(artifact, text)
    with pytest.raises(RecordError, match=_unreadable_message(artifact, ".+", "redo it")):
        check_record(artifact, _record(), remedy="redo it")


def test_record_file_with_an_extra_key_stops_with_a_remedy(tmp_path):
    artifact = _artifact(tmp_path)
    _write_raw(artifact, json.dumps(_stored_data(surprise=1)))
    with pytest.raises(
        RecordError, match=_unreadable_message(artifact, ".*surprise.*", "redo it")
    ):
        check_record(artifact, _record(), remedy="redo it")


def test_record_file_with_a_missing_key_stops_with_a_remedy(tmp_path):
    artifact = _artifact(tmp_path)
    data = _stored_data()
    del data["number_format"]
    _write_raw(artifact, json.dumps(data))
    with pytest.raises(
        RecordError, match=_unreadable_message(artifact, ".*number_format.*", "redo it")
    ):
        check_record(artifact, _record(), remedy="redo it")


def test_write_record_replaces_atomically_from_the_same_directory(tmp_path, monkeypatch):
    artifact = _artifact(tmp_path)
    calls = []
    real_replace = os.replace

    def spy(source, destination):
        calls.append((Path(source), Path(destination)))
        real_replace(source, destination)

    monkeypatch.setattr(records.os, "replace", spy)
    path = write_record(artifact, _record())
    ((source, destination),) = calls
    assert destination == path
    assert source.parent == path.parent
    assert source != path
    assert sorted(entry.name for entry in tmp_path.iterdir()) == [
        "listener.pt",
        "listener.pt.record.json",
    ]


def test_failed_write_leaves_no_partial_record_and_keeps_the_old_one(tmp_path, monkeypatch):
    artifact = _artifact(tmp_path)
    path = write_record(artifact, _record(seed=1))
    original = path.read_text()

    def failing(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr(records.os, "replace", failing)
    with pytest.raises(OSError, match="disk full"):
        write_record(artifact, _record(seed=2))
    assert path.read_text() == original
    assert sorted(entry.name for entry in tmp_path.iterdir()) == [
        "listener.pt",
        "listener.pt.record.json",
    ]


def test_failed_first_write_leaves_nothing_behind(tmp_path, monkeypatch):
    artifact = _artifact(tmp_path)

    def failing(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr(records.os, "replace", failing)
    with pytest.raises(OSError):
        write_record(artifact, _record())
    assert [entry.name for entry in tmp_path.iterdir()] == ["listener.pt"]


def test_check_record_reports_inputs_that_are_not_an_object(tmp_path):
    artifact = _artifact(tmp_path)
    record = _record()
    path = write_record(artifact, record)
    data = json.loads(path.read_text())
    data["inputs"] = None
    path.write_text(json.dumps(data))
    with pytest.raises(RecordError, match="inputs is not a JSON object"):
        check_record(artifact, record, remedy="x")


def test_a_record_file_that_is_not_utf8_stops_with_a_remedy(tmp_path):
    artifact = _artifact(tmp_path)
    path = artifact.with_name(artifact.name + ".record.json")
    path.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(RecordError, match=_unreadable_message(artifact, ".+", "redo it")) as e:
        check_record(artifact, _record(), remedy="redo it")
    assert str(e.value).endswith("). Run: redo it")
    assert str(e.value).startswith(f"{artifact}: stored record is unreadable (")


def test_a_written_record_sorts_keys_and_indents_two_spaces(tmp_path):
    artifact = _artifact(tmp_path)
    text = write_record(artifact, _record()).read_text()
    lines = text.splitlines()
    assert lines[0] == "{" and lines[-1] == "}" and text.endswith("}\n")
    top = [m[1] for line in lines if (m := re.match(r'^  "(\w+)":', line))]
    assert top == ["code_version", "inputs", "number_format", "part_type", "role", "seed", "split"]
    # the nested object is one level deeper, two more spaces, and its keys are sorted too
    assert lines[lines.index('  "inputs": {') + 1 :][:2] == ['    "base_model": "m",', '    "corpus_sha256": "aaa"']
    assert '  "seed": 1,' in lines and '  "part_type": "listener",' in lines


def test_an_unreadable_record_message_carries_the_parsers_own_reason(tmp_path):
    artifact = _artifact(tmp_path)
    _write_raw(artifact, '{"part_type": ')
    try:
        json.loads('{"part_type": ')
    except json.JSONDecodeError as error:
        reason = str(error)
    with pytest.raises(RecordError) as e:
        check_record(artifact, _record(), remedy="redo it")
    assert str(e.value) == f"{artifact}: stored record is unreadable ({reason}). Run: redo it"
    assert reason != "None" and "line 1" in reason


def test_a_code_version_warning_points_at_the_caller_of_check_record(tmp_path):
    artifact = _artifact(tmp_path)
    write_record(artifact, _record(code_version="abc1234"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_record(artifact, _record(code_version="def5678"), remedy="x")  # this call is the one blamed
    (warning,) = caught
    assert warning.category is records.RecordWarning
    assert Path(warning.filename).resolve() == Path(__file__).resolve()
