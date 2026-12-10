import dataclasses
import json
import warnings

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
