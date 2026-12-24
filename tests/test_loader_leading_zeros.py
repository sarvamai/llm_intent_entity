"""Numeric transcripts must keep their leading zeros (issue #31)."""

import json
from pathlib import Path

from llm_intent_entity.main import load_and_validate_dataset

REQUIRED = {"ground_truth", "asr_output", "audio_file", "language"}


def test_csv_keeps_leading_zeros(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    path.write_text(
        'ground_truth,asr_output,audio_file,language\n"00123","123",example.wav,english\n',
        encoding="utf-8",
    )

    df = load_and_validate_dataset(str(path), REQUIRED)

    assert df["ground_truth"].tolist() == ["00123"]
    assert df["asr_output"].tolist() == ["123"]


def test_jsonl_keeps_leading_zeros(tmp_path: Path) -> None:
    path = tmp_path / "sample.jsonl"
    row = {
        "ground_truth": "00123",
        "asr_output": "123",
        "audio_file": "example.wav",
        "language": "english",
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    df = load_and_validate_dataset(str(path), REQUIRED)

    assert df["ground_truth"].tolist() == ["00123"]
    assert df["asr_output"].tolist() == ["123"]


def test_plain_text_columns_are_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    path.write_text(
        "ground_truth,asr_output,audio_file,language\nhello,hello,example.wav,english\n",
        encoding="utf-8",
    )

    df = load_and_validate_dataset(str(path), REQUIRED)

    assert df["ground_truth"].tolist() == ["hello"]
    assert df["language"].tolist() == ["english"]
