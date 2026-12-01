"""Tests for parsing a teacher-supplied question paper / answer key."""

import pytest

from src.custom_key import CustomKeyError, build_custom_keys, parse_marks, parse_numbered


def test_parse_numbered_formats() -> None:
    text = "1. What is X?\n2) Define Y\n   over two lines\nQ3: Pick one\nQuestion 4 - last"
    assert parse_numbered(text) == {1: "What is X?", 2: "Define Y over two lines", 3: "Pick one", 4: "last"}
    assert parse_numbered("Explain osmosis.") == {1: "Explain osmosis."}
    assert parse_numbered("  ") == {}


@pytest.mark.parametrize(("text", "expected"), [
    ("5", {1: 5.0, 2: 5.0}), ("2, 3", {1: 2.0, 2: 3.0}), ("1: 4; 2: 1.5", {1: 4.0, 2: 1.5}), ("", {}),
])
def test_parse_marks(text: str, expected: dict) -> None:
    assert parse_marks(text, [1, 2]) == expected


@pytest.mark.parametrize("bad", ["2, 3, 4", "abc", "0", "1: 500"])
def test_parse_marks_errors(bad: str) -> None:
    with pytest.raises(CustomKeyError):
        parse_marks(bad, [1, 2])


def test_build_custom_keys() -> None:
    keys = build_custom_keys("1. What is photosynthesis?\n2. Which gas do plants absorb?\nA. O2\nB. CO2\n3. Define osmosis.",
                             "1. Plants make glucose from CO2 and water using light.\n2. B", "4, 1, 3", default_marks=5)
    assert [(k.question_no, k.qtype, k.max_marks) for k in keys] == [(1, "short", 4), (2, "mcq", 1), (3, "short", 3)]
    assert keys[2].answer_key == ""          # question without a model answer -> graded without key
    assert "A. O2" in keys[1].question       # options stay with the question text


def test_build_custom_keys_errors() -> None:
    with pytest.raises(CustomKeyError, match="not in the questions"):
        build_custom_keys("1. Q", "1. A", "1: 2, 7: 3", default_marks=5)
    assert build_custom_keys("", "", "", default_marks=5) == []
