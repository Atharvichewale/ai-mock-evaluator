"""Tests for Pydantic schemas and config loading."""

import pytest
from pydantic import ValidationError

from src.config import load_settings
from src.schemas import BBox, GradeOutput, PageTranscription, QuestionKey


def test_grade_output_valid_and_consistent() -> None:
    g = GradeOutput.model_validate(
        {"status": "Partially_Correct", "marks_awarded": 1.5, "summary": "ok",
         "teacher_comment": "add example", "mistakes": [{"mistake": "a", "correction": "b"}],
         "extra_field": "ignored"}
    )
    assert g.status == "partially correct"
    assert g.validate_against(2.0) is g


@pytest.mark.parametrize(
    ("status", "marks"),
    [("correct", 1.0), ("wrong", 1.0), ("partially correct", 2.0), ("correct", 2.5), ("correct", 1.3)],
)
def test_grade_output_inconsistent_raises(status: str, marks: float) -> None:
    g = GradeOutput(status=status, marks_awarded=marks, summary="s", teacher_comment="c")
    with pytest.raises(ValueError):
        g.validate_against(2.0)


def test_grade_output_is_forgiving_but_needs_marks() -> None:
    g = GradeOutput.model_validate({"status": "excellent", "marks_awarded": "1.3/2"})
    assert g.status is None
    n = g.normalise(2.0)  # clamp, round to 0.5, derive status, fill text
    assert (n.marks_awarded, n.status) == (1.5, "partially correct") and n.summary
    assert GradeOutput(marks_awarded=7).normalise(2).status == "correct"
    with pytest.raises(ValidationError):
        GradeOutput.model_validate({"status": "correct"})  # no marks -> invalid -> retried


def test_bbox_order() -> None:
    with pytest.raises(ValidationError):
        BBox(x0=10, y0=0, x1=5, y1=5)


def test_transcription_handles_null_answer() -> None:
    t = PageTranscription.model_validate({"answers": [{"question_no": 3, "answer": None}]})
    assert t.answers[0].answer == ""


def test_question_key_document() -> None:
    k = QuestionKey(question_no=3, qtype="mcq", question="Q?", options={"A": "x"},
                    answer_key="A", rubric="exact", max_marks=1)
    doc = k.to_document()
    assert "Question 3" in doc and "A. x" in doc and "Max marks: 1" in doc


def test_settings_mock_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOCK_MODELS", "1")
    s = load_settings()
    assert s.active_profile.backend == "mock"
    monkeypatch.setenv("MOCK_MODELS", "0")
    monkeypatch.setenv("MODEL_PROFILE", "qwen3vl-8b-2gpu")
    s = load_settings()
    assert s.active_profile.device_map == "auto"
    monkeypatch.setenv("MODEL_PROFILE", "nope")
    with pytest.raises(ValueError, match="not found"):
        _ = load_settings().active_profile
