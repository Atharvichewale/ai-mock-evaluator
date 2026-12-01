"""Tests for MCQ / short-answer grading and overall feedback (MOCK model)."""

import json

import pytest

from src.config import load_settings
from src.grader import grade_mcq, grade_question, grade_short, overall_feedback, parse_choice
from src.schemas import QuestionKey, RetrievedContext, StudentAnswer
from src.vlm import MockVLM

MCQ = QuestionKey(question_no=2, qtype="mcq", question="Sum of residuals?", options={"A": "Max", "C": "Zero"},
                  answer_key="C (Zero)", rubric="exact", max_marks=1)
SHORT = QuestionKey(question_no=31, qtype="short", question="What does K represent in K-Means?",
                    answer_key="The predefined number of clusters or groups the data will be divided into.",
                    rubric="K = number of clusters", max_marks=2)


@pytest.mark.parametrize(("text", "letter"), [
    ("C", "C"), ("c)", "C"), ("Ans: b", "B"), ("??", None),
    ("6.B C", "C"),                       # Student_2: B crossed out, C written (teacher CSV: C)
    ("D, All of the mentioned", "D"), ("B. regression", "B"), ("A.TP/(TP+FN)", "A"),
    ("B,8. C, Margin points", "C"),       # Student_9: corrected answer with option text
])
def test_parse_choice(text: str, letter: str | None) -> None:
    assert parse_choice(text) == letter


def test_mcq_correct_wrong_blank() -> None:
    assert grade_mcq(MCQ, StudentAnswer(question_no=2, text="C")).marks_awarded == 1
    wrong = grade_mcq(MCQ, StudentAnswer(question_no=2, text="A"))
    assert wrong.status == "wrong" and "A (Max)" in wrong.mistakes[0].mistake
    blank = grade_mcq(MCQ, None)
    assert blank.status == "wrong" and blank.summary == "Not attempted."


def test_short_answer_mock_grades() -> None:
    s, m = load_settings(), MockVLM()
    ctx = RetrievedContext(key=SHORT, method="filter")
    good = grade_short(m, ctx, StudentAnswer(question_no=31, text="K is the number of clusters the data is divided into"), s)
    assert good.status == "correct" and good.marks_awarded == 2
    part = grade_short(m, ctx, StudentAnswer(question_no=31, text="k in k-means algorithm is the pre-defined cluster."), s)
    assert part.status == "partially correct" and 0 < part.marks_awarded < 2 and part.mistakes
    assert grade_short(m, ctx, StudentAnswer(question_no=31, text="  "), s).summary == "Not attempted."


class _InconsistentModel:
    """Always answers without any marks -> invalid every time."""

    model_id = "bad"
    calls = 0

    def generate(self, prompt, images=None, max_new_tokens=512, meta=None):  # noqa: ANN001
        self.calls += 1
        return json.dumps({"status": "correct", "summary": "looks fine"})


def test_short_answer_invalid_output_falls_back_to_review() -> None:
    m = _InconsistentModel()
    r = grade_short(m, RetrievedContext(key=SHORT, method="filter"), StudentAnswer(question_no=31, text="x"),
                    load_settings())
    assert m.calls == 3  # first try + 2 retries
    assert r.needs_review and r.marks_awarded == 0 and r.summary.startswith("NOT GRADED")


def test_grade_question_dispatch_and_overall() -> None:
    s, m = load_settings(), MockVLM()
    r1 = grade_question(m, RetrievedContext(key=MCQ, method="filter"), StudentAnswer(question_no=2, text="C"), s)
    r2 = grade_question(m, RetrievedContext(key=SHORT, method="semantic"), None, s)
    assert r1.retrieval_method == "filter" and r2.status == "wrong"
    ov = overall_feedback(m, [r1, r2], s)
    assert "1/3" in ov.overall_summary and "Q31" in ov.overall_comment
