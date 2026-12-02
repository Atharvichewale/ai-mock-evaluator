"""Tests for the benchmark comparison logic (labels, exclusions, metrics)."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from benchmark import compare, natural_key, status_from_marks, summarise  # noqa: E402

from src.config import load_settings  # noqa: E402
from src.schemas import QuestionResult, SheetReport  # noqa: E402


def _q(n: int, qtype: str, ans: str, marks: float, status: str) -> QuestionResult:
    return QuestionResult(question_no=n, qtype=qtype, question="?", student_answer=ans, status=status,
                          marks_awarded=marks, max_marks=1 if qtype == "mcq" else 2, summary="s", teacher_comment="c")


REPORT = SheetReport(
    sheet_name="Student_9", model_id="mock", total_awarded=3.5, total_max=7, overall_summary="o", overall_comment="c",
    questions=[_q(1, "mcq", "D", 0, "wrong"), _q(2, "mcq", "C", 1, "correct"),
               _q(21, "short", "x", 1.5, "partially correct"), _q(22, "short", "y", 1, "partially correct"),
               _q(23, "short", "", 0, "wrong")],
)


def test_natural_sort_and_status() -> None:
    assert sorted(["Student_10", "Student_2", "Student_1"], key=natural_key) == ["Student_1", "Student_2", "Student_10"]
    assert [status_from_marks(m, 2) for m in (0, 1, 2)] == ["wrong", "partially correct", "correct"]


def test_compare_labels_and_exclusions() -> None:
    labels = pd.Series({"Q1": "D", "Q2": "C", "Q21": "2", "Q22": "NC", "Q23": "", "total": "4"})
    rows = {r["question_no"]: r for r in compare(REPORT, labels, {1: "D", 2: "C"})}
    assert rows[1]["teacher_marks"] == 1 and rows[1]["read_correct"]        # teacher key Q1 = D
    assert rows[21]["abs_err"] == 0.5 and rows[21]["teacher_status"] == "correct"
    assert rows[22]["excluded"].startswith("teacher value 'NC'")
    assert rows[23]["teacher_marks"] == 0 and rows[23]["teacher_status"] == "wrong"  # blank = not attempted


def test_summary_markdown() -> None:
    labels = pd.Series({"Q1": "D", "Q2": "C", "Q21": "2", "Q22": "1", "Q23": "", "total": "4"})
    df = pd.DataFrame(compare(REPORT, labels, {1: "D", 2: "C"}))
    sheets = pd.DataFrame([{"sheet": "Student_9", "pred_total": 3.5, "teacher_total": 4.0, "total_abs_err": 0.5,
                            "seconds": 1.0}])
    md = summarise(df, sheets, load_settings(), argparse.Namespace(official_key=False, label_source="test"))
    assert "| Short: within ±1 mark | 100.0% |" in md
    assert "| Student_9 | 3.5 | 0 | 4 | 0.5 | 1.0 |" in md  # sheet | predicted | pending review | teacher | ...
