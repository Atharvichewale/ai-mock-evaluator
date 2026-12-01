"""Tests for the annotated-image renderer."""

from pathlib import Path

from PIL import Image

from src.annotate import COLORS, annotate_page, annotate_sheet, note_text
from src.preprocess import PreparedPage
from src.schemas import BBox, Mistake, QuestionResult


def _page(index: int = 0, blank: bool = False) -> PreparedPage:
    im = Image.new("RGB", (800, 1100), "white")
    return PreparedPage(index=index, display=im, enhanced=im, angle=0.0, ink_ratio=0.0 if blank else 0.02,
                        is_blank=blank)


def _result(q: int, status: str, marks: float, box: BBox | None, qtype: str = "short") -> QuestionResult:
    mx = 1.0 if qtype == "mcq" else 2.0
    return QuestionResult(
        question_no=q, qtype=qtype, question="?", student_answer="x", status=status, marks_awarded=marks,
        max_marks=mx, summary="s", teacher_comment="Add an example.", page=0 if box else None, box=box,
        mistakes=[] if status == "correct" else [Mistake(mistake="m", correction="Correct answer: B (Something)"
                                                         if qtype == "mcq" else "Mention overfitting.")],
    )


def test_note_text() -> None:
    assert note_text(_result(1, "wrong", 0, None, "mcq")) == "Ans: B"
    assert note_text(_result(22, "partially correct", 1, None)) == "Mention overfitting."
    assert note_text(_result(22, "correct", 2, None)) == ""


def test_annotate_page_layout_and_colours() -> None:
    results = [_result(21, "correct", 2, BBox(x0=100, y0=100, x1=500, y1=200)),
               _result(22, "wrong", 0, BBox(x0=100, y0=300, x1=500, y1=400))]
    img = annotate_page(_page(), results, header="Student_X - page 1/1", total=2, max_total=4)
    assert img.width > 800 and img.height > 1100           # side panel + header band added
    pixels = set(img.getdata())
    assert COLORS["correct"] in pixels and COLORS["wrong"] in pixels


def test_annotate_sheet_writes_pngs(tmp_path: Path) -> None:
    results = [_result(1, "correct", 1, BBox(x0=50, y0=50, x1=200, y1=80), "mcq"),
               _result(32, "wrong", 0, None)]
    paths = annotate_sheet([_page(0), _page(1, blank=True)], results, tmp_path, "Student_X")
    assert [p.name for p in paths] == ["Student_X_page1_annotated.png", "Student_X_annotated.png"]
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
