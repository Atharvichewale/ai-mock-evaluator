"""Tests for the first-Kaggle-run fixes: MCQ reading, PaddleOCR import, JSON repair, batch grading, debug."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from src import ocr as ocr_mod
from src.config import load_settings
from src.grader import GradeItem, grade_batch
from src.mcq import choice_from_text, combine, ocr_mcq_letters
from src.schemas import BBox, OcrLine, QuestionKey, StudentAnswer
from src.vlm import MockVLM, extract_json


def _lines(texts: list[str]) -> list[OcrLine]:
    return [OcrLine(text=t, box=BBox(x0=0, y0=i * 50, x1=300, y1=i * 50 + 30)) for i, t in enumerate(texts)]


# ------------------------------------------------------------------ MCQ
def test_ocr_mcq_uses_sequence_when_numbers_are_misread() -> None:
    # Real PaddleOCR output for Student_1 page 1 (numbers often misread, letters fine).
    texts = ["1. D", "2.C", "3. B", "4.A", "S. B", "6.B", "7. B", "8.D", "9.", "0.", '". B', "12. C", "13. B",
             "14.C", "IS.B", "16. C", "17. B", "18. C", "19.B", "20 C", "21. Supervised learning is a machine",
             "which we give labeled data"]
    got = ocr_mcq_letters(_lines(texts), list(range(1, 21)))
    expected = "D C B A B B B D D D B C B C B C B C B C".split()  # teacher CSV for Student_1
    correct = sum(got.get(q) == expected[q - 1] for q in range(1, 21))
    assert correct == 18 and 9 not in got and 10 not in got  # D unreadable on 9 and 10 -> left empty
    assert 21 not in got


def test_ocr_mcq_option_text_layout() -> None:
    # Student_9 writes the option text after the letter.
    got = ocr_mcq_letters(_lines(["Answer all question", "1. D, All of the mentioned", "2, B, minimum",
                                  "3. D, All of the mentioned", "4, B. regression"]), list(range(1, 21)))
    assert got == {1: "D", 2: "B", 3: "D", 4: "B"}


def test_ocr_mcq_ignores_pages_without_mcq_block() -> None:
    assert ocr_mcq_letters(_lines(["26. Distinguish between", "structured data are", "a lot of text"]),
                           list(range(1, 21))) == {}


def test_combine_vote_and_priority() -> None:
    sources = {"ocr": {1: "D", 2: "D", 4: "C"}, "page": {1: "D", 2: "C", 3: "A"}}
    assert combine(sources, [1, 2, 3, 4, 5], priority=("ocr", "page")) == {1: "D", 2: "D", 3: "A", 4: "C"}
    # 1: agree; 2: tie -> ocr (first); 3/4: single source; 5: nothing
    assert combine(sources, [2], priority=("page", "ocr"), strategy="priority") == {2: "C"}


@pytest.mark.parametrize(("text", "letter"), [("6BC", "C"), ("1, B", "B"), ("D", "D"), ("Data", None)])
def test_choice_from_text(text: str, letter: str | None) -> None:
    assert choice_from_text(text) == letter


# ------------------------------------------------------------- JSON
@pytest.mark.parametrize(("raw", "expected"), [
    ('Here you go:\n```json\n{"a": 1,}\n```', {"a": 1}),
    ("{'status': 'wrong', 'ok': True, 'x': None}", {"status": "wrong", "ok": True, "x": None}),
    ('{"results": [{"question_no": 21, "summary": "cut off', {"results": [{"question_no": 21, "summary": "cut off"}]}),
    ('{"s": "line1\nline2"}', {"s": "line1\nline2"}),
    ("<think>hmm {</think>{“q”: 2}", {"q": 2}),
])
def test_extract_json_repairs(raw: str, expected: dict) -> None:
    assert extract_json(raw) == expected


# ----------------------------------------------------- batch grading
KEY = QuestionKey(question_no=22, qtype="short", question="M1 99% train / 30% test?", answer_key="Overfitting.",
                  rubric="Overfitting = 2", max_marks=2)


class _BatchModel:
    """Batch reply misses Q23 and mangles Q24; single-question calls succeed."""

    model_id = "fake"
    parallelism = 2

    def __init__(self) -> None:
        self.tasks: list[str] = []

    def generate(self, prompt, images=None, max_new_tokens=512, meta=None):  # noqa: ANN001
        self.tasks.append(meta["task"])
        if meta["task"] == "grade_batch":
            return 'Sure! {"results": [{"question_no": 22, "marks_awarded": "2/2", "summary": "ok"}, ' \
                   '{"question_no": 24, "status": "great"}]}'
        return '{"status": "partially correct", "marks_awarded": 1, "summary": "s", "teacher_comment": "c"}'


def test_grade_batch_regrades_missing_items_individually() -> None:
    from src.schemas import RetrievedContext

    items = [GradeItem(answer=StudentAnswer(question_no=q, text="model memorised training data"), key=KEY,
                       question=KEY.question, max_marks=2, ctx=RetrievedContext(key=KEY, method="filter"))
             for q in (22, 23, 24)]
    m = _BatchModel()
    out = grade_batch(m, items, load_settings())
    assert set(out) == {22, 23, 24}
    assert out[22].marks_awarded == 2 and out[22].status == "correct"
    assert out[23].marks_awarded == 1 and out[24].marks_awarded == 1  # re-graded one by one
    assert m.tasks.count("grade_batch") == 1


class _BrokenModel:
    model_id = "broken"
    parallelism = 1

    def generate(self, prompt, images=None, max_new_tokens=512, meta=None):  # noqa: ANN001
        return "I cannot grade this."


def test_grade_batch_never_leaves_a_question_silently_ungraded() -> None:
    items = [GradeItem(answer=StudentAnswer(question_no=27, text="z-score and IQR"), key=None,
                       question="Describe outlier detection.", max_marks=2)]
    out = grade_batch(_BrokenModel(), items, load_settings())
    assert out[27].needs_review and out[27].summary.startswith("NOT GRADED")


def test_grade_batch_mock_matches_single() -> None:
    from src.schemas import RetrievedContext

    item = GradeItem(answer=StudentAnswer(question_no=22, text="Overfitting"), key=KEY, question=KEY.question,
                     max_marks=2, ctx=RetrievedContext(key=KEY, method="filter"))
    out = grade_batch(MockVLM(), [item], load_settings())
    assert out[22].status == "correct" and out[22].key_source == "dataset"


# ----------------------------------------------------- PaddleOCR import
def test_paddle_import_failure_is_cached_and_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr_mod, "_PADDLE", {})
    monkeypatch.setitem(sys.modules, "paddleocr", None)  # makes `import paddleocr` raise ImportError
    with pytest.raises(ocr_mod.PaddleUnavailable) as e1:
        ocr_mod.paddleocr_module()
    with pytest.raises(ocr_mod.PaddleUnavailable) as e2:
        ocr_mod.paddleocr_module()
    assert e1.value is e2.value  # never re-imported (PaddleX cannot initialise twice)
    assert "ModuleNotFoundError" in str(e1.value)  # the real exception type, not "not installed"
    s = load_settings()
    s.mock_models = False
    assert isinstance(ocr_mod.get_line_detector(s), ocr_mod.CvLineDetector)  # graceful fallback
    assert ocr_mod.get_orientation_fn(s) is None


# ------------------------------------------------------------- debug
def test_benchmark_debug_files(tmp_path: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from benchmark import add_mcq_sources, save_debug

    rows = [{"question_no": 1, "qtype": "mcq", "teacher_answer": "D", "pred_answer": "B"},
            {"question_no": 21, "qtype": "short", "teacher_marks": 2, "pred_marks": 1}]
    trace = {"mcq": {"page": {"1": "B"}, "ocr": {"1": "D"}, "final": {"1": "D"}}}
    add_mcq_sources(rows, trace)
    assert rows[0]["read_page"] == "B" and rows[0]["read_final"] == "D" and "read_page" not in rows[1]
    save_debug(tmp_path, "Student_X", rows, trace)
    csv = pd.read_csv(tmp_path / "debug" / "Student_X_compare.csv")
    assert list(csv["read_ocr"].fillna(""))[:1] == ["D"] and "read_crop" not in csv.columns
    assert json.loads((tmp_path / "debug" / "Student_X.json").read_text(encoding="utf-8"))["trace"]["mcq"]["ocr"]
