"""Tests for preprocessing, line detection, answer matching and mock VLM reading."""

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from src.config import load_settings
from src.ocr import CvLineDetector, locate_answers
from src.preprocess import load_pages, prepare_sheet, preprocess_page
from src.reader import read_sheet
from src.schemas import BBox, OcrLine, PageTranscription
from src.vlm import InvalidModelOutput, MockVLM, extract_json, generate_json, get_model

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "samples" / "Student_1.pdf"


def _fake_page(n_lines: int = 5) -> Image.Image:
    im = Image.new("RGB", (800, 1000), "white")
    d = ImageDraw.Draw(im)
    for i in range(n_lines):
        y = 100 + i * 120
        for x in range(60, 700, 55):  # "words" with gaps (solid bars would look like ruled lines)
            d.rectangle([x, y, x + 40, y + 30], fill=(20, 40, 160))
    return im


def test_load_image_and_blank_detection(tmp_path: Path) -> None:
    p = tmp_path / "blank.png"
    Image.new("RGB", (400, 600), "white").save(p)
    pages = load_pages(p)
    assert len(pages) == 1
    assert preprocess_page(pages[0], load_settings().preprocess).is_blank


def test_unsupported_file(tmp_path: Path) -> None:
    p = tmp_path / "x.txt"
    p.write_text("hi")
    with pytest.raises(ValueError, match="Unsupported"):
        load_pages(p)


def test_cv_line_detector_finds_lines() -> None:
    lines = CvLineDetector().detect(_fake_page(5))
    assert len(lines) == 5
    assert all(55 <= ln.box.x0 <= 65 and 700 <= ln.box.x1 <= 710 for ln in lines)


def test_locate_answers_with_number_anchors() -> None:
    lines = [OcrLine(text=t, box=BBox(x0=0, y0=i * 50, x1=500, y1=i * 50 + 30)) for i, t in enumerate(
        ["26. Distinguish structured", "data rows and cols", "28. Data pre-processing is", "the process", "cleaning"])]
    boxes = locate_answers(lines, [(26, "Distinguish structured data rows"), (28, "Data pre-processing is the process cleaning")])
    assert boxes[0] is not None and boxes[0].y0 == 0 and boxes[0].y1 == 80
    assert boxes[1] is not None and boxes[1].y0 == 100 and boxes[1].y1 == 230


def test_locate_answers_without_text_is_proportional() -> None:
    lines = [OcrLine(text="", box=BBox(x0=0, y0=i * 50, x1=500, y1=i * 50 + 30)) for i in range(6)]
    boxes = locate_answers(lines, [(1, "A"), (2, "B"), (21, "x" * 200)])
    assert [b.y0 for b in boxes if b] == [0, 50, 100]
    assert boxes[2] is not None and boxes[2].y1 == 280


def test_extract_json_variants() -> None:
    assert extract_json('<think>hmm {"a": 1}</think> Sure: {"answers": [{"q": "}"}]} trailing') == {"answers": [{"q": "}"}]}
    assert extract_json('```json\n{"x": 2}\n```') == {"x": 2}
    with pytest.raises(ValueError):
        extract_json("no json here")


class _FlakyModel:
    model_id = "flaky"

    def __init__(self, bad: int) -> None:
        self.bad, self.calls = bad, 0

    def generate(self, prompt, images=None, max_new_tokens=512, meta=None):  # noqa: ANN001
        self.calls += 1
        return "oops not json" if self.calls <= self.bad else '{"answers": [{"question_no": 3, "answer": "B"}]}'


def test_generate_json_retries_then_succeeds() -> None:
    m = _FlakyModel(bad=2)
    out = generate_json(m, "p", PageTranscription, retries=2)
    assert m.calls == 3 and out.answers[0].answer == "B"


def test_generate_json_gives_up() -> None:
    with pytest.raises(InvalidModelOutput):
        generate_json(_FlakyModel(bad=5), "p", PageTranscription, retries=2)


def test_mock_model_is_selected() -> None:
    assert isinstance(get_model(load_settings()), MockVLM)


@pytest.mark.skipif(not SAMPLE.exists(), reason="sample sheet missing")
def test_read_sample_sheet() -> None:
    s = load_settings()
    pages = prepare_sheet(SAMPLE, s.preprocess, s.pdf.max_side)
    assert len(pages) == 4 and pages[3].is_blank
    answers = read_sheet(pages, get_model(s), CvLineDetector(), s, sheet_name="Student_1").answers
    assert answers[1].text == "D" and answers[1].page == 0
    assert answers[26].page == 1 and answers[35].page == 2
    assert all(a.box is not None for a in answers.values())
    # answers on a page are ordered top to bottom
    assert answers[26].box.y0 < answers[28].box.y0 < answers[30].box.y0
