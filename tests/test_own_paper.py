"""Sheets that are NOT the built-in exam: a different subject with a custom key, and a phone photo.

The VLM is mocked: each test sheet has a sidecar `<file>.mock.json` with the transcription a real
model would return, so the rest of the pipeline (preprocessing, RAG, grading, annotation) is real.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from src.config import load_settings
from src.custom_key import build_custom_keys
from src.pipeline import Evaluator
from src.preprocess import load_pages, preprocess_page
from src.schemas import NO_KEY_LABEL
from tests.photo_utils import make_phone_photo

BIOLOGY_LINES = [
    "1. Photosynthesis is how green plants make glucose",
    "   from carbon dioxide and water using sunlight.",
    "2. B",
    "3. Osmosis is when water moves through a membrane.",
    "4. The heart pumps blood around the body.",
]
BIOLOGY_TRANSCRIPTION = {"0": [
    {"question_no": 1, "question_text": "", "answer": "Photosynthesis is how green plants make glucose from carbon dioxide and water using sunlight."},
    {"question_no": 2, "question_text": "", "answer": "B"},
    {"question_no": 3, "question_text": "", "answer": "Osmosis is when water moves through a membrane."},
    {"question_no": 4, "question_text": "What does the heart do?", "answer": "The heart pumps blood around the body."},
]}


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "arial.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def render_sheet(lines: list[str], size: tuple[int, int] = (1240, 1754)) -> Image.Image:
    """A clean 'answer sheet' page with dark-blue text lines (stand-in for handwriting)."""
    page = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(page)
    f = _font(38)
    for i, line in enumerate(lines):
        d.text((90, 140 + i * 95), line, font=f, fill=(25, 35, 150))
    return page


def _with_sidecar(path: Path, transcription: dict) -> Path:
    Path(str(path) + ".mock.json").write_text(json.dumps(transcription), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def evaluator(tmp_path_factory: pytest.TempPathFactory) -> Evaluator:
    s = load_settings()
    s.paths.chroma_dir = tmp_path_factory.mktemp("chroma_own")
    return Evaluator(s)


# ----------------------------------------------------- test case 1: other subject + custom key
def test_other_subject_with_custom_answer_key(evaluator: Evaluator, tmp_path: Path) -> None:
    sheet = _with_sidecar(tmp_path / "biology_test.png", BIOLOGY_TRANSCRIPTION)
    render_sheet(BIOLOGY_LINES).save(sheet)
    keys = build_custom_keys(
        "1. What is photosynthesis?\n2. Which gas do plants absorb?\nA. Oxygen\nB. Carbon dioxide\n3. Define osmosis.",
        "1. Process by which green plants make glucose from carbon dioxide and water using sunlight energy.\n"
        "2. B\n3. Movement of water molecules across a semi-permeable membrane from high to low water concentration.",
        "4, 1, 3", default_marks=5)
    builtin_count = evaluator.store.count()

    report = evaluator.evaluate(sheet, out_dir=tmp_path / "out", custom_keys=keys)

    assert report.key_mode == "custom"
    by_q = {r.question_no: r for r in report.questions}
    assert set(by_q) == {1, 2, 3, 4}
    assert by_q[1].key_source == "custom" and by_q[1].status == "correct" and by_q[1].marks_awarded == 4
    assert by_q[2].qtype == "mcq" and by_q[2].status == "correct"
    assert by_q[3].key_source == "custom" and by_q[3].status == "partially correct"
    # Q4 is on the sheet but not in the teacher's key -> graded without a key, clearly flagged
    assert by_q[4].key_source == "model_knowledge" and by_q[4].low_confidence
    assert by_q[4].question == "What does the heart do?" and NO_KEY_LABEL in by_q[4].summary
    assert report.total_max == 4 + 1 + 3 + evaluator.settings.fallback.default_max_marks
    # the temporary collection is gone and the built-in one is untouched
    assert evaluator.store.count() == builtin_count
    assert all(Path(p).exists() for p in report.annotated_images)


def test_other_subject_without_key_is_not_graded_as_builtin(evaluator: Evaluator, tmp_path: Path) -> None:
    """Numbers collide with the built-in exam (Q21-23) but the content does not -> open mode."""
    transcription = {"0": [
        {"question_no": 21, "question_text": "Explain Newton's second law.", "answer": "Force equals mass times acceleration, F = ma."},
        {"question_no": 22, "question_text": "What is the capital of Australia?", "answer": "The capital of Australia is Canberra."},
        {"question_no": 23, "question_text": "", "answer": "The French Revolution began in 1789 and ended the monarchy."},
    ]}
    sheet = _with_sidecar(tmp_path / "physics.png", transcription)
    render_sheet(["21. F = ma", "22. Canberra", "23. 1789 revolution"]).save(sheet)

    report = evaluator.evaluate(sheet, out_dir=tmp_path / "out2", default_max_marks=2)

    assert report.key_mode == "open"
    assert [r.question_no for r in report.questions] == [21, 22, 23]
    assert all(r.low_confidence and r.key_source == "model_knowledge" for r in report.questions)
    assert report.questions[0].max_marks == 2
    assert report.questions[2].needs_review  # no question text on the sheet and no key -> cannot grade
    saved = json.loads((tmp_path / "out2" / "physics_report.json").read_text(encoding="utf-8"))
    assert saved["key_mode"] == "open" and all(q["low_confidence"] for q in saved["questions"])


# --------------------------------------------------------------- test case 2: phone photo
def test_phone_photo_preprocessing(tmp_path: Path) -> None:
    page = render_sheet(BIOLOGY_LINES)
    photo = make_phone_photo(page, size=(2000, 2700))
    # Phones store the sensor image sideways + an EXIF orientation tag (6 = rotate 90 CW to view).
    sideways = photo.transpose(Image.Transpose.ROTATE_90)
    exif = Image.Exif()
    exif[0x0112] = 6
    path = tmp_path / "phone.jpg"
    sideways.save(path, quality=88, exif=exif)

    loaded = load_pages(path, max_side=2339)[0]
    assert loaded.size[1] > loaded.size[0]                      # EXIF rotation applied -> portrait
    prepared = preprocess_page(loaded, load_settings().preprocess)
    assert prepared.warped and prepared.shadow_removed
    w, h = prepared.display.size
    assert abs(h / w - 2 ** 0.5) < 0.05                         # flattened to page proportions
    corners = np.array(prepared.display.convert("L"))[[5, 5, -5, -5], [5, -5, 5, -5]]
    assert corners.min() > 200                                  # table background cropped away
    assert not prepared.is_blank


def test_phone_photo_full_pipeline(evaluator: Evaluator, tmp_path: Path) -> None:
    path = _with_sidecar(tmp_path / "photo_answer.jpg", {"0": [
        {"question_no": None, "question_text": "What is photosynthesis? [5 marks]", "max_marks": 5,
         "answer": "Plants make food from sunlight, water and carbon dioxide."}]})
    make_phone_photo(render_sheet(BIOLOGY_LINES[:2])).save(path, quality=85)

    report = evaluator.evaluate(path, out_dir=tmp_path / "out3")

    assert report.key_mode == "open" and len(report.questions) == 1
    q = report.questions[0]
    assert q.question_no == 1 and q.max_marks == 5 and q.low_confidence  # single unnumbered answer -> Q1
    assert len(report.annotated_images) == 2 and all(Path(p).exists() for p in report.annotated_images)


# ------------------------------------------------------------ app flow (context mode)
def test_context_mode_never_uses_the_builtin_exam(evaluator: Evaluator, tmp_path: Path) -> None:
    """The app grades against the teacher's context only: a dataset sheet without a key is 'open'."""
    report = evaluator.evaluate("data/samples/Student_1.pdf", out_dir=tmp_path / "ctx", mode="context")
    assert report.key_mode == "open" and all(q.key_source == "model_knowledge" for q in report.questions)
    demo = evaluator.evaluate("data/samples/Student_1.pdf", out_dir=tmp_path / "demo", mode="dataset")
    assert demo.key_mode == "dataset" and len(demo.questions) == 35


def test_several_images_are_one_sheet(evaluator: Evaluator, tmp_path: Path) -> None:
    from src.preprocess import load_pages

    files = []
    for i, page in enumerate(load_pages("data/samples/Student_1.pdf")[:3]):
        files.append(tmp_path / f"page{i + 1}.png")
        page.save(files[-1])
    report = evaluator.evaluate(files, sheet_name="Student_1", out_dir=tmp_path / "multi", mode="dataset")
    assert {q.page for q in report.questions if q.page is not None} == {0, 1, 2}
    assert len(report.annotated_images) == 4  # 3 pages + combined image
