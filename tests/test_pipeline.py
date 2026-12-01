"""End-to-end pipeline + app tests in MOCK mode."""

import json
from pathlib import Path

import pytest
from PIL import Image

from src.config import Settings, load_settings
from src.pipeline import Evaluator, apply_mcq_override
from src.schemas import SheetReport

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


@pytest.fixture(scope="module")
def evaluator(tmp_path_factory: pytest.TempPathFactory) -> Evaluator:
    s: Settings = load_settings()
    s.paths.chroma_dir = tmp_path_factory.mktemp("chroma")
    return Evaluator(s)


@pytest.mark.skipif(not (SAMPLES / "Student_1.pdf").exists(), reason="sample sheet missing")
def test_full_pipeline_sample(evaluator: Evaluator, tmp_path: Path) -> None:
    report = evaluator.evaluate(SAMPLES / "Student_1.pdf", out_dir=tmp_path)
    assert len(report.questions) == 35 and report.total_max == 50
    assert report.total_awarded == pytest.approx(sum(q.marks_awarded for q in report.questions))
    q1 = report.questions[0]
    assert q1.student_answer == "D" and q1.status == "wrong"          # official key says B
    assert report.questions[1].status == "correct"                     # Q2: C
    assert {q.status for q in report.questions} <= {"correct", "partially correct", "wrong"}
    assert all(Path(p).exists() for p in report.annotated_images)
    saved = SheetReport.model_validate(json.loads((tmp_path / "Student_1_report.json").read_text(encoding="utf-8")))
    assert saved.total_awarded == report.total_awarded
    assert report.overall_summary and report.overall_comment


def test_pipeline_on_unknown_image(evaluator: Evaluator, tmp_path: Path) -> None:
    img = Image.new("RGB", (1200, 1700), "white")
    from PIL import ImageDraw

    d = ImageDraw.Draw(img)
    for i in range(10):
        for x in range(100, 1000, 70):
            d.rectangle([x, 150 + i * 120, x + 50, 185 + i * 120], fill=(20, 20, 140))
    p = tmp_path / "photo_sheet.png"
    img.save(p)
    report = evaluator.evaluate(p, out_dir=tmp_path / "out")
    assert len(report.questions) == 35
    assert sum(q.student_answer != "" for q in report.questions) >= 20  # synthetic mock answers


def test_mcq_override(tmp_path_factory: pytest.TempPathFactory) -> None:
    s = load_settings()
    s.paths.chroma_dir = tmp_path_factory.mktemp("chroma2")
    ev = Evaluator(s, mcq_overrides={1: "D"})
    key = ev.keys[0]
    assert apply_mcq_override(key, "D").answer_key.startswith("D (All of the mentioned)")
    if (SAMPLES / "Student_1.pdf").exists():
        report = ev.evaluate(SAMPLES / "Student_1.pdf", out_dir=tmp_path_factory.mktemp("o"))
        assert report.questions[0].status == "correct"


def test_app_builds() -> None:
    import app

    demo = app.build_ui()
    assert demo is not None
