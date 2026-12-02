"""Run #3 stability fixes: fatal CUDA errors, single-replica sequential mode, Paddle on CPU, review display."""

import sys
import threading
import types
from pathlib import Path

import pytest
from PIL import Image

from src.config import load_settings
from src.schemas import QuestionResult, SheetReport, score_text
from src.vlm import CudaFatalError, MockVLM, get_model, is_cuda_fatal
from tests.test_gpu_and_failures import _vlm

ILLEGAL = "CUDA error: an illegal memory access was encountered\nCUDA kernel errors might be asynchronously reported"


# ------------------------------------------------------- fatal CUDA errors
@pytest.mark.parametrize(("msg", "fatal"), [
    (ILLEGAL, True), ("CUDA error: device-side assert triggered", True),
    ("CUDA out of memory. Tried to allocate 2 GiB", False), ("invalid JSON", False),
])
def test_is_cuda_fatal(msg: str, fatal: bool) -> None:
    assert is_cuda_fatal(RuntimeError(msg)) is fatal


def test_fatal_cuda_error_kills_model_and_fails_fast() -> None:
    calls = []

    def run(replica, prompt, images, max_new_tokens):  # noqa: ANN001
        calls.append(1)
        raise RuntimeError(ILLEGAL)

    vlm = _vlm(1, run)
    with pytest.raises(CudaFatalError, match="illegal memory access"):
        vlm.generate("p", images=[Image.new("RGB", (100, 100))], meta={"task": "read_mcq", "page": 0})
    assert vlm.dead and len(calls) == 1
    with pytest.raises(CudaFatalError, match="Restart the Kaggle session"):
        vlm.generate("p")                      # second call never reaches the GPU
    assert len(calls) == 1 and vlm._free.qsize() == 1


class _DiesOnFirstCall:
    model_id = "fake"
    parallelism = 1

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, prompt, images=None, max_new_tokens=512, meta=None):  # noqa: ANN001
        self.calls += 1
        raise CudaFatalError("CUDA failure on cuda:0 during transcribe page=0: illegal memory access")


def test_sheet_stops_immediately_after_fatal_cuda_error(tmp_path: Path) -> None:
    from src.pipeline import Evaluator

    s = load_settings()
    s.paths.chroma_dir = tmp_path / "chroma"
    ev = Evaluator(s)
    ev.model = _DiesOnFirstCall()
    with pytest.raises(CudaFatalError):
        ev.evaluate("data/samples/Student_1.pdf", out_dir=tmp_path / "out", mode="dataset")
    assert ev.model.calls == 1                 # no more GPU calls after the first failure


def test_benchmark_stops_the_run_after_fatal_cuda_error() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from benchmark import stop_after_cuda_failure

    skipped = stop_after_cuda_failure(["Student_3", "Student_4"])
    assert [e["sheet"] for e in skipped] == ["Student_3", "Student_4"]
    assert all(e["error"].startswith("SKIPPED") for e in skipped)


# --------------------------------------------- single replica, sequential
def test_default_is_one_replica_and_no_threads() -> None:
    s = load_settings()
    assert s.model.parallel is False and get_model(s).parallelism == 1
    s.mock_models = False
    assert s.active_profile.devices is None and s.active_profile.device_map == "cuda:0"
    s.model.parallel = True
    assert s.active_profile.devices == ["cuda:0", "cuda:1"]
    assert "crop" not in load_settings().mcq.sources   # MCQ crop reader disabled by default


class _ThreadRecorder(MockVLM):
    def __init__(self) -> None:
        super().__init__(parallelism=1)
        self.threads: set[str] = set()

    def generate(self, prompt, images=None, max_new_tokens=512, meta=None):  # noqa: ANN001
        self.threads.add(threading.current_thread().name)
        return super().generate(prompt, images, max_new_tokens, meta)


def test_sequential_mode_runs_everything_in_the_calling_thread() -> None:
    from src.ocr import CvLineDetector
    from src.preprocess import prepare_sheet
    from src.reader import read_sheet

    s = load_settings()
    pages = prepare_sheet("data/samples/Student_1.pdf", s.preprocess, s.pdf.max_side)
    m = _ThreadRecorder()
    read_sheet(pages, m, CvLineDetector(), s, sheet_name="Student_1")
    assert m.threads == {threading.current_thread().name}


# ------------------------------------------------------------ Paddle CPU
def test_paddle_forced_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from src import ocr

    seen = []
    fake = types.SimpleNamespace(
        __version__="3.2.0", set_device=lambda d: seen.append(d),
        device=types.SimpleNamespace(is_compiled_with_cuda=lambda: True))
    monkeypatch.setitem(sys.modules, "paddle", fake)
    ocr._force_paddle_cpu()
    assert seen == ["cpu"]


# ------------------------------------------------------ needs review display
def _q(n: int, status: str, marks: float, review: bool = False) -> QuestionResult:
    return QuestionResult(question_no=n, qtype="short", question="?", student_answer="x", status=status,
                          marks_awarded=marks, max_marks=2, summary="s", teacher_comment="c", needs_review=review)


def test_review_is_never_a_wrong_zero() -> None:
    r = _q(21, "wrong", 1.5, review=True)
    assert (r.status, r.marks_awarded, r.needs_review) == ("needs review", 0.0, True)
    assert score_text(12, 50, 3) == "12/50 + 3 pending review" and score_text(12, 50) == "12/50"
    rep = SheetReport(sheet_name="S", model_id="m", questions=[r], total_awarded=12, total_max=50,
                      overall_summary="o", overall_comment="c", pending_review=1)
    assert rep.score_text == "12/50 + 1 pending review"


def test_annotation_shows_amber_question_mark_for_review(tmp_path: Path) -> None:
    from src.annotate import AMBER, RED, annotate_page
    from src.preprocess import PreparedPage
    from src.schemas import BBox

    im = Image.new("RGB", (800, 1100), "white")
    page = PreparedPage(index=0, display=im, enhanced=im, angle=0.0, ink_ratio=0.02, is_blank=False)
    r = _q(27, "wrong", 0, review=True)
    r.box, r.page = BBox(x0=200, y0=200, x1=600, y1=300), 0
    out = annotate_page(page, [r], header="S", total=12, max_total=50, pending=1)
    pixels = set(out.getdata())
    assert AMBER in pixels and RED not in pixels          # "?" in amber, no red cross anywhere
