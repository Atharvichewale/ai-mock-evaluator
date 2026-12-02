"""Tests for the second Kaggle run fixes: OOM handling, per-GPU locking, failure isolation, langchain shim."""

import contextlib
import importlib.machinery
import queue
import sys
import threading
import time
import types
from pathlib import Path

import pytest
from PIL import Image

from src.config import load_settings
from src.vlm import TransformersVLM


# ----------------------------------------------------------- fake CUDA
class _FakeOOM(RuntimeError):
    pass


def _fake_torch() -> types.SimpleNamespace:
    cuda = types.SimpleNamespace(
        OutOfMemoryError=_FakeOOM,
        device=lambda dev: contextlib.nullcontext(),
        reset_peak_memory_stats=lambda dev: None,
        max_memory_allocated=lambda dev: 9 * 2**30,
        empty_cache=lambda: None,
    )
    return types.SimpleNamespace(cuda=cuda)


def _vlm(n_replicas: int, run) -> TransformersVLM:  # noqa: ANN001
    """A TransformersVLM without loading anything: fake torch, fake replicas, custom _run."""
    vlm = TransformersVLM.__new__(TransformersVLM)
    vlm.torch = _fake_torch()
    vlm.model_id = "fake"
    vlm.oom_retry_scale = 0.6
    vlm.dead = None
    vlm.replicas = [{"model": None, "device": f"cuda:{i}", "lock": threading.Lock()} for i in range(n_replicas)]
    vlm.parallelism = n_replicas
    vlm._free = queue.Queue()
    for i in range(n_replicas):
        vlm._free.put(i)
    vlm._run = run
    return vlm


def test_oom_retries_once_at_lower_resolution() -> None:
    sizes = []

    def run(replica, prompt, images, max_new_tokens):  # noqa: ANN001
        sizes.append(images[0].width * images[0].height)
        if len(sizes) == 1:
            raise _FakeOOM("CUDA out of memory")
        return '{"answers": []}'

    vlm = _vlm(1, run)
    out = vlm.generate("p", images=[Image.new("RGB", (1000, 1400))], meta={"task": "transcribe", "page": 0})
    assert out == '{"answers": []}'
    assert sizes[1] <= 0.61 * sizes[0]          # retried at ~60% of the pixels
    assert vlm._free.qsize() == 1                # replica returned


def test_oom_twice_raises_and_releases_replica() -> None:
    def run(replica, prompt, images, max_new_tokens):  # noqa: ANN001
        raise _FakeOOM("CUDA out of memory")

    vlm = _vlm(1, run)
    with pytest.raises(_FakeOOM):
        vlm.generate("p", images=[Image.new("RGB", (800, 800))])
    assert vlm._free.qsize() == 1 and not vlm.replicas[0]["lock"].locked()


def test_one_generation_per_gpu_at_a_time() -> None:
    active = {"cuda:0": 0, "cuda:1": 0}
    max_seen = {"cuda:0": 0, "cuda:1": 0}
    guard = threading.Lock()

    def run(replica, prompt, images, max_new_tokens):  # noqa: ANN001
        dev = replica["device"]
        with guard:
            active[dev] += 1
            max_seen[dev] = max(max_seen[dev], active[dev])
        time.sleep(0.02)
        with guard:
            active[dev] -= 1
        return dev

    vlm = _vlm(2, run)
    results: list[str] = []
    threads = [threading.Thread(target=lambda: results.append(vlm.generate("p"))) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 8 and set(results) == {"cuda:0", "cuda:1"}  # both GPUs used
    assert max_seen == {"cuda:0": 1, "cuda:1": 1}                     # never two calls on one GPU


# ---------------------------------------------------- failure isolation
class _PageTwoFails:
    model_id = "fake"
    parallelism = 2

    def generate(self, prompt, images=None, max_new_tokens=512, meta=None):  # noqa: ANN001
        if meta["task"] == "transcribe" and meta["page"] == 1:
            raise RuntimeError("CUDA out of memory (simulated)")
        if meta["task"] == "transcribe":
            return '{"answers": [{"question_no": %d, "answer": "Overfitting of the model."}]}' % (21 + meta["page"])
        return '{"results": []}'


def test_failed_page_does_not_sink_the_sheet() -> None:
    from src.ocr import CvLineDetector
    from src.preprocess import prepare_sheet
    from src.reader import read_sheet

    s = load_settings()
    pages = prepare_sheet(Path("data/samples/Student_1.pdf"), s.preprocess, s.pdf.max_side)
    reading = read_sheet(pages, _PageTwoFails(), CvLineDetector(), s, sheet_name="Student_1")
    assert set(reading.answers) == {21, 23}  # pages 1 and 3 read, page 2 failed
    assert "OutOfMemory" not in reading.failed_pages[1] and "CUDA out of memory" in reading.failed_pages[1]


def test_benchmark_summary_records_errors_when_everything_fails(tmp_path: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from benchmark import error_record, failure_summary

    try:
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    except RuntimeError as exc:
        err = error_record("Student_1", exc)
    with pytest.raises(SystemExit):
        failure_summary(tmp_path, load_settings(), [err], "evaluated")
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "No sheet was evaluated successfully" in md and "Student_1" in md and "CUDA out of memory" in md
    assert (tmp_path / "errors.json").exists()


# ------------------------------------------------------ langchain shim
def test_langchain_v1_shim(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ocr import _ensure_langchain_compat

    fake = types.ModuleType("langchain")  # langchain 1.x: package exists, docstore/text_splitter do not
    fake.__spec__ = importlib.machinery.ModuleSpec("langchain", None, is_package=True)
    fake.__path__ = []
    core = types.ModuleType("langchain_core.documents")

    class Document:  # stands in for langchain_core.documents.Document
        pass

    core.Document = Document
    monkeypatch.setitem(sys.modules, "langchain", fake)
    monkeypatch.setitem(sys.modules, "langchain_core", types.ModuleType("langchain_core"))
    monkeypatch.setitem(sys.modules, "langchain_core.documents", core)
    for name in ("langchain.docstore", "langchain.docstore.document", "langchain.text_splitter"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    _ensure_langchain_compat()

    from langchain.docstore.document import Document as D  # noqa: N814 - what PaddleX imports
    from langchain.text_splitter import RecursiveCharacterTextSplitter

    assert D is Document and RecursiveCharacterTextSplitter is not None
    for name in ("langchain.docstore", "langchain.docstore.document", "langchain.text_splitter"):
        sys.modules.pop(name, None)
