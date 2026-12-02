"""Text-line detection and answer-region matching.

Backends (all return `OcrLine`s in page pixel coordinates):
- `paddle`: PaddleOCR (PP-OCRv5) line boxes + recognised text.
- `cv`:     OpenCV projection-profile line segmentation (boxes only, no text). Used in MOCK
            mode and as an automatic fallback if PaddleOCR is unavailable.

`locate_answers` then maps each transcribed question to a region on the page: lines whose
text starts with the question number (or resembles the answer) become anchors, and the
remaining answers are spread over the lines in between, proportional to answer length.
"""

from __future__ import annotations

import logging
import math
import os
import re
from difflib import SequenceMatcher
from typing import Protocol

import cv2
import numpy as np
from PIL import Image

from src.config import Settings
from src.preprocess import INK_THRESHOLD
from src.schemas import BBox, OcrLine

log = logging.getLogger(__name__)

NUMBER_RE = re.compile(r"^\s*[(\[]?\s*(\d{1,2})\s*[.,)\]:;/|\-]")
CHARS_PER_LINE = 50  # rough handwritten characters per line, used to weight unanchored answers


class LineDetector(Protocol):
    name: str

    def detect(self, image: Image.Image) -> list[OcrLine]: ...


class CvLineDetector:
    """Find handwritten text lines with a horizontal ink projection profile."""

    name = "cv"

    def detect(self, image: Image.Image) -> list[OcrLine]:
        gray = np.array(image.convert("L"))
        h, w = gray.shape
        ink = (gray < INK_THRESHOLD).astype(np.uint8)
        # Remove ruled lines / margins (long straight strokes) so they don't merge text rows.
        vert = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 10)))
        horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (w // 5, 1)))
        ink = ink & (1 - vert) & (1 - horiz)
        # Also erase long straight strokes at small angles (slanted rules / header lines).
        long_lines = cv2.HoughLinesP(ink * 255, 1, np.pi / 360, threshold=w // 6, minLineLength=w // 3, maxLineGap=8)
        for x1, y1, x2, y2 in (long_lines[:, 0] if long_lines is not None else []):
            if abs(y2 - y1) < 0.15 * abs(x2 - x1) + 1:
                cv2.line(ink, (int(x1), int(y1)), (int(x2), int(y2)), 0, thickness=7)
        ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))  # drop specks

        profile = ink.sum(axis=1)
        rows = profile > max(4, int(0.003 * w))
        bands: list[list[int]] = []
        for y, on in enumerate(rows):
            if on:
                if bands and y - bands[-1][1] <= 3:  # only bridge tiny gaps
                    bands[-1][1] = y
                else:
                    bands.append([y, y])
        bands = [b for b in bands if b[1] - b[0] >= max(8, h // 200)]
        if not bands:
            return []

        # Split bands that are much taller than a typical line (touching descenders).
        median_h = float(np.median([b[1] - b[0] for b in bands]))
        bands = [b for b in bands if b[1] - b[0] >= 0.5 * median_h]  # drop ruled lines / specks
        split: list[tuple[int, int]] = []
        for y0, y1 in bands:
            n = max(1, round((y1 - y0) / (median_h * 1.15))) if (y1 - y0) > 1.8 * median_h else 1
            step = (y1 - y0) / n
            split += [(int(y0 + i * step), int(y0 + (i + 1) * step)) for i in range(n)]

        lines: list[OcrLine] = []
        for y0, y1 in split:
            cols = np.where(ink[y0 : y1 + 1].sum(axis=0) > 0)[0]
            if cols.size == 0:
                continue
            lines.append(OcrLine(text="", box=BBox(x0=int(cols[0]), y0=y0, x1=int(cols[-1]), y1=y1)))
        return lines



# ------------------------------------------------------------ PaddleOCR import
class PaddleUnavailable(RuntimeError):
    """PaddleOCR could not be imported; the message carries the REAL underlying error."""


_PADDLE: dict[str, object] = {}


def _ensure_langchain_compat() -> None:
    """Make `import paddleocr` work when langchain >= 1.0 is installed (e.g. preinstalled on Kaggle).

    PaddleX imports `langchain.docstore.document.Document`, `langchain.text_splitter` and
    `langchain_community.vectorstores.FAISS` whenever *any* langchain is installed (it checks only
    that the package exists, not its version). They are used only by PaddleX's RAG retriever, which
    this project never calls, but langchain 1.x removed them, so the whole import fails with
    "ModuleNotFoundError: No module named 'langchain.docstore'". For each missing name we register
    a module that points to the real class in its new home (langchain_core / langchain_text_splitters)
    or, if that is absent too, a placeholder. Nothing is changed when the real modules exist.
    """
    import importlib
    import importlib.util
    import sys
    import types

    shims = [
        ("langchain", "langchain.docstore.document", "Document", ["langchain_core.documents"]),
        ("langchain", "langchain.text_splitter", "RecursiveCharacterTextSplitter", ["langchain_text_splitters"]),
        ("langchain_community", "langchain_community.vectorstores", "FAISS", []),
    ]
    for package, module_name, attr, providers in shims:
        if importlib.util.find_spec(package) is None:
            continue  # PaddleX skips the import when the package is not installed
        try:
            getattr(importlib.import_module(module_name), attr)
            continue  # real module works
        except Exception:  # noqa: BLE001 - missing or broken: replace below
            pass
        obj = None
        for prov in providers:
            try:
                obj = getattr(importlib.import_module(prov), attr)
                break
            except Exception:  # noqa: BLE001
                continue
        if obj is None:
            obj = type(attr, (), {"__doc__": "Placeholder: unused by this project (PaddleX RAG retriever)."})
        parts = module_name.split(".")
        for i in range(1, len(parts) + 1):
            name = ".".join(parts[:i])
            if name in sys.modules and i < len(parts):
                continue
            try:
                if i < len(parts):
                    importlib.import_module(name)
                    continue
            except Exception:  # noqa: BLE001
                pass
            mod = sys.modules.get(name) if i == len(parts) and name in sys.modules else None
            if mod is None:
                mod = types.ModuleType(name)
                mod.__path__ = []  # behave like a package for sub-imports
                sys.modules[name] = mod
            if i > 1:
                setattr(sys.modules[".".join(parts[: i - 1])], parts[i - 1], mod)
        setattr(sys.modules[module_name], attr, obj)
        log.info("langchain compat shim: %s.%s -> %s", module_name, attr, getattr(obj, "__module__", "placeholder"))


def paddleocr_module():  # noqa: ANN201 - returns the paddleocr module
    """Import PaddleOCR exactly once per process and cache the module (or the original error).

    PaddleX (inside PaddleOCR) refuses to initialise twice ("PDX has already been initialized"),
    so a failed or repeated import must never be retried. The real exception is logged with its
    traceback instead of being reported as "not installed".
    """
    if "module" in _PADDLE:
        return _PADDLE["module"]
    if "error" in _PADDLE:
        raise _PADDLE["error"]  # type: ignore[misc]
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")  # skip slow connectivity checks
    try:
        _ensure_langchain_compat()
        import paddleocr
    except Exception as exc:  # noqa: BLE001 - any failure is reported with its real cause
        log.error("PaddleOCR import failed: %s: %s", type(exc).__name__, exc, exc_info=True)
        err = PaddleUnavailable(f"PaddleOCR import failed: {type(exc).__name__}: {exc}")
        _PADDLE["error"] = err
        raise err from exc
    _force_paddle_cpu()
    _PADDLE["module"] = paddleocr
    return paddleocr


def _force_paddle_cpu() -> None:
    """PaddlePaddle must never touch the GPU: it shares the process (and the CUDA driver) with torch.

    requirements.txt installs the CPU-only wheel; this also covers a GPU wheel being present.
    """
    try:
        import paddle

        paddle.set_device("cpu")
        cuda_build = bool(paddle.device.is_compiled_with_cuda())
        log.info("PaddlePaddle %s running on CPU (GPU-capable build: %s)", paddle.__version__, cuda_build)
        if cuda_build:
            log.warning("A GPU build of PaddlePaddle is installed; it is forced to CPU. Prefer the CPU wheel "
                        "(pip install paddlepaddle==3.2.0) so it cannot initialise CUDA next to torch.")
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not force PaddlePaddle to CPU: %s: %s", type(exc).__name__, exc)


class PaddleLineDetector:
    """PaddleOCR 3.x (CPU): text detection -> merge boxes into lines -> batched line recognition.

    The detection/recognition modules are used directly: the all-in-one `PaddleOCR` pipeline
    was ~15x slower on CPU in local tests (about 50 s vs 3 s per page).
    """

    name = "paddle"

    def __init__(self, lang: str = "en", det_model: str | None = "PP-OCRv5_mobile_det",
                 rec_model: str | None = None, whiten_above: int | None = None) -> None:
        paddleocr = paddleocr_module()  # raises PaddleUnavailable with the real cause
        TextDetection, TextRecognition = paddleocr.TextDetection, paddleocr.TextRecognition  # noqa: N806
        rec_model = rec_model or ("en_PP-OCRv5_mobile_rec" if lang == "en" else "PP-OCRv5_mobile_rec")
        self.whiten_above = whiten_above
        self.det = TextDetection(model_name=det_model or "PP-OCRv5_mobile_det", device="cpu")
        self.rec = TextRecognition(model_name=rec_model, device="cpu")
        log.info("Loaded PaddleOCR modules (det=%s, rec=%s)", det_model, rec_model)

    def detect(self, image: Image.Image) -> list[OcrLine]:
        img = np.array(image.convert("RGB"))
        if self.whiten_above is not None:  # push faint bleed-through to white (see config ocr.whiten_above)
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            gray[gray > self.whiten_above] = 255
            img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        boxes: list[OcrLine] = []
        for res in self.det.predict(img, batch_size=1):
            data = res if "dt_polys" in res else res.json.get("res", {})
            for poly in data.get("dt_polys", []):
                pts = np.asarray(poly).reshape(-1, 2)
                boxes.append(OcrLine(text="", box=BBox(
                    x0=max(0, int(pts[:, 0].min())), y0=max(0, int(pts[:, 1].min())),
                    x1=int(pts[:, 0].max()), y1=int(pts[:, 1].max()))))
        lines = merge_into_lines(boxes)
        if not lines:
            return []
        crops = [img[ln.box.y0 : ln.box.y1 + 1, ln.box.x0 : ln.box.x1 + 1] for ln in lines]
        for ln, res in zip(lines, self.rec.predict(crops, batch_size=16)):
            data = res if "rec_text" in res else res.json.get("res", {})
            ln.text, ln.confidence = str(data.get("rec_text", "")), float(data.get("rec_score", 0.0))
        return lines


def merge_into_lines(boxes: list[OcrLine], tolerance: float = 0.5) -> list[OcrLine]:
    """Group word/phrase boxes that share a text line into one line each.

    A box joins the current line if its vertical centre is within `tolerance` x the typical box
    height of the line's mean centre (comparing to the mean, not the growing extent, stops
    neighbouring lines from chaining together).
    """
    rows: list[list[OcrLine]] = []
    for b in sorted(boxes, key=lambda ln: (ln.box.y0 + ln.box.y1) / 2):
        cy, bh = (b.box.y0 + b.box.y1) / 2, b.box.y1 - b.box.y0
        if rows:
            row = rows[-1]
            row_cy = sum((r.box.y0 + r.box.y1) / 2 for r in row) / len(row)
            row_h = sum(r.box.y1 - r.box.y0 for r in row) / len(row)
            if abs(cy - row_cy) <= tolerance * min(row_h, bh):
                row.append(b)
                continue
        rows.append([b])
    merged = []
    for row in rows:
        row.sort(key=lambda ln: ln.box.x0)
        merged.append(OcrLine(
            text=" ".join(r.text for r in row), confidence=min(r.confidence for r in row),
            box=BBox(x0=min(r.box.x0 for r in row), y0=min(r.box.y0 for r in row),
                     x1=max(r.box.x1 for r in row), y1=max(r.box.y1 for r in row)),
        ))
    return merged


def get_line_detector(settings: Settings) -> LineDetector | None:
    """Pick the line detector from config; MOCK mode uses OpenCV, paddle falls back to OpenCV."""
    if settings.mock_models:
        return CvLineDetector()
    if settings.ocr.backend == "none":
        return None
    try:
        return PaddleLineDetector(settings.ocr.lang, settings.ocr.det_model, settings.ocr.rec_model,
                                  settings.ocr.whiten_above)
    except Exception as exc:  # noqa: BLE001 - any import/runtime failure -> degrade gracefully
        log.warning("PaddleOCR unavailable (%s: %s) - falling back to OpenCV line segmentation",
                    type(exc).__name__, exc)
        return CvLineDetector()


# ------------------------------------------------------------------ matching
def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def _anchor_score(line: OcrLine, qno: int | None, answer: str) -> float:
    """How likely this OCR line is the first line of the given answer (0..1)."""
    if not line.text:
        return 0.0
    if qno is not None and (m := NUMBER_RE.match(line.text)) and int(m.group(1)) == qno:
        return 1.0
    a, b = _norm(line.text), _norm(answer)[: len(_norm(line.text)) + 10]
    if len(a) < 6 or not b:
        return 0.0
    return 0.8 * SequenceMatcher(None, a, b).ratio()


def locate_answers(lines: list[OcrLine], answers: list[tuple[int | None, str]],
                   min_score: float = 0.45) -> list[BBox | None]:
    """Assign a page region to each answer (answers given in reading order).

    Returns one box per answer (None if the page has no detected lines).
    """
    if not answers:
        return []
    lines = sorted(lines, key=lambda ln: ln.box.y0)
    n = len(lines)
    if n == 0:
        return [None] * len(answers)

    # 1) Anchors. Pass A: lines starting with the answer's question number (reliable).
    starts: list[int | None] = [None] * len(answers)
    last = -1
    for i, (qno, _) in enumerate(answers):
        for j in range(last + 1, n):
            m = NUMBER_RE.match(lines[j].text) if lines[j].text and qno is not None else None
            if m and int(m.group(1)) == qno:
                starts[i], last = j, j
                break
    # Pass B: fuzzy text match for the rest, only between the neighbouring number anchors.
    for i, (qno, text) in enumerate(answers):
        if starts[i] is not None:
            continue
        lo = max([s for s in starts[:i] if s is not None], default=-1) + 1
        hi = min([s for s in starts[i + 1:] if s is not None], default=n)
        best_j, best_s = None, min_score
        for j in range(lo, hi):
            s = _anchor_score(lines[j], qno, text)
            if s > best_s:
                best_j, best_s = j, s
        if best_j is not None:
            starts[i] = best_j

    # 1b) No text anchors (OpenCV boxes): answers usually start at the left edge with the
    #     question number while continuation lines are indented. Use that if counts agree.
    if all(s is None for s in starts):
        page_w = max(ln.box.x1 for ln in lines)
        left = float(np.percentile([ln.box.x0 for ln in lines], 10))
        flush = [j for j, ln in enumerate(lines) if ln.box.x0 <= left + 0.03 * page_w]
        if len(flush) == len(answers):
            starts = list(flush)
    if starts[0] is None:
        starts[0] = 0

    # 2) Spread unanchored answers between anchors, proportional to their length.
    weights = [max(1.0, len(t) / CHARS_PER_LINE) for _, t in answers]
    i = 0
    while i < len(answers):
        if starts[i] is None:
            i += 1
            continue
        k = i + 1
        while k < len(answers) and starts[k] is None:
            k += 1
        lo, hi = starts[i], (starts[k] if k < len(answers) else n)
        span = max(hi - lo, k - i)
        est = [math.ceil(w) for w in weights[i:k]]  # estimated lines per answer
        # Enough lines: give each answer its estimate in order (leftovers go to the last one).
        # Too few lines: shrink proportionally.
        scale = 1.0 if sum(est) <= span else span / sum(est)
        acc = 0.0
        for m in range(i + 1, k):
            acc += est[m - 1 - i] * scale
            starts[m] = min(n - 1, lo + int(round(acc)))
        i = k

    # 3) Region = union of lines from this start up to the next answer's start.
    boxes: list[BBox | None] = []
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else n
        e = max(e, s + 1)  # type: ignore[operator]
        group = lines[s:e]  # type: ignore[misc]
        boxes.append(BBox(
            x0=min(ln.box.x0 for ln in group), y0=min(ln.box.y0 for ln in group),
            x1=max(ln.box.x1 for ln in group), y1=max(ln.box.y1 for ln in group),
        ))
    return boxes


# ------------------------------------------------------------- orientation
def get_orientation_fn(settings: Settings):  # noqa: ANN201 - returns OrientationFn | None
    """PaddleOCR page-orientation classifier (PP-LCNet doc_ori: 0/90/180/270) for real mode.

    Returns a function rgb -> clockwise degrees to rotate so the page is upright, or None
    (MOCK mode, disabled in config, or PaddleOCR missing).
    """
    if settings.mock_models or not settings.ocr.orientation_classifier or settings.ocr.backend == "none":
        return None
    try:
        clf = paddleocr_module().DocImgOrientationClassification(model_name="PP-LCNet_x1_0_doc_ori", device="cpu")
    except Exception as exc:  # noqa: BLE001
        log.warning("Orientation classifier unavailable (%s: %s) - relying on EXIF orientation only",
                    type(exc).__name__, exc)
        return None

    def orientation(rgb: np.ndarray) -> int:
        try:
            res = clf.predict(rgb, batch_size=1)
            first = next(iter(res))
            data = first if "label_names" in first else first.json.get("res", {})
            angle = int(str(data["label_names"][0]))
            score = float(data["scores"][0])
        except Exception as exc:  # noqa: BLE001
            log.warning("Orientation classification failed: %s", exc)
            return 0
        if score < 0.8:
            return 0
        # The label is how far the content is rotated CLOCKWISE (verified locally with pages rotated
        # by known amounts), so rotating clockwise by (360 - label) makes it upright.
        return (360 - angle) % 360

    log.info("Loaded PaddleOCR page-orientation classifier")
    return orientation
