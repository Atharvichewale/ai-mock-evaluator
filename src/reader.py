"""Reading stage: VLM transcription + OCR line boxes -> one `StudentAnswer` per question."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from src.config import Settings
from src.ocr import LineDetector, locate_answers
from src.preprocess import PreparedPage
from src.schemas import OcrLine, PageTranscription, StudentAnswer
from src.vlm import CudaFatalError, VisionLanguageModel, is_cuda_fatal, transcribe_page

log = logging.getLogger(__name__)


@dataclass
class SheetReading:
    """Everything the reading stage found (answers + per-page OCR lines for the MCQ step)."""

    answers: dict[int, StudentAnswer]
    lines: dict[int, list[OcrLine]] = field(default_factory=dict)            # page index -> OCR lines
    transcriptions: dict[int, PageTranscription] = field(default_factory=dict)
    failed_pages: dict[int, str] = field(default_factory=dict)              # page index -> error


def read_sheet(pages: list[PreparedPage], model: VisionLanguageModel, detector: LineDetector | None,
               settings: Settings, sheet_name: str = "", keys: dict[int, str] | None = None,
               custom: bool = False, source: str | None = None,
               trace: dict[str, Any] | None = None) -> SheetReading:
    """Transcribe every non-blank page and merge answers per question number.

    Pages are transcribed in parallel (one per GPU replica) while PaddleOCR runs on the CPU.
    - Unnumbered text at the top of a page continues the previous page's last answer.
    - Unnumbered text with nothing before it (e.g. a photo of a single answer) becomes the next
      free question number (usually 1).
    - A question answered in two places has its parts joined (first location is kept).
    """
    live = [p for p in pages if not p.is_blank]
    for p in pages:
        if p.is_blank:
            log.info("Page %d looks blank (ink ratio %.4f) - skipped", p.index, p.ink_ratio)
    page_traces: dict[int, list[dict[str, Any]]] = {p.index: [] for p in live}

    failed: dict[int, str] = {}

    def transcribe(p: PreparedPage) -> PageTranscription:
        # One bad page (e.g. CUDA OOM even after the lower-resolution retry) must not sink the sheet.
        try:
            return transcribe_page(model, p.enhanced, settings, sheet=sheet_name, page=p.index, keys=keys,
                                   custom=custom, source=source, trace=page_traces[p.index])
        except Exception as exc:  # noqa: BLE001
            if is_cuda_fatal(exc):  # dead CUDA context: stop the sheet now, do not try the other pages
                if isinstance(exc, CudaFatalError):
                    raise
                raise CudaFatalError(str(exc)) from exc
            failed[p.index] = f"{type(exc).__name__}: {str(exc)[:300]}"
            log.error("Page %d of %s could not be read: %s", p.index + 1, sheet_name or "sheet", failed[p.index])
            return PageTranscription(answers=[])

    def ocr(p: PreparedPage) -> list[OcrLine]:
        try:
            return detector.detect(p.enhanced) if detector else []
        except Exception as exc:  # noqa: BLE001 - OCR only positions the marks; keep going
            log.warning("OCR failed on page %d (%s: %s) - marks will be placed approximately",
                        p.index + 1, type(exc).__name__, exc)
            return []

    lines: dict[int, list[OcrLine]] = {}
    transcriptions: dict[int, PageTranscription] = {}
    if getattr(model, "parallelism", 1) <= 1:
        # Default (stable): one page after another, everything in this thread.
        for p in live:
            transcriptions[p.index] = transcribe(p)
            lines[p.index] = ocr(p)
    else:
        # model.parallel: true -> pages on the GPU replicas in threads; OCR (CPU) meanwhile in this thread.
        with ThreadPoolExecutor(max_workers=getattr(model, "parallelism", 1)) as pool:
            futures = {p.index: pool.submit(transcribe, p) for p in live}
            for p in live:
                lines[p.index] = ocr(p)
            transcriptions = {i: f.result() for i, f in futures.items()}

    answers: dict[int, StudentAnswer] = {}
    last_q: int | None = None
    for page in live:
        transcription = transcriptions[page.index]
        boxes = locate_answers(lines[page.index], [(a.question_no, a.answer) for a in transcription.answers])
        for item, box in zip(transcription.answers, boxes):
            q = item.question_no
            if q is None:
                if last_q is not None:
                    if item.answer:
                        answers[last_q].text = f"{answers[last_q].text} {item.answer}".strip()
                    continue
                q = 1
                while q in answers:
                    q += 1
            if q in answers:
                existing = answers[q]
                if item.answer:
                    existing.text = f"{existing.text} {item.answer}".strip()
                    if existing.box is None:
                        existing.page, existing.box = page.index, box
                existing.question_text = existing.question_text or item.question_text
                existing.printed_max_marks = existing.printed_max_marks or item.max_marks
            else:
                answers[q] = StudentAnswer(question_no=q, text=item.answer, question_text=item.question_text,
                                           printed_max_marks=item.max_marks, page=page.index, box=box)
            last_q = q

    if trace is not None:
        trace["pages"] = [{
            "page": p.index, "blank": p.is_blank, "ink_ratio": round(p.ink_ratio, 4),
            "warped": p.warped, "rotated": p.rotated, "shadow_removed": p.shadow_removed,
            "transcription": [a.model_dump() for a in transcriptions[p.index].answers] if p.index in transcriptions else [],
            "ocr_lines": [ln.text for ln in lines.get(p.index, [])],
            "raw": page_traces.get(p.index, []), "error": failed.get(p.index),
        } for p in pages]
    log.info("Read %d answer(s) from %s", len(answers), sheet_name or "sheet")
    return SheetReading(answers=dict(sorted(answers.items())), lines=lines, transcriptions=transcriptions,
                        failed_pages=failed)
