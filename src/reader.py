"""Reading stage: VLM transcription + OCR line boxes -> one `StudentAnswer` per question."""

from __future__ import annotations

import logging

from src.config import Settings
from src.ocr import LineDetector, locate_answers
from src.preprocess import PreparedPage
from src.schemas import StudentAnswer
from src.vlm import VisionLanguageModel, transcribe_page

log = logging.getLogger(__name__)


def read_sheet(pages: list[PreparedPage], model: VisionLanguageModel, detector: LineDetector | None,
               settings: Settings, sheet_name: str = "", keys: dict[int, str] | None = None) -> dict[int, StudentAnswer]:
    """Transcribe every non-blank page and merge answers per question number.

    - Text without a question number at the top of a page continues the previous answer.
    - A question answered in two places has its parts joined (first location is kept).
    """
    answers: dict[int, StudentAnswer] = {}
    last_q: int | None = None
    for page in pages:
        if page.is_blank:
            log.info("Page %d looks blank (ink ratio %.4f) - skipped", page.index, page.ink_ratio)
            continue
        transcription = transcribe_page(model, page.enhanced, settings, sheet=sheet_name, page=page.index, keys=keys)
        lines = detector.detect(page.enhanced) if detector else []
        boxes = locate_answers(lines, [(a.question_no, a.answer) for a in transcription.answers])
        for item, box in zip(transcription.answers, boxes):
            q = item.question_no
            if q is None:
                if last_q is not None and item.answer:
                    answers[last_q].text = f"{answers[last_q].text} {item.answer}".strip()
                continue
            if q in answers:
                if item.answer:
                    answers[q].text = f"{answers[q].text} {item.answer}".strip()
                    if answers[q].box is None:
                        answers[q].page, answers[q].box = page.index, box
            else:
                answers[q] = StudentAnswer(question_no=q, text=item.answer, page=page.index, box=box)
            last_q = q
    log.info("Read %d answer(s) from %s", len(answers), sheet_name or "sheet")
    return dict(sorted(answers.items()))
