"""End-to-end pipeline: sheet file -> SheetReport (+ annotated PNGs + JSON report)."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from src.annotate import annotate_sheet
from src.config import Settings, get_settings
from src.grader import grade_question, not_attempted, overall_feedback
from src.ocr import get_line_detector
from src.preprocess import prepare_sheet
from src.rag import AnswerKeyStore
from src.reader import read_sheet
from src.schemas import QuestionKey, QuestionResult, RetrievedContext, SheetReport, StudentAnswer
from src.vlm import get_model

log = logging.getLogger(__name__)


def apply_mcq_override(key: QuestionKey, option: str) -> QuestionKey:
    """Return a copy of an MCQ key with a different correct option."""
    option = option.upper()
    text = key.options.get(option, "")
    return key.model_copy(update={
        "answer_key": option + (f" ({text})" if text else ""),
        "rubric": f"Award {key.max_marks:g} mark only if the chosen option is {option}; otherwise 0.",
    })


class Evaluator:
    """Loads models once and evaluates answer sheets.

    Args:
        settings: Settings (defaults to config.yaml + env).
        mcq_overrides: Optional {question_no: option} applied on top of the retrieved key
            (the benchmark uses this to mirror the teacher's marking of Q1).
    """

    def __init__(self, settings: Settings | None = None, mcq_overrides: dict[int, str] | None = None) -> None:
        self.settings = settings or get_settings()
        self.mcq_overrides = mcq_overrides or {}
        log.info("Initialising evaluator (mock=%s, model=%s)", self.settings.mock_models,
                 self.settings.active_profile.model_id)
        self.model = get_model(self.settings)
        self.detector = get_line_detector(self.settings)
        self.store = AnswerKeyStore(self.settings)
        self.store.ensure_ingested()
        self.keys = self.store.all_keys()
        if not self.keys:
            raise RuntimeError("Answer-key collection is empty. Run: python scripts/ingest.py")

    # ------------------------------------------------------------------ helpers
    def _retrieve(self, qno: int, answer: StudentAnswer | None) -> RetrievedContext:
        ctx = self.store.retrieve(qno, answer.text if answer else "")
        if ctx is None:
            raise RuntimeError(f"No answer key found for question {qno}")
        if ctx.key.qtype == "mcq" and ctx.key.question_no in self.mcq_overrides:
            ctx = ctx.model_copy(update={"key": apply_mcq_override(ctx.key, self.mcq_overrides[ctx.key.question_no])})
        return ctx

    def _resolve_unknown_numbers(self, answers: dict[int, StudentAnswer]) -> dict[int, StudentAnswer]:
        """Map answers with an invalid question number to a question via semantic search."""
        valid = {k.question_no for k in self.keys}
        resolved = {q: a for q, a in answers.items() if q in valid}
        for q, a in answers.items():
            if q in valid or not a.attempted:
                continue
            ctx = self.store.retrieve(None, a.text)
            if ctx and ctx.key.question_no not in resolved:
                log.info("Answer labelled Q%d mapped to Q%d by semantic search (distance %.3f)",
                         q, ctx.key.question_no, ctx.score or 0)
                resolved[ctx.key.question_no] = a.model_copy(update={"question_no": ctx.key.question_no})
            else:
                log.warning("Answer labelled Q%d could not be matched to a question - ignored", q)
        return resolved

    # --------------------------------------------------------------------- main
    def evaluate(self, path: str | Path, sheet_name: str | None = None, out_dir: str | Path | None = None) -> SheetReport:
        """Run the full pipeline on one answer sheet (PDF or image).

        Returns:
            The `SheetReport`; annotated PNGs and `<sheet>_report.json` are written to `out_dir`.
        """
        s = self.settings
        path = Path(path)
        sheet = sheet_name or path.stem
        out = Path(out_dir) if out_dir else s.resolve(s.paths.results_dir) / "outputs" / sheet
        t0 = time.perf_counter()

        pages = prepare_sheet(path, s.preprocess, s.pdf.max_side)
        answers = read_sheet(pages, self.model, self.detector, s, sheet_name=sheet,
                             keys={k.question_no: k.answer_key for k in self.keys})
        answers = self._resolve_unknown_numbers(answers)

        results: list[QuestionResult] = []
        for key in self.keys:
            answer = answers.get(key.question_no)
            if answer is None or not answer.attempted:
                results.append(not_attempted(key, answer))
                continue
            results.append(grade_question(self.model, self._retrieve(key.question_no, answer), answer, s))
        overall = overall_feedback(self.model, results, s)
        images = annotate_sheet(pages, results, out, sheet)

        report = SheetReport(
            sheet_name=sheet, model_id=s.active_profile.model_id, questions=results,
            total_awarded=sum(r.marks_awarded for r in results), total_max=sum(r.max_marks for r in results),
            overall_summary=overall.overall_summary, overall_comment=overall.overall_comment,
            annotated_images=[str(p) for p in images], seconds=round(time.perf_counter() - t0, 2),
        )
        (out / f"{sheet}_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
        log.info("%s: %.1f/%.0f in %.1fs", sheet, report.total_awarded, report.total_max, report.seconds)
        return report
