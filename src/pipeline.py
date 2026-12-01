"""End-to-end pipeline: sheet file -> SheetReport (+ annotated PNGs + JSON report).

Three grading modes per sheet (`SheetReport.key_mode`):
- custom:  the teacher typed questions / an answer key in the app -> a temporary ChromaDB
           collection for this request, graded with RAG exactly like the built-in exam.
- dataset: the sheet's answers match the built-in exam's numbered keys -> built-in collection.
- open:    no key and the sheet is not the built-in exam -> each answer is graded from the
           question read off the sheet with the model's own knowledge (flagged lower confidence).
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Literal

from src.annotate import annotate_sheet
from src.config import Settings, get_settings
from src.grader import grade_question, grade_without_key, not_attempted, overall_feedback, parse_choice
from src.ocr import get_line_detector, get_orientation_fn
from src.preprocess import prepare_sheet
from src.rag import AnswerKeyStore
from src.reader import read_sheet
from src.schemas import KeyMode, KeySource, QuestionKey, QuestionResult, RetrievedContext, SheetReport, StudentAnswer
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
        mcq_overrides: Optional {question_no: option} applied on top of the built-in key
            (the benchmark uses this to mirror the teacher's marking of Q1).
    """

    def __init__(self, settings: Settings | None = None, mcq_overrides: dict[int, str] | None = None) -> None:
        self.settings = settings or get_settings()
        self.mcq_overrides = mcq_overrides or {}
        log.info("Initialising evaluator (mock=%s, model=%s)", self.settings.mock_models,
                 self.settings.active_profile.model_id)
        self.model = get_model(self.settings)
        self.detector = get_line_detector(self.settings)
        self.orientation_fn = get_orientation_fn(self.settings)
        self.store = AnswerKeyStore(self.settings)
        self.store.ensure_ingested()
        self.keys = self.store.all_keys()
        if not self.keys:
            raise RuntimeError("Answer-key collection is empty. Run: python scripts/ingest.py")

    # ------------------------------------------------------------------ helpers
    def _retrieve(self, store: AnswerKeyStore, qno: int, answer: StudentAnswer | None,
                  builtin: bool) -> RetrievedContext:
        ctx = store.retrieve(qno, answer.text if answer else "")
        if ctx is None:
            raise RuntimeError(f"No answer key found for question {qno}")
        if builtin and ctx.key.qtype == "mcq" and ctx.key.question_no in self.mcq_overrides:
            ctx = ctx.model_copy(update={"key": apply_mcq_override(ctx.key, self.mcq_overrides[ctx.key.question_no])})
        return ctx

    @staticmethod
    def _resolve_unknown_numbers(answers: dict[int, StudentAnswer], store: AnswerKeyStore,
                                 keys: list[QuestionKey]) -> tuple[dict[int, StudentAnswer], list[StudentAnswer]]:
        """Map answers whose number is not in the key set via semantic search.

        Returns (answers keyed by a valid question number, leftover answers that matched nothing).
        """
        valid = {k.question_no for k in keys}
        resolved = {q: a for q, a in answers.items() if q in valid}
        leftovers: list[StudentAnswer] = []
        for q, a in answers.items():
            if q in valid or not a.attempted:
                continue
            ctx = store.retrieve(None, f"{a.question_text} {a.text}".strip())
            if ctx and ctx.key.question_no not in resolved:
                log.info("Answer labelled Q%d mapped to Q%d by semantic search (distance %.3f)",
                         q, ctx.key.question_no, ctx.score or 0)
                resolved[ctx.key.question_no] = a.model_copy(update={"question_no": ctx.key.question_no})
            else:
                leftovers.append(a)
        return resolved, leftovers

    def matches_builtin(self, answers: dict[int, StudentAnswer]) -> bool:
        """Is this sheet the built-in exam? (answers close to the same-numbered built-in keys)

        Short answers are compared with their numbered chunk by embedding distance; a majority must
        match. Sheets with only MCQ letters count as built-in if most answers are letters for Q1-20.
        """
        s = self.settings
        thr = s.rag.match_max_distance.get(self.store.embedder.name, 0.5)
        by_no = {k.question_no: k for k in self.keys}
        checkable = [(q, f"{a.question_text} {a.text}".strip()) for q, a in answers.items()
                     if q in by_no and by_no[q].qtype == "short" and len(a.text) >= 15]
        if checkable:
            dists = [self.store.distance(q, text) for q, text in checkable]
            matched = sum(d is not None and d <= thr for d in dists)
            ok = matched >= max(1, math.ceil(0.5 * len(checkable)))
            log.info("Built-in exam check: %d/%d short answers match (threshold %.2f) -> %s",
                     matched, len(checkable), thr, "built-in" if ok else "not built-in")
            return ok
        letters = [a for q, a in answers.items()
                   if 1 <= q <= s.dataset.mcq_count and len(a.text.strip()) <= 3 and parse_choice(a.text)]
        ok = len(letters) >= 5 and len(letters) >= 0.6 * max(len(answers), 1)
        log.info("Built-in exam check (MCQ only): %d letter answers -> %s", len(letters), ok)
        return ok

    # --------------------------------------------------------------------- main
    def evaluate(self, path: str | Path, sheet_name: str | None = None, out_dir: str | Path | None = None, *,
                 custom_keys: list[QuestionKey] | None = None, default_max_marks: float | None = None,
                 mode: Literal["auto", "dataset"] = "auto") -> SheetReport:
        """Run the full pipeline on one answer sheet (PDF or image).

        Args:
            custom_keys: Teacher-supplied questions/answer key (graded via a temporary collection).
            default_max_marks: Max marks for answers graded without a key (no custom key given).
            mode: "auto" detects whether the sheet is the built-in exam; "dataset" forces it (benchmark).

        Returns:
            The `SheetReport`; annotated PNGs and `<sheet>_report.json` are written to `out_dir`.
        """
        s = self.settings
        path = Path(path)
        sheet = sheet_name or path.stem
        out = Path(out_dir) if out_dir else s.resolve(s.paths.results_dir) / "outputs" / sheet
        t0 = time.perf_counter()

        pages = prepare_sheet(path, s.preprocess, s.pdf.max_side, orientation_fn=self.orientation_fn)
        temp = AnswerKeyStore.temporary(s, custom_keys, embedder=self.store.embedder) if custom_keys else None
        store = temp or self.store
        try:
            keys = store.all_keys()
            answers = read_sheet(pages, self.model, self.detector, s, sheet_name=sheet,
                                 keys={k.question_no: k.answer_key for k in keys},
                                 custom=temp is not None, source=str(path))
            if not answers:
                raise ValueError("No handwritten answers could be read from this file. "
                                 "Check that the photo/scan is sharp and shows the answers.")
            key_mode: KeyMode = ("custom" if temp else
                                 "dataset" if mode == "dataset" or self.matches_builtin(answers) else "open")
            results = self._grade(key_mode, answers, keys, store, default_max_marks)
        finally:
            if temp:
                temp.close()

        overall = overall_feedback(self.model, results, s)
        images = annotate_sheet(pages, results, out, sheet)
        report = SheetReport(
            sheet_name=sheet, model_id=s.active_profile.model_id, key_mode=key_mode, questions=results,
            total_awarded=sum(r.marks_awarded for r in results), total_max=sum(r.max_marks for r in results),
            overall_summary=overall.overall_summary, overall_comment=overall.overall_comment,
            annotated_images=[str(p) for p in images], seconds=round(time.perf_counter() - t0, 2),
        )
        (out / f"{sheet}_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
        log.info("%s [%s]: %.1f/%.0f in %.1fs", sheet, key_mode, report.total_awarded, report.total_max, report.seconds)
        return report

    def _grade(self, key_mode: KeyMode, answers: dict[int, StudentAnswer], keys: list[QuestionKey],
               store: AnswerKeyStore, default_max_marks: float | None) -> list[QuestionResult]:
        s = self.settings
        if key_mode == "open":
            log.warning("No answer key for this sheet - grading %d answer(s) with the model's own knowledge "
                        "(lower confidence)", len(answers))
            return [grade_without_key(self.model, a, s, max_marks=default_max_marks) for a in answers.values()]

        source: KeySource = "custom" if key_mode == "custom" else "dataset"
        resolved, leftovers = self._resolve_unknown_numbers(answers, store, keys)
        results: list[QuestionResult] = []
        for key in keys:
            answer = resolved.get(key.question_no)
            if answer is None or not answer.attempted:
                r = not_attempted(key, answer)
                r.key_source = source
            elif not key.answer_key:  # teacher typed the question but no model answer
                r = grade_without_key(self.model, answer, s, question=key.question, max_marks=key.max_marks)
            else:
                r = grade_question(self.model, self._retrieve(store, key.question_no, answer, source == "dataset"),
                                   answer, s, key_source=source)
            results.append(r)
        if key_mode == "custom":  # answers on the sheet that are not in the teacher's key
            for a in leftovers:
                results.append(grade_without_key(self.model, a, s, max_marks=default_max_marks))
        elif leftovers:
            log.warning("Ignored %d answer(s) that match no built-in question", len(leftovers))
        return sorted(results, key=lambda r: r.question_no)
