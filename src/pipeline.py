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
from typing import Any, Literal

from src.annotate import annotate_sheet
from src.config import Settings, get_settings
from src.grader import (GradeItem, grade_batch, grade_question, grade_without_key, not_attempted, overall_feedback,
                        parse_choice)
from src.mcq import combine, ocr_mcq_letters, page_letters
from src.ocr import get_line_detector, get_orientation_fn
from src.preprocess import PreparedPage, prepare_sheet
from src.rag import AnswerKeyStore
from src.reader import SheetReading, read_sheet
from src.schemas import KeyMode, KeySource, QuestionKey, QuestionResult, RetrievedContext, SheetReport, StudentAnswer
from src.vlm import get_model, is_cuda_fatal

log = logging.getLogger(__name__)

SheetInput = str | Path | list[str] | list[Path]


def as_paths(path: SheetInput) -> list[Path]:
    """One file or several files (e.g. one photo per page) -> list of paths, in the given order."""
    paths = [Path(p) for p in (path if isinstance(path, (list, tuple)) else [path])]
    if not paths:
        raise ValueError("No answer sheet file given.")
    return paths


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
        # Load PaddleOCR BEFORE torch/transformers: both ship native libraries (protobuf, OpenMP,
        # libstdc++) and importing torch first is a known cause of Paddle import failures.
        self.detector = get_line_detector(self.settings)
        self.orientation_fn = get_orientation_fn(self.settings)
        self.model = get_model(self.settings)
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

    # -------------------------------------------------------------------- MCQ
    def _read_mcq(self, reading: SheetReading, keys: list[QuestionKey], trace: dict[str, Any] | None) -> None:
        """Re-read MCQ answers with the dedicated readers and vote (updates `reading.answers`)."""
        s = self.settings
        numbers = [k.question_no for k in keys if k.qtype == "mcq"]
        if not numbers or not s.mcq.enabled:
            return
        answers = reading.answers
        sources: dict[str, dict[int, str]] = {"ocr": {}, "page": page_letters(answers, numbers)}
        for idx, lines in reading.lines.items():
            for q, letter in ocr_mcq_letters(lines, numbers).items():
                sources["ocr"].setdefault(q, letter)
        used = {name: sources[name] for name in s.mcq.sources if name in sources}
        final = combine(used, numbers, priority=tuple(s.mcq.sources), strategy=s.mcq.strategy)
        for q, letter in final.items():
            if q in answers:
                answers[q].text = letter
            else:  # found by the OCR reader only
                answers[q] = StudentAnswer(question_no=q, text=letter)
        reading.answers = dict(sorted(answers.items()))
        log.info("MCQ letters: ocr %d, page %d -> final %d (of %d)", len(sources["ocr"]), len(sources["page"]),
                 len(final), len(numbers))
        if trace is not None:
            trace["mcq"] = {"numbers": numbers, **{k: {str(q): v for q, v in src.items()} for k, src in sources.items()},
                            "final": {str(q): v for q, v in final.items()}}

    def read(self, path: SheetInput, sheet_name: str | None = None, *, custom_keys: list[QuestionKey] | None = None,
             trace: dict[str, Any] | None = None) -> tuple[list[PreparedPage], SheetReading, list[QuestionKey]]:
        """Reading stage only (preprocess + transcription + OCR + MCQ vote). Used by `evaluate` and
        by `benchmark.py --mcq-only`. `path` may be one file or several files (the pages of one sheet)."""
        s = self.settings
        paths = as_paths(path)
        sheet = sheet_name or paths[0].stem
        pages = prepare_sheet(paths, s.preprocess, s.pdf.max_side, orientation_fn=self.orientation_fn)
        keys = custom_keys or self.keys
        reading = read_sheet(pages, self.model, self.detector, s, sheet_name=sheet,
                             keys={k.question_no: k.answer_key for k in keys}, custom=bool(custom_keys),
                             source=str(paths[0]), trace=trace)
        self._read_mcq(reading, keys, trace)
        return pages, reading, keys

    # --------------------------------------------------------------------- main
    def evaluate(self, path: SheetInput, sheet_name: str | None = None, out_dir: str | Path | None = None, *,
                 custom_keys: list[QuestionKey] | None = None, default_max_marks: float | None = None,
                 mode: Literal["auto", "dataset", "context"] = "auto",
                 trace: dict[str, Any] | None = None) -> SheetReport:
        """Run the full pipeline on one answer sheet (PDF or image).

        Args:
            custom_keys: Teacher-supplied questions/answer key (graded via a temporary collection).
            default_max_marks: Max marks for answers graded without a key (no custom key given).
            mode: "context" (the app): grade against the teacher's context only - custom keys, or no key
                (lower confidence); the built-in exam is never used. "dataset": force the built-in demo exam
                (benchmark, demo button). "auto": built-in exam if the answers match it, else no key.
            trace: Optional dict filled with debug details (raw model outputs, per-source MCQ letters).

        Returns:
            The `SheetReport`; annotated PNGs and `<sheet>_report.json` are written to `out_dir`.
        """
        s = self.settings
        paths = as_paths(path)
        sheet = sheet_name or paths[0].stem
        out = Path(out_dir) if out_dir else s.resolve(s.paths.results_dir) / "outputs" / sheet
        t0 = time.perf_counter()
        grading_trace: list[dict[str, Any]] | None = [] if trace is not None else None

        temp = AnswerKeyStore.temporary(s, custom_keys, embedder=self.store.embedder) if custom_keys else None
        store = temp or self.store
        try:
            keys = store.all_keys()
            pages, reading, _ = self.read(paths, sheet, custom_keys=keys if temp else None, trace=trace)
            answers = reading.answers
            if not answers:
                raise ValueError("No handwritten answers could be read from this file. "
                                 "Check that the photo/scan is sharp and shows the answers.")
            if temp:
                key_mode: KeyMode = "custom"
            elif mode == "dataset" or (mode == "auto" and self.matches_builtin(answers)):
                key_mode = "dataset"
            else:
                key_mode = "open"
            t_read = time.perf_counter() - t0
            results = self._grade(key_mode, answers, keys, store, default_max_marks, grading_trace)
            t_grade = time.perf_counter() - t0 - t_read
        finally:
            if temp:
                temp.close()

        t1 = time.perf_counter()
        overall = overall_feedback(self.model, results, s, trace=grading_trace)
        t_overall = time.perf_counter() - t1
        t1 = time.perf_counter()
        images = annotate_sheet(pages, results, out, sheet)
        t_annotate = time.perf_counter() - t1
        stages = {"reading": round(t_read, 1), "grading": round(t_grade, 1), "overall": round(t_overall, 1),
                  "annotate": round(t_annotate, 1)}
        report = SheetReport(
            sheet_name=sheet, model_id=s.active_profile.model_id, key_mode=key_mode, questions=results,
            total_awarded=sum(r.marks_awarded for r in results if not r.needs_review),
            total_max=sum(r.max_marks for r in results), pending_review=sum(r.needs_review for r in results),
            overall_summary=overall.overall_summary, overall_comment=overall.overall_comment,
            annotated_images=[str(p) for p in images], seconds=round(time.perf_counter() - t0, 2),
            stage_seconds=stages,
            warnings=[f"Page {i + 1} could not be read ({err}); its answers are missing." if i >= 0 else err
                      for i, err in sorted(reading.failed_pages.items())]
                     + [f"Q{r.question_no} not graded automatically - please review." for r in results if r.needs_review],
        )
        (out / f"{sheet}_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
        review = sum(r.needs_review for r in results)
        log.info("%s [%s]: %s in %.1fs (%s)%s", sheet, key_mode, report.score_text, report.seconds,
                 ", ".join(f"{k} {v:.1f}s" for k, v in stages.items()),
                 f" - {review} question(s) NEED REVIEW" if review else "")
        if trace is not None:
            trace["grading"] = grading_trace
            trace["seconds"] = {**stages, "total": report.seconds}
        return report

    def _grade(self, key_mode: KeyMode, answers: dict[int, StudentAnswer], keys: list[QuestionKey],
               store: AnswerKeyStore, default_max_marks: float | None,
               trace: list[dict[str, Any]] | None = None) -> list[QuestionResult]:
        s = self.settings
        if key_mode == "open":
            log.warning("No answer key for this sheet - grading %d answer(s) with the model's own knowledge "
                        "(lower confidence)", len(answers))
            items = [GradeItem(answer=a, key=None, question=a.question_text,
                               max_marks=default_max_marks or a.printed_max_marks or s.fallback.default_max_marks)
                     for a in answers.values() if a.attempted]
            graded = grade_batch(self.model, items, s, trace)
            return [graded.get(a.question_no) or grade_without_key(self.model, a, s, max_marks=default_max_marks)
                    for a in answers.values()]

        source: KeySource = "custom" if key_mode == "custom" else "dataset"
        resolved, leftovers = self._resolve_unknown_numbers(answers, store, keys)
        fixed: dict[int, QuestionResult] = {}
        items: list[GradeItem] = []
        for key in keys:
            answer = resolved.get(key.question_no)
            if answer is None or not answer.attempted:
                r = not_attempted(key, answer)
                r.key_source = source
                fixed[key.question_no] = r
            elif key.qtype == "mcq" and key.answer_key:
                fixed[key.question_no] = grade_question(
                    self.model, self._retrieve(store, key.question_no, answer, source == "dataset"), answer, s,
                    key_source=source)
            elif not key.answer_key:  # teacher typed the question but no model answer
                items.append(GradeItem(answer=answer, key=None, question=key.question, max_marks=key.max_marks))
            else:
                ctx = self._retrieve(store, key.question_no, answer, source == "dataset")
                items.append(GradeItem(answer=answer, key=ctx.key, question=ctx.key.question,
                                       max_marks=ctx.key.max_marks, key_source=source,
                                       retrieval_method=ctx.method, ctx=ctx))
        if key_mode == "custom":  # answers on the sheet that are not in the teacher's key
            items += [GradeItem(answer=a, key=None, question=a.question_text,
                                max_marks=default_max_marks or a.printed_max_marks or s.fallback.default_max_marks)
                      for a in leftovers]
        elif leftovers:
            log.warning("Ignored %d answer(s) that match no built-in question", len(leftovers))
        graded = grade_batch(self.model, items, s, trace)
        for it in items:  # grade_batch returns every item; this is a safety net, never a silent gap
            fixed[it.answer.question_no] = graded.get(it.answer.question_no) or grade_without_key(
                self.model, it.answer, s, question=it.question, max_marks=it.max_marks)
        return sorted(fixed.values(), key=lambda r: r.question_no)
