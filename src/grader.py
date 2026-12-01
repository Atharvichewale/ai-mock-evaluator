"""Grading: deterministic MCQ scoring + LLM grading of short answers from retrieved context.

Short answers of a sheet are graded in BATCHES (one model call per `grade_batch_size` answers,
batches in parallel on the GPU replicas). Answers missing from a batch reply are re-graded one
by one; if that also fails they are flagged `needs_review` - never silently dropped.
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from src.config import Settings
from src.mcq import choice_from_text
from src.schemas import (NO_KEY_LABEL, BatchGradeOutput, GradeOutput, KeySource, Mistake, OverallOutput,
                         QuestionKey, QuestionResult, RetrievedContext, StudentAnswer)
from src.vlm import InvalidModelOutput, VisionLanguageModel, generate_json, load_prompt

log = logging.getLogger(__name__)

ANS_PREFIX_RE = re.compile(r"^\s*(ans(wer)?|option|opt|choice)\s*[:.\-]?\s*", re.IGNORECASE)


def parse_choice(text: str) -> str | None:
    """Chosen option letter of an MCQ answer: 'B', 'b)', 'Ans: C', 'D, All of the mentioned',
    'B,8. C' (crossed-out B -> C). Shares the rule used by the MCQ readers (src/mcq.py)."""
    return choice_from_text(ANS_PREFIX_RE.sub("", text.strip()))


def _base(key: QuestionKey, answer: StudentAnswer | None) -> dict:
    return {
        "question_no": key.question_no, "qtype": key.qtype, "question": key.question,
        "student_answer": answer.text if answer else "", "max_marks": key.max_marks,
        "page": answer.page if answer else None, "box": answer.box if answer else None,
    }


def not_attempted(key: QuestionKey, answer: StudentAnswer | None = None) -> QuestionResult:
    """Result for a blank / missing answer (no model call needed)."""
    return QuestionResult(
        **_base(key, answer), status="wrong", marks_awarded=0.0,
        summary="Not attempted.",
        teacher_comment="You left this question blank. Always attempt every question; partial answers can earn marks.",
        mistakes=[Mistake(mistake="No answer given",
                          correction=f"Expected: {key.answer_key}" if key.answer_key else "Attempt this question.")],
    )


def grade_mcq(key: QuestionKey, answer: StudentAnswer | None) -> QuestionResult:
    """Exact-match grading of a multiple-choice answer against the retrieved key."""
    if answer is None or not answer.attempted:
        return not_attempted(key, answer)
    correct = key.answer_key.split()[0].strip("().").upper()
    chosen = parse_choice(answer.text)
    if chosen == correct:
        return QuestionResult(**_base(key, answer), status="correct", marks_awarded=key.max_marks,
                              summary=f"Correct: chose {chosen}.", teacher_comment="Well done.",
                              retrieval_method="filter")
    chosen_txt = f"{chosen} ({key.options.get(chosen, '?')})" if chosen else f"'{answer.text}' (unreadable option)"
    return QuestionResult(
        **_base(key, answer), status="wrong", marks_awarded=0.0,
        summary=f"Incorrect: chose {chosen_txt}; the correct answer is {key.answer_key}.",
        teacher_comment="Revise this concept and re-read all options carefully before answering.",
        mistakes=[Mistake(mistake=f"Chose {chosen_txt}", correction=f"Correct answer: {key.answer_key}")],
        retrieval_method="filter",
    )


def grade_short(model: VisionLanguageModel, ctx: RetrievedContext, answer: StudentAnswer | None,
                settings: Settings, trace: list[dict[str, Any]] | None = None) -> QuestionResult:
    """Grade a short answer with the LLM using ONLY the retrieved key + rubric."""
    key = ctx.key
    if answer is None or not answer.attempted:
        return not_attempted(key, answer)
    prompt = load_prompt(settings, "grade").format(
        question_no=key.question_no, question=key.question, answer_key=key.answer_key, rubric=key.rubric,
        max_marks=f"{key.max_marks:g}", student_answer=answer.text.replace('"""', "'''"),
    )
    try:
        out = generate_json(
            model, prompt, GradeOutput,
            max_new_tokens=settings.generation.grade_max_new_tokens,
            retries=settings.generation.max_retries,
            validate=lambda g: g.normalise(key.max_marks),
            meta={"task": "grade", "answer": answer.text, "key": key.answer_key, "max_marks": key.max_marks},
            trace=trace,
        )
    except InvalidModelOutput as exc:
        log.error("Q%d could not be graded automatically: %s", key.question_no, exc)
        return QuestionResult(
            **_base(key, answer), status="wrong", marks_awarded=0.0, needs_review=True,
            summary="NOT GRADED: the model output could not be parsed - please grade manually.",
            teacher_comment="This answer needs a manual review by the teacher.",
            retrieval_method=ctx.method,
        )
    return QuestionResult(**_base(key, answer), status=out.status, marks_awarded=out.marks_awarded,
                          summary=out.summary, teacher_comment=out.teacher_comment, mistakes=out.mistakes,
                          retrieval_method=ctx.method)


def grade_question(model: VisionLanguageModel, ctx: RetrievedContext, answer: StudentAnswer | None,
                   settings: Settings, key_source: KeySource = "dataset") -> QuestionResult:
    """Dispatch to MCQ or short-answer grading against a retrieved key."""
    if ctx.key.qtype == "mcq":
        result = grade_mcq(ctx.key, answer)
        result.retrieval_method = ctx.method
    else:
        result = grade_short(model, ctx, answer, settings)
    result.key_source = key_source
    return result


def grade_without_key(model: VisionLanguageModel, answer: StudentAnswer, settings: Settings, *,
                      question: str = "", max_marks: float | None = None,
                      trace: list[dict[str, Any]] | None = None) -> QuestionResult:
    """Fallback: no answer key and the question is not in ChromaDB.

    The question text comes from the sheet (read by the VLM) or from the teacher's typed question;
    the LLM grades with its own knowledge. The result is flagged as lower confidence.
    """
    question = (question or answer.question_text).strip()
    marks = max_marks or answer.printed_max_marks or settings.fallback.default_max_marks
    base = {"question_no": answer.question_no, "qtype": "short", "question": question or "(question not visible)",
            "student_answer": answer.text, "max_marks": marks, "page": answer.page, "box": answer.box,
            "key_source": "model_knowledge", "low_confidence": True, "retrieval_method": "none"}
    if not answer.attempted:
        return QuestionResult(**base, status="wrong", marks_awarded=0.0, summary="Not attempted.",
                              teacher_comment="You left this question blank.")
    if not question or not settings.fallback.enabled:
        why = "the question is not visible on the sheet" if not question else "fallback grading is disabled"
        return QuestionResult(**base, status="wrong", marks_awarded=0.0, needs_review=True,
                              summary=f"Could not be graded: no answer key and {why}.",
                              teacher_comment="Please add the question and answer key, or review manually.")
    prompt = load_prompt(settings, "grade_no_key").format(
        question=question, max_marks=f"{marks:g}", student_answer=answer.text.replace('"""', "'''"))
    try:
        out = generate_json(
            model, prompt, GradeOutput, max_new_tokens=settings.generation.grade_max_new_tokens,
            retries=settings.generation.max_retries, validate=lambda g: g.normalise(marks),
            meta={"task": "grade", "no_key": True, "answer": answer.text, "max_marks": marks}, trace=trace,
        )
    except InvalidModelOutput as exc:
        log.error("Q%d (no key) could not be graded: %s", answer.question_no, exc)
        return QuestionResult(**base, status="wrong", marks_awarded=0.0, needs_review=True,
                              summary="NOT GRADED: the model output could not be parsed - please grade manually.",
                              teacher_comment="This answer needs a manual review by the teacher.")
    return QuestionResult(**base, status=out.status, marks_awarded=out.marks_awarded,
                          summary=f"{out.summary} ({NO_KEY_LABEL}.)", teacher_comment=out.teacher_comment,
                          mistakes=out.mistakes)


@dataclass
class GradeItem:
    """One short answer to grade. `key` None = no answer key (graded from model knowledge)."""

    answer: StudentAnswer
    key: QuestionKey | None
    question: str
    max_marks: float
    key_source: KeySource = "dataset"
    retrieval_method: str | None = None
    ctx: RetrievedContext | None = None


def _items_block(items: list[GradeItem]) -> str:
    parts = []
    for it in items:
        lines = [f"### Item: question_no {it.answer.question_no}", f"Question: {it.question or '(not visible)'}"]
        if it.key and it.key.answer_key:
            lines += [f"Answer key: {it.key.answer_key}", f"Rubric: {it.key.rubric}"]
        else:
            lines.append("Answer key: (none)")
        lines += [f"Max marks: {it.max_marks:g}", f'Student answer: """{it.answer.text.replace(chr(34) * 3, "")}"""']
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _result_from(it: GradeItem, out: GradeOutput) -> QuestionResult:
    no_key = not (it.key and it.key.answer_key)
    out = out.normalise(it.max_marks)
    return QuestionResult(
        question_no=it.answer.question_no, qtype="short", question=it.question or "(question not visible)",
        student_answer=it.answer.text, max_marks=it.max_marks, page=it.answer.page, box=it.answer.box,
        status=out.status or "wrong", marks_awarded=out.marks_awarded,
        summary=f"{out.summary} ({NO_KEY_LABEL}.)" if no_key else out.summary,
        teacher_comment=out.teacher_comment, mistakes=out.mistakes,
        key_source="model_knowledge" if no_key else it.key_source, low_confidence=no_key,
        retrieval_method="none" if no_key else it.retrieval_method,
    )


def _not_graded(it: GradeItem, reason: str) -> QuestionResult:
    return QuestionResult(
        question_no=it.answer.question_no, qtype="short", question=it.question or "(question not visible)",
        student_answer=it.answer.text, max_marks=it.max_marks, page=it.answer.page, box=it.answer.box,
        status="wrong", marks_awarded=0.0, needs_review=True,
        summary=f"NOT GRADED ({reason}) - please grade manually.",
        teacher_comment="This answer needs a manual review by the teacher.",
        key_source=it.key_source if it.key and it.key.answer_key else "model_knowledge",
        low_confidence=not (it.key and it.key.answer_key))


def _grade_one(model: VisionLanguageModel, it: GradeItem, settings: Settings,
               trace: list[dict[str, Any]] | None) -> QuestionResult:
    """Single-question fallback (with its own retries)."""
    if it.key and it.key.answer_key and it.ctx is not None:
        r = grade_short(model, it.ctx, it.answer, settings, trace=trace)
        r.key_source = it.key_source
        return r
    return grade_without_key(model, it.answer, settings, question=it.question, max_marks=it.max_marks, trace=trace)


def grade_batch(model: VisionLanguageModel, items: list[GradeItem], settings: Settings,
                trace: list[dict[str, Any]] | None = None) -> dict[int, QuestionResult]:
    """Grade many short answers with few model calls. Returns {question_no: result} for ALL items."""
    g = settings.generation
    results: dict[int, QuestionResult] = {}
    todo: list[GradeItem] = []
    for it in items:  # answers that cannot be graded never reach the model
        if not it.answer.attempted:
            continue
        if not (it.key and it.key.answer_key) and not it.question.strip():
            results[it.answer.question_no] = grade_without_key(model, it.answer, settings, max_marks=it.max_marks)
        else:
            todo.append(it)
    chunks = [todo[i:i + g.grade_batch_size] for i in range(0, len(todo), g.grade_batch_size)]
    prompt_tpl = load_prompt(settings, "grade_batch")

    def run(chunk: list[GradeItem]) -> dict[int, GradeOutput]:
        try:
            out = generate_json(
                model, prompt_tpl.format(items=_items_block(chunk)), BatchGradeOutput,
                max_new_tokens=g.grade_tokens_per_item * len(chunk) + 64, retries=g.max_retries,
                meta={"task": "grade_batch", "items": [
                    {"question_no": it.answer.question_no, "answer": it.answer.text,
                     "key": it.key.answer_key if it.key else "", "max_marks": it.max_marks,
                     "no_key": not (it.key and it.key.answer_key)} for it in chunk]},
                trace=trace)
        except Exception as exc:  # noqa: BLE001 - invalid JSON, CUDA OOM, ...: fall back per question
            log.error("Batch grading failed for Q%s: %s: %s", [it.answer.question_no for it in chunk],
                      type(exc).__name__, exc)
            return {}
        return {r.question_no: r for r in out.results}

    with ThreadPoolExecutor(max_workers=max(1, getattr(model, "parallelism", 1))) as pool:
        replies = list(pool.map(run, chunks))
    missing: list[GradeItem] = []
    for chunk, reply in zip(chunks, replies):
        for it in chunk:
            if it.answer.question_no in reply:
                results[it.answer.question_no] = _result_from(it, reply[it.answer.question_no])
            else:
                missing.append(it)
    if missing:
        log.warning("Re-grading %d answer(s) individually (missing from batch reply): Q%s",
                    len(missing), [it.answer.question_no for it in missing])
        def safe_one(it: GradeItem) -> QuestionResult:
            try:
                return _grade_one(model, it, settings, trace)
            except Exception as exc:  # noqa: BLE001 - e.g. CUDA OOM: visible "not graded", never silent
                log.error("Q%d could not be graded: %s: %s", it.answer.question_no, type(exc).__name__, exc)
                return _not_graded(it, f"{type(exc).__name__}: {str(exc)[:120]}")

        with ThreadPoolExecutor(max_workers=max(1, getattr(model, "parallelism", 1))) as pool:
            for it, r in zip(missing, pool.map(safe_one, missing)):
                results[it.answer.question_no] = r
    return results


def overall_feedback(model: VisionLanguageModel, results: list[QuestionResult], settings: Settings,
                     trace: list[dict[str, Any]] | None = None) -> OverallOutput:
    """Overall summary + teacher comment for the whole sheet (LLM, with a template fallback)."""
    total = sum(r.marks_awarded for r in results)
    max_total = sum(r.max_marks for r in results)
    mcq = [r for r in results if r.qtype == "mcq"]
    short = [r for r in results if r.qtype == "short"]
    weak = [r.question_no for r in results if r.status != "correct"]
    lines = "\n".join(f"Q{r.question_no} [{r.qtype}] {r.status} {r.marks_awarded:g}/{r.max_marks:g}: {r.summary}"
                      for r in results)
    prompt = load_prompt(settings, "overall").format(
        total=f"{total:g}", max_total=f"{max_total:g}", percentage=100 * total / max_total if max_total else 0,
        mcq_total=f"{sum(r.marks_awarded for r in mcq):g}", mcq_max=f"{sum(r.max_marks for r in mcq):g}",
        short_total=f"{sum(r.marks_awarded for r in short):g}", short_max=f"{sum(r.max_marks for r in short):g}",
        question_lines=lines,
        key_note=(f"Note: {sum(r.low_confidence for r in results)} question(s) had no answer key and were graded "
                  "from general knowledge (lower confidence); mention this." if any(r.low_confidence for r in results)
                  else ""),
    )
    try:
        return generate_json(model, prompt, OverallOutput,
                             max_new_tokens=settings.generation.overall_max_new_tokens,
                             retries=settings.generation.max_retries,
                             meta={"task": "overall", "total": total, "max_total": max_total, "weak_questions": weak},
                             trace=trace)
    except Exception as exc:  # noqa: BLE001 - invalid JSON or CUDA OOM: template instead
        log.error("Overall feedback failed, using template: %s: %s", type(exc).__name__, exc)
        return OverallOutput(
            overall_summary=f"The student scored {total:g}/{max_total:g}.",
            overall_comment="Review the questions marked wrong or partially correct: " +
                            ", ".join(f"Q{q}" for q in weak[:10]) if weak else "Excellent work.",
        )
