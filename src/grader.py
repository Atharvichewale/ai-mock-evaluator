"""Grading: deterministic MCQ scoring + LLM grading of short answers from retrieved context."""

from __future__ import annotations

import logging
import re

from src.config import Settings
from src.schemas import (NO_KEY_LABEL, GradeOutput, KeySource, Mistake, OverallOutput, QuestionKey, QuestionResult,
                         RetrievedContext, StudentAnswer)
from src.vlm import InvalidModelOutput, VisionLanguageModel, generate_json, load_prompt

log = logging.getLogger(__name__)

LETTER_RE = re.compile(r"(?<![A-Za-z])([A-Da-d])(?![A-Za-z])")


def parse_choice(text: str) -> str | None:
    """Extract the chosen option letter from a transcribed MCQ answer ('B', 'b)', 'Ans: C')."""
    m = LETTER_RE.search(text.strip())
    return m.group(1).upper() if m else None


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
                settings: Settings) -> QuestionResult:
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
            validate=lambda g: g.validate_against(key.max_marks),
            meta={"task": "grade", "answer": answer.text, "key": key.answer_key, "max_marks": key.max_marks},
        )
    except InvalidModelOutput as exc:
        log.error("Q%d could not be graded automatically: %s", key.question_no, exc)
        return QuestionResult(
            **_base(key, answer), status="wrong", marks_awarded=0.0, needs_review=True,
            summary="Could not be graded automatically.",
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
                      question: str = "", max_marks: float | None = None) -> QuestionResult:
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
            retries=settings.generation.max_retries, validate=lambda g: g.validate_against(marks),
            meta={"task": "grade", "no_key": True, "answer": answer.text, "max_marks": marks},
        )
    except InvalidModelOutput as exc:
        log.error("Q%d (no key) could not be graded: %s", answer.question_no, exc)
        return QuestionResult(**base, status="wrong", marks_awarded=0.0, needs_review=True,
                              summary="Could not be graded automatically.",
                              teacher_comment="This answer needs a manual review by the teacher.")
    return QuestionResult(**base, status=out.status, marks_awarded=out.marks_awarded,
                          summary=f"{out.summary} ({NO_KEY_LABEL}.)", teacher_comment=out.teacher_comment,
                          mistakes=out.mistakes)


def overall_feedback(model: VisionLanguageModel, results: list[QuestionResult], settings: Settings) -> OverallOutput:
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
                             max_new_tokens=settings.generation.grade_max_new_tokens,
                             retries=settings.generation.max_retries,
                             meta={"task": "overall", "total": total, "max_total": max_total, "weak_questions": weak})
    except InvalidModelOutput as exc:
        log.error("Overall feedback failed, using template: %s", exc)
        return OverallOutput(
            overall_summary=f"The student scored {total:g}/{max_total:g}.",
            overall_comment="Review the questions marked wrong or partially correct: " +
                            ", ".join(f"Q{q}" for q in weak[:10]) if weak else "Excellent work.",
        )
