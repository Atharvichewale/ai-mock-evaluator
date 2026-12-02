"""Pydantic v2 data models shared across the pipeline.

The LLM must return JSON that validates against `GradeOutput` (per question) and
`OverallOutput` (whole sheet). Everything else is internal pipeline state.
"""

from __future__ import annotations

from typing import Literal

import re

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

Status = Literal["correct", "partially correct", "wrong"]
# Final result status: grading statuses + "needs review" (could not be graded automatically).
ResultStatus = Literal["correct", "partially correct", "wrong", "needs review"]
QuestionType = Literal["mcq", "short"]
KeySource = Literal["dataset", "custom", "model_knowledge"]  # where the grading reference came from
KeyMode = Literal["dataset", "custom", "open"]                # how the whole sheet was graded
NO_KEY_LABEL = "No answer key – lower confidence"


# --------------------------------------------------------------------------- RAG
class QuestionKey(BaseModel):
    """One question with its answer key and rubric (one RAG chunk)."""

    question_no: int = Field(ge=1)
    qtype: QuestionType
    question: str
    options: dict[str, str] = Field(default_factory=dict)  # MCQ only: {"A": "...", ...}
    answer_key: str
    rubric: str
    max_marks: float = Field(gt=0)

    def embedding_text(self) -> str:
        """What identifies this question for retrieval: question, options, key and its OWN marking note.

        The generic marking scheme shared by every question is left out: it is the same text in every
        chunk and would only blur the differences between questions.
        """
        opts = " ".join(f"{k}. {v}" for k, v in self.options.items())
        specific = self.rubric.split("Question-specific:", 1)[1].strip() if "Question-specific:" in self.rubric else ""
        return " ".join(x for x in (f"Question {self.question_no}: {self.question}", opts,
                                    f"Answer key: {self.answer_key}", specific) if x)

    def to_document(self) -> str:
        """Full chunk text stored in ChromaDB (question, options, key, full rubric, max marks)."""
        opts = "\n".join(f"{k}. {v}" for k, v in self.options.items())
        parts = [f"Question {self.question_no}: {self.question}"]
        if opts:
            parts.append(f"Options:\n{opts}")
        parts += [f"Answer key: {self.answer_key}", f"Rubric: {self.rubric}",
                  f"Max marks: {self.max_marks:g}"]
        return "\n".join(parts)


class RetrievedContext(BaseModel):
    """Result of a RAG lookup for one student answer."""

    key: QuestionKey
    method: Literal["filter", "semantic"]
    score: float | None = None  # cosine distance for semantic hits


# ---------------------------------------------------------------------- Reading
class BBox(BaseModel):
    """Axis-aligned box in pixel coordinates of a page image."""

    x0: int
    y0: int
    x1: int
    y1: int

    @model_validator(mode="after")
    def _ordered(self) -> "BBox":
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError(f"Invalid box: {self}")
        return self


class OcrLine(BaseModel):
    """A text line detected by OCR."""

    text: str
    box: BBox
    confidence: float = 1.0


class TranscribedAnswer(BaseModel):
    """One answer as read by the VLM from a page.

    `question_no` is None for text at the top of a page that continues the previous
    page's last answer (no number written).
    """

    model_config = ConfigDict(extra="ignore")

    question_no: int | None = Field(default=None, ge=1)
    question_text: str = ""            # question as printed/written on the sheet, if visible
    max_marks: float | None = None     # marks printed on the sheet (e.g. "[5 marks]"), if visible
    answer: str = ""

    @field_validator("answer", "question_text", mode="before")
    @classmethod
    def _none_to_empty(cls, v: object) -> str:
        return "" if v is None else str(v).strip()

    @field_validator("max_marks", mode="before")
    @classmethod
    def _bad_marks_to_none(cls, v: object) -> float | None:
        try:
            f = float(v)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        return f if 0 < f <= 100 else None


class PageTranscription(BaseModel):
    """VLM output for one page (strict JSON)."""

    model_config = ConfigDict(extra="ignore")

    answers: list[TranscribedAnswer] = Field(default_factory=list)


class StudentAnswer(BaseModel):
    """A student's answer to one question, merged across pages, with its location."""

    question_no: int
    text: str = ""
    question_text: str = ""             # question read from the sheet (used when there is no key)
    printed_max_marks: float | None = None
    page: int | None = None  # 0-based page index where the answer starts
    box: BBox | None = None  # region on that page (for annotation)

    @property
    def attempted(self) -> bool:
        return bool(self.text.strip())


# ---------------------------------------------------------------------- Grading
class Mistake(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mistake: str = Field(min_length=1)
    correction: str = Field(min_length=1)


class GradeOutput(BaseModel):
    """JSON the grader LLM returns for one question.

    Parsing is deliberately forgiving (models often return "1.5/2", "Partially_Correct", or omit
    a field); `normalise` then makes the result consistent instead of rejecting it. Only a
    missing/unreadable `marks_awarded` makes the output invalid.
    """

    model_config = ConfigDict(extra="ignore")

    status: Status | None = None
    marks_awarded: float = Field(ge=0)
    summary: str = ""
    teacher_comment: str = ""
    mistakes: list[Mistake] = Field(default_factory=list)

    @field_validator("status", mode="before")
    @classmethod
    def _normalise_status(cls, v: object) -> object:
        if isinstance(v, str):
            s = v.strip().lower().replace("_", " ").replace("-", " ")
            if s in {"partial", "partially", "partly correct", "partially right"}:
                return "partially correct"
            if s in {"incorrect", "false", "not attempted"}:
                return "wrong"
            if s in {"right", "fully correct", "true"}:
                return "correct"
            return s if s in {"correct", "partially correct", "wrong"} else None
        return v

    @field_validator("marks_awarded", mode="before")
    @classmethod
    def _parse_marks(cls, v: object) -> object:
        if isinstance(v, str):  # "1.5", "1.5/2", "1.5 marks"
            m = re.search(r"\d+(?:\.\d+)?", v)
            return float(m.group()) if m else v
        return v

    @field_validator("mistakes", mode="before")
    @classmethod
    def _parse_mistakes(cls, v: object) -> object:
        if v is None:
            return []
        if isinstance(v, list):  # allow plain strings: "missing X" -> {mistake, correction}
            return [{"mistake": m, "correction": "-"} if isinstance(m, str) else m for m in v
                    if not (isinstance(m, dict) and not (m.get("mistake") and m.get("correction")))]
        return v

    def normalise(self, max_marks: float) -> "GradeOutput":
        """Clamp to [0, max], round to 0.5 and derive the status from the marks."""
        m = min(max(self.marks_awarded, 0.0), max_marks)
        m = round(m * 2) / 2
        status: Status = "correct" if m >= max_marks else "wrong" if m == 0 else "partially correct"
        return self.model_copy(update={"marks_awarded": m, "status": status,
                                       "summary": self.summary or "Graded.",
                                       "teacher_comment": self.teacher_comment or "-"})

    def validate_against(self, max_marks: float) -> "GradeOutput":
        """Check marks are within range, in 0.5 steps, and consistent with status.

        Raises:
            ValueError: if the output is inconsistent (the grader then retries).
        """
        m = self.marks_awarded
        if m > max_marks:
            raise ValueError(f"marks_awarded {m} exceeds max_marks {max_marks}")
        if abs(m * 2 - round(m * 2)) > 1e-6:
            raise ValueError(f"marks_awarded {m} must be a multiple of 0.5")
        expected: Status = (
            "correct" if m >= max_marks else "wrong" if m == 0 else "partially correct"
        )
        if self.status != expected:
            raise ValueError(
                f"status '{self.status}' inconsistent with {m}/{max_marks} (expected '{expected}')"
            )
        return self


class BatchGradeItem(GradeOutput):
    question_no: int


class BatchGradeOutput(BaseModel):
    """JSON returned when several answers are graded in one call."""

    model_config = ConfigDict(extra="ignore")

    results: list[BatchGradeItem] = Field(default_factory=list)

    @field_validator("results", mode="before")
    @classmethod
    def _drop_bad_items(cls, v: object) -> object:
        # Keep the items that parse; a single malformed entry must not sink the whole batch.
        if not isinstance(v, list):
            return v
        good = []
        for item in v:
            try:
                good.append(BatchGradeItem.model_validate(item))
            except ValidationError:
                continue
        return good


class QuestionResult(BaseModel):
    """Final per-question result shown to the user."""

    question_no: int
    qtype: QuestionType
    question: str
    student_answer: str
    status: ResultStatus
    marks_awarded: float
    max_marks: float
    summary: str
    teacher_comment: str
    mistakes: list[Mistake] = Field(default_factory=list)
    page: int | None = None
    box: BBox | None = None
    retrieval_method: str | None = None
    needs_review: bool = False  # True if it could not be graded automatically (pending teacher review)
    key_source: KeySource = "dataset"
    low_confidence: bool = False  # graded without an answer key (model's own knowledge)

    @model_validator(mode="after")
    def _review_is_not_a_grade(self) -> "QuestionResult":
        """An ungraded answer is "needs review" with no marks - never a fake "wrong, 0"."""
        if self.needs_review or self.status == "needs review":
            self.needs_review, self.status, self.marks_awarded = True, "needs review", 0.0
        return self


class OverallOutput(BaseModel):
    """Strict JSON the LLM returns for the whole sheet."""

    model_config = ConfigDict(extra="ignore")

    overall_summary: str = Field(min_length=1)
    overall_comment: str = Field(min_length=1)


class SheetReport(BaseModel):
    """Everything produced for one answer sheet (exported as the JSON report)."""

    sheet_name: str
    model_id: str
    key_mode: KeyMode = "dataset"
    questions: list[QuestionResult]
    total_awarded: float
    total_max: float
    overall_summary: str
    overall_comment: str
    annotated_images: list[str] = Field(default_factory=list)
    seconds: float = 0.0
    warnings: list[str] = Field(default_factory=list)  # e.g. a page that could not be read (CUDA OOM)
    pending_review: int = 0  # questions not graded automatically (excluded from total_awarded)
    stage_seconds: dict[str, float] = Field(default_factory=dict)  # reading / grading / overall / annotate

    @property
    def percentage(self) -> float:
        return 100.0 * self.total_awarded / self.total_max if self.total_max else 0.0

    @property
    def score_text(self) -> str:
        """e.g. "12/50 + 3 pending review"."""
        return score_text(self.total_awarded, self.total_max, self.pending_review)


def score_text(total: float, max_total: float, pending: int = 0) -> str:
    """Total as shown everywhere: questions pending review are excluded and counted separately."""
    return f"{total:g}/{max_total:g}" + (f" + {pending} pending review" if pending else "")
