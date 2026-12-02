"""Parse a user-supplied question paper / answer key (free text from the app) into RAG chunks.

Accepted formats (numbers optional when there is only one question):

    Questions:            Answer key:                      Max marks:
    1. What is X?         1. X is ...                      "5"            (same for all)
    2) Define Y.          2) Y means ...                   "2, 5, 3"      (one per question)
    Q3: Which is ...?     Q3: B                            "1: 2, 2: 5"   (by number)

An answer that is a single letter A-D is treated as a multiple-choice key (exact match).
"""

from __future__ import annotations

import re
from pathlib import Path

from src.schemas import QuestionKey

NUM_RE = re.compile(r"^\s*(?:q(?:uestion)?\.?\s*)?(\d{1,3})\s*[.):\-]\s*(.*)$", re.IGNORECASE)
MCQ_RE = re.compile(r"^\(?([A-Da-d])\)?(?:[.)]|\s|$)")
CUSTOM_RUBRIC = (
    "Full marks: the answer covers all key points of the model answer correctly (any wording). "
    "Partial marks: some key points are correct or the answer is incomplete/vague, in proportion to what is "
    "correct. 0 marks: incorrect, irrelevant or blank. Ignore spelling and grammar unless the meaning changes."
)


class CustomKeyError(ValueError):
    """Raised with a user-facing message when the custom question paper cannot be parsed."""


def parse_numbered(text: str) -> dict[int, str]:
    """Split numbered text into {number: text}; unnumbered text becomes question 1."""
    text = (text or "").strip()
    if not text:
        return {}
    items: dict[int, str] = {}
    current: int | None = None
    preamble: list[str] = []
    for line in text.splitlines():
        if m := NUM_RE.match(line):
            current = int(m.group(1))
            items[current] = m.group(2).strip()
        elif current is not None:
            items[current] = f"{items[current]} {line.strip()}".strip()
        elif line.strip():
            preamble.append(line.strip())
    if not items:
        return {1: " ".join(preamble)}
    return items


def parse_marks(text: str, numbers: list[int]) -> dict[int, float]:
    """Parse max marks: one value for all, a list in question order, or 'n: marks' pairs."""
    text = (text or "").strip()
    if not text:
        return {}
    try:
        if ":" in text:
            pairs = [p.split(":") for p in re.split(r"[,;\n]+", text) if p.strip()]
            marks = {int(a.strip().lstrip("Qq")): float(b) for a, b in pairs}
        else:
            values = [float(v) for v in re.split(r"[,;\s]+", text) if v]
            if len(values) == 1:
                marks = {n: values[0] for n in numbers}
            elif len(values) == len(numbers):
                marks = dict(zip(numbers, values))
            else:
                raise CustomKeyError(f"Got {len(values)} max-marks values for {len(numbers)} questions. "
                                     "Give one value for all questions or one per question.")
    except (ValueError, IndexError) as exc:
        if isinstance(exc, CustomKeyError):
            raise
        raise CustomKeyError(f"Could not read max marks '{text}'. Use e.g. '5', '2, 5, 3' or '1: 2, 2: 5'.") from exc
    bad = {n: m for n, m in marks.items() if not 0 < m <= 100}
    if bad:
        raise CustomKeyError(f"Max marks must be between 0 and 100 (got {bad}).")
    return marks


def build_custom_keys(questions: str, answers: str, max_marks: str, default_marks: float) -> list[QuestionKey]:
    """Build QuestionKey chunks from the app's free-text fields.

    Questions without an answer get an empty `answer_key`: they are graded from the model's own
    knowledge (flagged lower confidence) but still use the question text you typed.

    Raises:
        CustomKeyError: on malformed input (shown to the user as-is).
    """
    qs, ans = parse_numbered(questions), parse_numbered(answers)
    if not qs and not ans:
        return []
    numbers = sorted(set(qs) | set(ans))
    marks = parse_marks(max_marks, numbers)
    unknown = sorted(set(marks) - set(numbers))
    if unknown:
        raise CustomKeyError(f"Max marks given for question(s) {unknown} that are not in the questions/answer key.")

    keys: list[QuestionKey] = []
    for n in numbers:
        answer = ans.get(n, "").strip()
        question = qs.get(n, "").strip() or f"Question {n}"
        mcq = MCQ_RE.match(answer) if answer and len(answer) <= 60 else None
        if mcq and len(answer.split()) <= 6:
            letter = mcq.group(1).upper()
            keys.append(QuestionKey(question_no=n, qtype="mcq", question=question, answer_key=answer,
                                    rubric=f"Award full marks only if the chosen option is {letter}; otherwise 0.",
                                    max_marks=marks.get(n, 1.0)))
        else:
            keys.append(QuestionKey(question_no=n, qtype="short", question=question, answer_key=answer,
                                    rubric=CUSTOM_RUBRIC, max_marks=marks.get(n, default_marks)))
    return keys


# ------------------------------------------------------------- uploaded files
ANSWER_HEADING_RE = re.compile(r"^\s*(answer\s*key|answers|model\s*answers?|marking\s*scheme)\s*:?\s*$",
                               re.IGNORECASE | re.MULTILINE)
QUESTION_HEADING_RE = re.compile(r"^\s*(questions?|question\s*paper)\s*:?\s*$", re.IGNORECASE | re.MULTILINE)


def read_context_file(path: str | Path) -> str:
    """Text of an uploaded question paper / answer key (.txt, .md or a PDF with a text layer).

    Raises:
        CustomKeyError: unsupported type, or a scanned PDF without text (user-facing message).
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in {".txt", ".md", ".text"}:
        raw = p.read_bytes()
        for enc in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                return raw.decode(enc).strip()
            except UnicodeDecodeError:
                continue
    if suffix == ".pdf":
        import pymupdf

        with pymupdf.open(p) as doc:
            text = "\n".join(page.get_text() for page in doc).strip()
        if not text:
            raise CustomKeyError(f"{p.name} has no text layer (it looks like a scan). Paste the text into the box, "
                                 "or upload a .txt / a PDF exported from Word or Google Docs.")
        return text
    raise CustomKeyError(f"Unsupported file '{p.name}'. Upload a .txt or .pdf file.")


def split_questions_and_key(text: str) -> tuple[str, str]:
    """Split one document that contains both the questions and an 'Answer key:' section.

    Returns (questions, answer_key); answer_key is "" when there is no such heading.
    """
    m = ANSWER_HEADING_RE.search(text)
    if not m:
        return text.strip(), ""
    questions = QUESTION_HEADING_RE.sub("", text[: m.start()], count=1).strip()
    return questions, text[m.end():].strip()
