"""Benchmark the pipeline against the teacher's marks.

Ground truth: data/teacher_marks.csv (anonymised teacher marks, built by prepare_data.py).
  - MCQ (Q1-20): the CSV records the option each student chose; correctness is computed against the
    key. By default the TEACHER key is used (Q1 = D, see README) because that is how the sheets
    were actually marked; pass --official-key to use answerkey.txt as-is.
  - Short answers (Q21-35): the teacher's per-question marks. Blank = not attempted (0).
    'NC'/'NM' (not corrected) and impossible values (> max marks) are excluded.
If the CSV is missing, marks are read from Corrected_Pdf with the VLM (--labels vlm, noisy).

Usage:
    python scripts/benchmark.py --limit 3                 # quick test on 3 sheets
    python scripts/benchmark.py --sheets Student_1,Student_7
    python scripts/benchmark.py                           # all 50 sheets
    python scripts/benchmark.py --mcq-only --limit 10     # fast: MCQ reading accuracy per source (before/after)
    python scripts/benchmark.py --debug --limit 3         # + per-sheet "what the VLM read vs expected" files
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import Settings, get_settings, setup_logging  # noqa: E402
from src.grader import parse_choice  # noqa: E402
from src.pipeline import Evaluator  # noqa: E402
from src.schemas import SheetReport  # noqa: E402
from src.vlm import is_cuda_fatal  # noqa: E402

log = logging.getLogger("benchmark")

TEACHER_KEY_OVERRIDES = {1: "D"}  # the teacher accepted D for Q1 (see README "Dataset notes")
MCQ_SOURCES = ("page", "ocr", "final")


def natural_key(name: str) -> tuple:
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name))


def find_sheet_dir(settings: Settings, folder: str = "Student_Pdf") -> Path:
    """Locate the folder with the sheets (repo data/ locally, /kaggle/input/... on Kaggle)."""
    base = settings.resolve(settings.paths.pdf_dir)
    if (base / folder).is_dir():
        return base / folder
    hits = sorted(p for p in base.glob(f"**/{folder}") if p.is_dir())
    if hits:
        return hits[0]
    raise FileNotFoundError(
        f"Could not find a '{folder}' folder under {base}. Set DATA_PDF_DIR to the folder that contains it "
        f"(on Kaggle: /kaggle/input/<your-dataset>)."
    )


def status_from_marks(marks: float, max_marks: float) -> str:
    return "correct" if marks >= max_marks else "wrong" if marks <= 0 else "partially correct"


# ------------------------------------------------------------------ labels
def load_teacher_labels(settings: Settings) -> pd.DataFrame | None:
    path = settings.resolve(settings.paths.data_dir) / settings.dataset.teacher_marks_file
    if not path.exists():
        return None
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("sheet")


def vlm_teacher_labels(ev: Evaluator, sheet_dir: Path, sheets: list[str]) -> pd.DataFrame:
    """Fallback: read the teacher's marks off the corrected PDFs with the VLM (noisy labels)."""
    from pydantic import BaseModel, Field

    from src.preprocess import prepare_sheet
    from src.vlm import fit_image, generate_json, load_prompt

    class Mark(BaseModel):
        question_no: int = Field(ge=1)
        marks: float | None = None

    class PageMarks(BaseModel):
        marks: list[Mark] = Field(default_factory=list)
        total: float | None = None

    s = ev.settings
    corrected = sheet_dir.parent / "Corrected_Pdf"
    rows = []
    for sheet in sheets:
        row: dict[str, str] = {"sheet": sheet}
        total = None
        for page in prepare_sheet(corrected / f"{sheet}.pdf", s.preprocess, s.pdf.max_side):
            if page.is_blank:
                continue
            out = generate_json(ev.model, load_prompt(s, "read_teacher_marks"), PageMarks,
                                images=[fit_image(page.display, s.generation.page_max_pixels)],
                                max_new_tokens=512, retries=s.generation.max_retries,
                                meta={"task": "teacher_marks", "sheet": sheet, "page": page.index})
            for m in out.marks:
                if 21 <= m.question_no <= 35 and m.marks is not None:
                    row[f"Q{m.question_no}"] = f"{m.marks:g}"
            total = out.total if out.total is not None else total
        row["total"] = "" if total is None else f"{total:g}"
        rows.append(row)
        log.info("VLM-read teacher marks for %s: total=%s", sheet, row["total"])
    return pd.DataFrame(rows).set_index("sheet")


# ----------------------------------------------------------------- compare
def compare(report: SheetReport, labels: pd.Series | None, mcq_key: dict[int, str]) -> list[dict]:
    """One row per question with prediction vs teacher."""
    rows = []
    for q in report.questions:
        col = f"Q{q.question_no}"
        raw = str(labels.get(col, "")).strip() if labels is not None else ""
        row = {"sheet": report.sheet_name, "question_no": q.question_no, "qtype": q.qtype,
               "pred_answer": q.student_answer, "pred_marks": q.marks_awarded, "pred_status": q.status,
               "max_marks": q.max_marks, "needs_review": q.needs_review,
               "teacher_answer": "", "teacher_marks": None, "teacher_status": "", "excluded": ""}
        if q.needs_review:
            row["excluded"] = "needs review (not graded)"
        elif labels is None:
            row["excluded"] = "no label"
        elif q.qtype == "mcq" and not raw:
            row["excluded"] = "no MCQ label"
        elif q.qtype == "mcq":
            letter = raw.upper()
            row["teacher_answer"] = letter
            row["pred_choice"] = parse_choice(q.student_answer) or ""
            row["read_correct"] = row["pred_choice"] == letter
            marks = q.max_marks if letter and letter == mcq_key.get(q.question_no) else 0.0
            row["teacher_marks"], row["teacher_status"] = marks, status_from_marks(marks, q.max_marks)
        else:
            try:
                marks = 0.0 if raw == "" else float(raw)
            except ValueError:
                row["excluded"] = f"teacher value '{raw}'"
            else:
                if marks > q.max_marks:
                    row["excluded"] = f"teacher value {raw} > max"
                else:
                    row["teacher_marks"], row["teacher_status"] = marks, status_from_marks(marks, q.max_marks)
        if row["teacher_marks"] is not None:
            row["abs_err"] = abs(q.marks_awarded - row["teacher_marks"])
        rows.append(row)
    return rows


def stop_after_cuda_failure(remaining: list[str]) -> list[dict]:
    """After a fatal CUDA error the GPU is unusable in this process: record the skipped sheets."""
    log.critical("Stopping the benchmark: CUDA context is broken. %d sheet(s) not run. Restart the session.",
                 len(remaining))
    return [{"sheet": s, "error": "SKIPPED: benchmark stopped after a fatal CUDA error (restart the session)",
             "where": ""} for s in remaining]


def error_record(sheet: str, exc: BaseException) -> dict:
    """What went wrong on a sheet, short enough for summary.md (full traceback tail in errors.json)."""
    tb = traceback.format_exception(type(exc), exc, exc.__traceback__)
    return {"sheet": sheet, "error": f"{type(exc).__name__}: {str(exc)[:500]}",
            "where": "".join(tb[-3:]).strip()[-800:]}


def errors_markdown(errors: list[dict]) -> list[str]:
    if not errors:
        return []
    lines = ["", "## Errors and warnings", "", "| Sheet | Problem |", "|---|---|"]
    for e in errors:
        lines.append(f"| {e['sheet']} | {e['error'].replace('|', '/').replace(chr(10), ' ')} |")
    lines += ["", "Tracebacks: `errors.json`."]
    return lines


def write_errors(out: Path, errors: list[dict]) -> None:
    (out / "errors.json").write_text(json.dumps(errors, indent=1, ensure_ascii=False), encoding="utf-8")


def failure_summary(out: Path, settings: Settings, errors: list[dict], what: str) -> None:
    """summary.md when NO sheet succeeded: still record why, then exit non-zero."""
    lines = ["# Benchmark results", "", f"- Date: {datetime.now():%Y-%m-%d %H:%M}",
             f"- Model: `{settings.active_profile.model_id}` (profile `{settings.model.profile}`)", "",
             f"**No sheet was {what} successfully.**", *errors_markdown(errors)]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_errors(out, errors)
    print("\n".join(lines))  # final report to stdout (intended CLI output)
    raise SystemExit(f"No sheets were {what} successfully - see {out / 'summary.md'}")


def summarise(df: pd.DataFrame, sheets: pd.DataFrame, settings: Settings, args: argparse.Namespace,
              errors: list[dict] | None = None) -> str:
    """Build results/summary.md."""
    ok = df[df["excluded"] == ""]
    short, mcq = ok[ok["qtype"] == "short"], ok[ok["qtype"] == "mcq"]

    def pct(x: pd.Series) -> str:
        return f"{100 * x.mean():.1f}%" if len(x) else "n/a"

    def num(x: pd.Series, fmt: str = "{:.2f}") -> str:
        return fmt.format(x.mean()) if len(x) else "n/a"

    binary = lambda d: (d["pred_status"] == "correct") == (d["teacher_status"] == "correct")  # noqa: E731
    metrics = [
        ("Sheets evaluated", f"{len(sheets)}"),
        ("Questions compared (excluded)", f"{len(ok)} ({(df['excluded'] != '').sum()})"),
        ("Status accuracy, 3-class (all)", pct(ok["pred_status"] == ok["teacher_status"])),
        ("Correct/wrong accuracy, binary (all)", pct(binary(ok))),
        ("MCQ: correct/wrong accuracy", pct(mcq["pred_status"] == mcq["teacher_status"])),
        ("MCQ: option read correctly (final vote)", pct(mcq["read_correct"].astype(bool)) if "read_correct" in mcq else "n/a"),
        *[(f"MCQ read correctly - source `{src}`{' (old method)' if src == 'page' else ''}",
           pct(mcq[f"read_{src}"] == mcq["teacher_answer"])) for src in MCQ_SOURCES if f"read_{src}" in mcq],
        ("Short: status accuracy, 3-class", pct(short["pred_status"] == short["teacher_status"])),
        ("Short: correct/wrong accuracy, binary", pct(binary(short))),
        ("Short: MAE of marks (per question, /2)", num(short["abs_err"])),
        ("Short: within ±1 mark", pct(short["abs_err"] <= 1)),
        ("Sheet total: MAE (/50)", num(sheets["total_abs_err"].dropna())),
        ("Sheet total: within ±1 mark", pct(sheets["total_abs_err"].dropna() <= 1)),
        ("Sheet total: within ±3 marks", pct(sheets["total_abs_err"].dropna() <= 3)),
        ("Average seconds per sheet", num(sheets["seconds"], "{:.1f}")),
        *[(f"  of which {c[2:]} (s)", num(sheets[c], "{:.1f}")) for c in sheets.columns if c.startswith("s_")],
        ("Questions flagged for review", f"{int(df['needs_review'].sum())}"),
    ]
    lines = [
        "# Benchmark results",
        "",
        f"- Date: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Mode: {'**MOCK (fake models - numbers are meaningless)**' if settings.mock_models else 'real models'}",
        f"- Model: `{settings.active_profile.model_id}` (profile `{settings.model.profile}`)",
        f"- MCQ key: {'teacher key (Q1 = D)' if not args.official_key else 'official answerkey.txt'}",
        f"- Labels: {args.label_source}",
        "",
        "| Metric | Value |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in metrics],
        "",
        "## Per sheet",
        "",
        "| Sheet | Predicted | Pending review | Teacher | Abs. error | Seconds |",
        "|---|---|---|---|---|---|",
        *[f"| {r.sheet} | {r.pred_total:g} | {int(getattr(r, 'pending', 0))} | "
          f"{'' if pd.isna(r.teacher_total) else f'{r.teacher_total:g}'} | "
          f"{'' if pd.isna(r.total_abs_err) else f'{r.total_abs_err:g}'} | {r.seconds:.1f} |"
          for r in sheets.itertuples()],
        "",
        "Questions pending review are not graded: they are excluded from the per-question metrics and score 0 in "
        "the predicted total (so the total error is an upper bound for those sheets).",
        "",
        "Status: correct = full marks, wrong = 0, otherwise partially correct. "
        "Binary accuracy compares 'full marks' vs 'not full marks'.",
        *errors_markdown(errors or []),
    ]
    return "\n".join(lines) + "\n"


def add_mcq_sources(rows: list[dict], trace: dict) -> None:
    """Add per-source MCQ readings (page / ocr / final) from the pipeline trace to the rows."""
    mcq = trace.get("mcq") or {}
    for row in rows:
        if row["qtype"] == "mcq":
            for src in MCQ_SOURCES:
                row[f"read_{src}"] = (mcq.get(src) or {}).get(str(row["question_no"]), "")


def save_debug(out: Path, sheet: str, rows: list[dict], trace: dict) -> None:
    """Per-sheet debug files: what the models read vs what was expected, plus raw model outputs."""
    dbg = out / "debug"
    dbg.mkdir(parents=True, exist_ok=True)
    cols = ["question_no", "qtype", "teacher_answer", *[f"read_{s}" for s in MCQ_SOURCES], "pred_answer",
            "teacher_marks", "pred_marks", "abs_err", "pred_status", "teacher_status", "needs_review", "excluded"]
    frame = pd.DataFrame(rows)
    frame[[c for c in cols if c in frame.columns]].to_csv(dbg / f"{sheet}_compare.csv", index=False)
    (dbg / f"{sheet}.json").write_text(json.dumps({"sheet": sheet, "compare": rows, "trace": trace}, indent=1,
                                                  ensure_ascii=False, default=str), encoding="utf-8")


def mcq_only(ev: Evaluator, sheets: list[str], sheet_dir: Path, labels: pd.DataFrame, out: Path,
             debug: bool) -> None:
    """Fast check of MCQ reading only (no grading): accuracy of every source vs the teacher CSV."""
    numbers = [k.question_no for k in ev.keys if k.qtype == "mcq"]
    rows: list[dict] = []
    errors: list[dict] = []
    t_start = time.perf_counter()
    for i, sheet in enumerate(sheets, 1):
        trace: dict = {}
        t0 = time.perf_counter()
        try:
            _, reading, _ = ev.read(sheet_dir / f"{sheet}.pdf", sheet, trace=trace)
        except Exception as exc:  # noqa: BLE001
            log.exception("Sheet %s failed", sheet)
            errors.append(error_record(sheet, exc))
            if is_cuda_fatal(exc):
                errors += stop_after_cuda_failure(sheets[i:])
                break
            continue
        errors += [{"sheet": sheet, "error": f"page {k + 1}: {v}" if k >= 0 else v, "where": ""}
                   for k, v in reading.failed_pages.items()]
        mcq = trace.get("mcq") or {}
        sheet_rows = []
        for q in numbers:
            expected = str(labels.loc[sheet, f"Q{q}"]).strip().upper() if sheet in labels.index else ""
            if not expected:
                continue
            sheet_rows.append({"sheet": sheet, "question_no": q, "qtype": "mcq", "teacher_answer": expected,
                               **{f"read_{s}": (mcq.get(s) or {}).get(str(q), "") for s in MCQ_SOURCES}})
        rows += sheet_rows
        if debug:
            save_debug(out, sheet, sheet_rows, trace)
        per = (time.perf_counter() - t_start) / i
        acc = {s: sum(r[f"read_{s}"] == r["teacher_answer"] for r in sheet_rows) for s in MCQ_SOURCES}
        log.info("[%d/%d] %s MCQ correct (of %d): %s | %.1fs, ETA %.1f min", i, len(sheets), sheet, len(sheet_rows),
                 acc, time.perf_counter() - t0, per * (len(sheets) - i) / 60)
    if not rows:
        failure_summary(out, ev.settings, errors, "read")
    df = pd.DataFrame(rows)
    df.to_csv(out / "mcq_reading.csv", index=False)
    write_errors(out, errors)
    lines = ["# MCQ reading accuracy (vs teacher CSV letters)", "",
             f"- Sheets: {df['sheet'].nunique()}, answers: {len(df)}",
             f"- Model: `{ev.settings.active_profile.model_id}`, vote sources: {ev.settings.mcq.sources}", "",
             "| Source | Correct | Read (non-empty) |", "|---|---|---|"]
    for s in MCQ_SOURCES:
        lines.append(f"| `{s}`{' (old: full-page transcription)' if s == 'page' else ' (new: vote)' if s == 'final' else ''}"
                     f" | {100 * (df[f'read_{s}'] == df['teacher_answer']).mean():.1f}% | "
                     f"{100 * (df[f'read_{s}'] != '').mean():.1f}% |")
    lines += errors_markdown(errors)
    summary = "\n".join(lines) + "\n"
    (out / "mcq_summary.md").write_text(summary, encoding="utf-8")
    print(summary)  # final report to stdout (intended CLI output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N sheets")
    parser.add_argument("--sheets", type=str, default=None, help="Comma-separated sheet names, e.g. Student_1,Student_2")
    parser.add_argument("--official-key", action="store_true", help="Use answerkey.txt as-is (default: teacher key, Q1=D)")
    parser.add_argument("--labels", choices=["auto", "csv", "vlm"], default="auto",
                        help="Ground truth source (auto = CSV if present, else VLM-read Corrected_Pdf)")
    parser.add_argument("--out", type=Path, default=None, help="Output folder (default: results/, or results/mock/ in MOCK mode)")
    parser.add_argument("--debug", action="store_true",
                        help="Save per sheet what the models read vs the expected answers (+ raw outputs) to <out>/debug/")
    parser.add_argument("--mcq-only", action="store_true",
                        help="Only read the sheets and report MCQ reading accuracy per source (fast, no grading)")
    args = parser.parse_args()

    setup_logging()
    s = get_settings()
    out = args.out or (s.resolve(s.paths.results_dir) / ("mock" if s.mock_models else ""))
    out.mkdir(parents=True, exist_ok=True)

    sheet_dir = find_sheet_dir(s)
    available = sorted((p.stem for p in sheet_dir.glob("*.pdf")), key=natural_key)
    if args.sheets:
        wanted = [x.strip() for x in args.sheets.split(",") if x.strip()]
        missing = [w for w in wanted if w not in available]
        if missing:
            raise SystemExit(f"Sheets not found in {sheet_dir}: {missing}")
        sheets = wanted
    else:
        sheets = available
    if args.limit:
        sheets = sheets[: args.limit]
    if not sheets:
        raise SystemExit(f"No PDF sheets found in {sheet_dir}")
    log.info("Benchmarking %d sheet(s) from %s", len(sheets), sheet_dir)

    mcq_key_over = {} if args.official_key else TEACHER_KEY_OVERRIDES
    ev = Evaluator(s, mcq_overrides=mcq_key_over)
    mcq_key = {k.question_no: (mcq_key_over.get(k.question_no) or k.answer_key.split()[0]).upper()
               for k in ev.keys if k.qtype == "mcq"}

    labels = load_teacher_labels(s) if args.labels in {"auto", "csv"} else None
    if labels is None and args.labels == "csv":
        raise SystemExit("teacher_marks.csv not found (run scripts/prepare_data.py)")
    if labels is None:
        log.warning("No teacher CSV - reading marks from Corrected_Pdf with the VLM (noisy labels)")
        labels = vlm_teacher_labels(ev, sheet_dir, sheets)
        args.label_source = "VLM-read from Corrected_Pdf (noisy)"
    else:
        args.label_source = f"{s.dataset.teacher_marks_file} (teacher)"

    if args.mcq_only:
        mcq_only(ev, sheets, sheet_dir, labels, out, args.debug)
        return

    rows, sheet_rows, errors = [], [], []
    t_start = time.perf_counter()
    for i, sheet in enumerate(sheets, 1):
        try:
            trace: dict = {}
            # mode="dataset": these ARE the built-in exam sheets - never let auto-detection pick "open".
            report = ev.evaluate(sheet_dir / f"{sheet}.pdf", sheet_name=sheet, out_dir=out / "outputs" / sheet,
                                 mode="dataset", trace=trace)
        except Exception as exc:  # noqa: BLE001 - keep benchmarking the other sheets
            log.exception("Sheet %s failed", sheet)
            errors.append(error_record(sheet, exc))
            if is_cuda_fatal(exc):  # the CUDA context is dead: every further sheet would fail too
                errors += stop_after_cuda_failure(sheets[i:])
                break
            continue
        errors += [{"sheet": sheet, "error": w, "where": ""} for w in report.warnings]
        lab = labels.loc[sheet] if sheet in labels.index else None
        sheet_cmp = compare(report, lab, mcq_key)
        add_mcq_sources(sheet_cmp, trace)
        rows += sheet_cmp
        if args.debug:
            save_debug(out, sheet, sheet_cmp, trace)
        t_total = float(lab["total"]) if lab is not None and str(lab.get("total", "")).strip() else float("nan")
        sheet_rows.append({"sheet": sheet, "pred_total": report.total_awarded, "pending": report.pending_review,
                           "teacher_total": t_total, "total_abs_err": abs(report.total_awarded - t_total),
                           "seconds": report.seconds,
                           **{f"s_{k}": v for k, v in report.stage_seconds.items()}})
        elapsed = time.perf_counter() - t_start
        per = elapsed / i
        log.info("[%d/%d] %s: %.1f vs teacher %s | %.1fs/sheet, ETA %.1f min",
                 i, len(sheets), sheet, report.total_awarded, t_total, per, per * (len(sheets) - i) / 60)

    if not rows:
        failure_summary(out, s, errors, "evaluated")
    df = pd.DataFrame(rows)
    sheets_df = pd.DataFrame(sheet_rows)
    df.to_csv(out / "benchmark.csv", index=False)
    write_errors(out, errors)
    summary = summarise(df, sheets_df, s, args, errors)
    (out / "summary.md").write_text(summary, encoding="utf-8")
    log.info("Saved %s and %s", out / "benchmark.csv", out / "summary.md")
    print(summary)  # final report to stdout (intended CLI output)


if __name__ == "__main__":
    main()
