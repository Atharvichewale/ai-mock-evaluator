"""Prepare the committed, anonymised dataset files.

- Reads the raw teacher marks CSV (which has a name column) and writes
  `data/teacher_marks.csv` with ONLY sheet ids, totals and per-question values.
- Copies 2 sample sheets into `data/samples/` for the app's example button.

Raw files (with names / institutional IDs) are git-ignored and never committed.

Usage:
    python scripts/prepare_data.py
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import get_settings, setup_logging  # noqa: E402

log = logging.getLogger("prepare_data")

RAW_MARKS = "Teacher_manual_marks_Anonymized.csv"
SAMPLES = ("Student_1", "Student_2")


def anonymise_marks(raw_csv: Path, out_csv: Path) -> pd.DataFrame:
    """Drop every name-like column and normalise column names.

    Output columns: sheet, mcq_mark, short_mark, total, Q1..Q35
    (Q1-Q20 = chosen option letter, Q21-Q35 = teacher mark, '' if blank).
    """
    df = pd.read_csv(raw_csv, dtype=str, keep_default_na=False)
    name_cols = [c for c in df.columns if "name" in c.lower()]
    df = df.drop(columns=name_cols)
    rename = {"Student_ID": "sheet", "MCQ mark": "mcq_mark", "2 marks": "short_mark", "total": "total"}
    rename.update({str(i): f"Q{i}" for i in range(1, 36)})
    missing = [c for c in rename if c not in df.columns]
    if missing:
        raise ValueError(f"Unexpected teacher marks format, missing columns: {missing}")
    df = df.rename(columns=rename)[list(rename.values())]
    df = df.apply(lambda col: col.str.strip())
    if not df["sheet"].str.fullmatch(r"Student_\d+").all():
        raise ValueError("Sheet ids must look like 'Student_N' (refusing to write possible PII).")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    log.info("Wrote %s (%d sheets, dropped columns: %s)", out_csv, len(df), name_cols)
    return df


def copy_samples(pdf_dir: Path, samples_dir: Path) -> None:
    """Copy the sample sheets used by the Gradio example button."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    for name in SAMPLES:
        src = pdf_dir / "Student_Pdf" / f"{name}.pdf"
        if not src.exists():
            log.warning("Sample %s not found at %s - skipped", name, src)
            continue
        shutil.copy2(src, samples_dir / src.name)
        log.info("Copied sample %s", src.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=None, help=f"Raw marks CSV (default: data/{RAW_MARKS})")
    args = parser.parse_args()

    setup_logging()
    s = get_settings()
    data_dir = s.resolve(s.paths.data_dir)
    raw = args.raw or data_dir / RAW_MARKS
    if not raw.exists():
        raise SystemExit(f"Raw teacher marks file not found: {raw}")
    anonymise_marks(raw, data_dir / s.dataset.teacher_marks_file)
    copy_samples(s.resolve(s.paths.pdf_dir), s.resolve(s.paths.samples_dir))


if __name__ == "__main__":
    main()
