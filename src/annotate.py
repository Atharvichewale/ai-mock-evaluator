"""Draw grading results onto the answer-sheet pages (Pillow).

Layout per page: the original (deskewed) page, a white side panel on the right with marks and
short correction notes, coloured brackets + tick/cross at each answer, and a header band.
Page 1's header holds the boxed total score. Handwriting is never covered by text.
"""

from __future__ import annotations

import logging
import textwrap
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.preprocess import PreparedPage
from src.schemas import NO_KEY_LABEL, QuestionResult, score_text

log = logging.getLogger(__name__)

GREEN, ORANGE, RED, AMBER = (22, 150, 60), (230, 130, 0), (210, 30, 30), (200, 150, 0)
INK, GREY = (30, 30, 30), (120, 120, 120)
COLORS = {"correct": GREEN, "partially correct": ORANGE, "wrong": RED, "needs review": AMBER}
FONT_CANDIDATES = ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "arial.ttf",
                   "C:/Windows/Fonts/arial.ttf")


@lru_cache(maxsize=16)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a TrueType font, falling back to Pillow's built-in scalable font."""
    names = [n.replace("Sans.ttf", "Sans-Bold.ttf").replace("arial.ttf", "arialbd.ttf") for n in FONT_CANDIDATES] \
        if bold else []
    for name in [*names, *FONT_CANDIDATES]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def f_note_header(unit: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return font(8 * unit)


def draw_tick(d: ImageDraw.ImageDraw, x: int, y: int, s: int, color: tuple[int, int, int], w: int) -> None:
    d.line([(x, y + s * 0.55), (x + s * 0.38, y + s), (x + s, y)], fill=color, width=w, joint="curve")


def draw_cross(d: ImageDraw.ImageDraw, x: int, y: int, s: int, color: tuple[int, int, int], w: int) -> None:
    d.line([(x, y), (x + s, y + s)], fill=color, width=w)
    d.line([(x + s, y), (x, y + s)], fill=color, width=w)


def draw_question_mark(d: ImageDraw.ImageDraw, x: int, y: int, s: int, color: tuple[int, int, int]) -> None:
    d.text((x + s // 2, y + s // 2), "?", font=font(int(s * 1.25), bold=True), fill=color, anchor="mm")


def draw_mark(d: ImageDraw.ImageDraw, status: str, x: int, y: int, s: int, w: int) -> None:
    """Green tick (correct), orange tick (partial), red cross (wrong), amber "?" (needs review)."""
    color = COLORS[status]
    if status == "needs review":
        draw_question_mark(d, x, y, s, color)
    elif status == "wrong":
        draw_cross(d, x, y, s, color, w)
    else:
        draw_tick(d, x, y, s, color, w)


def note_text(r: QuestionResult) -> str:
    """Short correction note shown next to an answer."""
    if r.needs_review:
        return "Needs manual review (not graded, not counted in the total)"
    if r.status == "correct":
        return ""
    if r.qtype == "mcq":  # one-liner: just the correct letter
        return ("Ans: " + r.mistakes[0].correction.replace("Correct answer: ", "").split()[0]) if r.mistakes else ""
    if not r.mistakes:
        return r.teacher_comment
    return r.mistakes[0].correction


def annotate_page(page: PreparedPage, results: list[QuestionResult], *, header: str,
                  total: float | None = None, max_total: float | None = None, pending: int = 0,
                  footer_note: str = "") -> Image.Image:
    """Render one annotated page."""
    src = page.display.convert("RGB")
    w, h = src.size
    unit = max(1, w // 400)                     # scale everything with page size
    panel_w, header_h = int(w * 0.36), int(h * 0.075)
    canvas = Image.new("RGB", (w + panel_w, h + header_h), "white")
    canvas.paste(src, (0, header_h))
    d = ImageDraw.Draw(canvas)

    f_note, f_mark, f_head = font(9 * unit), font(11 * unit, bold=True), font(13 * unit, bold=True)
    px = w + 6 * unit
    d.line([(w, header_h), (w, h + header_h)], fill=(200, 200, 200), width=unit)

    # Header band (+ total score box on the first page)
    d.rectangle([0, 0, w + panel_w, header_h - 1], fill=(246, 247, 250))
    d.text((12 * unit, header_h // 2 - (8 * unit if footer_note else 0)), header, font=f_head, fill=INK, anchor="lm")
    if footer_note:
        d.text((12 * unit, header_h // 2 + 10 * unit), footer_note[:110], font=f_note_header(unit), fill=GREY, anchor="lm")
    if total is not None and max_total:
        pct = 100 * total / max_total
        label = f"Total: {score_text(total, max_total, pending)}" + ("" if pending else f"  ({pct:.0f}%)")
        tw = d.textlength(label, font=f_head)
        bx1, by0, by1 = w + panel_w - 12 * unit, 8 * unit, header_h - 8 * unit
        bx0 = int(bx1 - tw - 24 * unit)
        color = AMBER if pending else GREEN if pct >= 60 else ORANGE if pct >= 40 else RED
        d.rounded_rectangle([bx0, by0, bx1, by1], radius=6 * unit, outline=color, width=3 * unit, fill="white")
        d.text(((bx0 + bx1) // 2, (by0 + by1) // 2), label, font=f_head, fill=color, anchor="mm")

    # Per-answer marks: bracket + tick/cross on the page, marks + note in the side panel.
    cursor = header_h
    line_h = int(f_note.size * 1.25) if hasattr(f_note, "size") else 12 * unit
    for r in sorted((r for r in results if r.box), key=lambda r: r.box.y0):  # type: ignore[union-attr]
        b = r.box
        assert b is not None
        color = COLORS[r.status]
        y0, y1 = b.y0 + header_h, b.y1 + header_h
        bx = min(w - 4 * unit, b.x1 + 6 * unit)
        d.line([(bx, y0), (bx, y1)], fill=color, width=2 * unit)                 # bracket
        s = min(18 * unit, max(10 * unit, (y1 - y0)))
        draw_mark(d, r.status, max(2 * unit, b.x0 - s - 4 * unit), y0, s, 3 * unit)  # tick/cross

        ny = max(y0, cursor)
        d.line([(bx, y0 + 4 * unit), (px - 2 * unit, ny + 6 * unit)], fill=color, width=unit)  # leader line
        label = (f"Q{r.question_no}  review" if r.needs_review
                 else f"Q{r.question_no}  {r.marks_awarded:g}/{r.max_marks:g}") + ("  *" if r.low_confidence else "")
        d.text((px, ny), label, font=f_mark, fill=color)
        note = note_text(r)
        if r.qtype == "mcq" and not r.needs_review:  # keep MCQs to a single line so 20 fit on one page
            if note:
                d.text((px + d.textlength(label, font=f_mark) + 8 * unit, ny + 2 * unit), note, font=f_note, fill=INK)
            ny += int(f_mark.size * 1.25) if hasattr(f_mark, "size") else 14 * unit
        else:
            ny += int(f_mark.size * 1.3) if hasattr(f_mark, "size") else 14 * unit
            if r.low_confidence:  # always say why this grade is less reliable
                d.text((px, ny), f"* {NO_KEY_LABEL}", font=f_note, fill=GREY)
                ny += line_h
            if note:
                chars = max(20, int((panel_w - 12 * unit) / (f_note.size * 0.52 if hasattr(f_note, "size") else 6)))
                wrapped = textwrap.wrap(note, chars)
                if len(wrapped) > 3:
                    wrapped = wrapped[:3]
                    wrapped[2] = wrapped[2][: chars - 1].rstrip() + "…"
                for ln in wrapped:
                    d.text((px, ny), ln, font=f_note, fill=INK)
                    ny += line_h
        cursor = ny + 4 * unit

    return canvas


def annotate_sheet(pages: list[PreparedPage], results: list[QuestionResult], out_dir: Path | str,
                   sheet_name: str) -> list[Path]:
    """Annotate every non-blank page and save PNGs (plus one combined PNG, returned last)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = sum(r.marks_awarded for r in results if not r.needs_review)
    max_total = sum(r.max_marks for r in results)
    pending = sum(r.needs_review for r in results)
    unplaced = [r for r in results if r.box is None]
    notes = []
    if any(r.low_confidence for r in results):
        notes.append(f"* {NO_KEY_LABEL} ({sum(r.low_confidence for r in results)} question(s))")
    if unplaced:
        notes.append("Not attempted / not found: " + ", ".join(f"Q{r.question_no}" for r in unplaced))
    missing_note = "   |   ".join(notes)

    paths: list[Path] = []
    images: list[Image.Image] = []
    shown = [p for p in pages if not p.is_blank] or pages[:1]
    for i, page in enumerate(shown):
        img = annotate_page(
            page, [r for r in results if r.page == page.index],
            header=f"{sheet_name}  -  page {page.index + 1}/{len(pages)}",
            total=total if i == 0 else None, max_total=max_total if i == 0 else None, pending=pending,
            footer_note=missing_note if i == 0 else "",
        )
        path = out_dir / f"{sheet_name}_page{page.index + 1}_annotated.png"
        img.save(path, compress_level=6)  # optimize=True cost ~2 s per page
        paths.append(path)
        images.append(img)

    # Combined image (pages stacked vertically, downscaled) for a single download.
    width = 1400
    scaled = [im.resize((width, int(im.height * width / im.width)), Image.Resampling.LANCZOS) for im in images]
    combined = Image.new("RGB", (width, sum(im.height for im in scaled)), "white")
    y = 0
    for im in scaled:
        combined.paste(im, (0, y))
        y += im.height
    combined_path = out_dir / f"{sheet_name}_annotated.png"
    combined.save(combined_path, compress_level=6)
    paths.append(combined_path)
    log.info("Saved %d annotated page(s) + combined image to %s", len(images), out_dir)
    return paths
