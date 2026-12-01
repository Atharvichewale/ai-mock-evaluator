"""Load answer sheets (PDF or image) and clean them up with OpenCV.

Two images are kept per page:
- `display`: the deskewed colour page, used for annotation (so OCR boxes line up), and
- `enhanced`: deskewed + denoised + contrast-fixed, sent to the VLM and OCR.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.config import PreprocessConfig

log = logging.getLogger(__name__)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
INK_THRESHOLD = 130  # grey level below which a pixel counts as pen ink (bleed-through is lighter)


@dataclass
class PreparedPage:
    """One page after preprocessing."""

    index: int
    display: Image.Image   # deskewed colour image (annotation canvas)
    enhanced: Image.Image  # cleaned image for VLM / OCR
    angle: float           # applied deskew rotation in degrees
    ink_ratio: float       # fraction of dark-ink pixels
    is_blank: bool


def load_pages(path: str | Path, max_side: int = 2339) -> list[Image.Image]:
    """Load a PDF (one image per page, via PyMuPDF) or a single image file as RGB images.

    Pages are rendered so the longest side is `max_side` px. (DPI is unreliable here:
    the dataset scans sit on oversized 24.8-inch PDF pages.) Large photos are downscaled too.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Answer sheet not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        import pymupdf

        pages: list[Image.Image] = []
        with pymupdf.open(path) as doc:
            if doc.page_count == 0:
                raise ValueError(f"PDF has no pages: {path}")
            for page in doc:
                zoom = max_side / max(page.rect.width, page.rect.height)
                pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
                pages.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
        return pages
    if suffix in IMAGE_EXTS:
        with Image.open(path) as im:
            im = im.convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return [im]
    raise ValueError(f"Unsupported file type '{suffix}'. Upload a PDF or an image ({', '.join(sorted(IMAGE_EXTS))}).")


def ink_ratio(gray: np.ndarray) -> float:
    """Fraction of pixels dark enough to be pen ink (ignores faint bleed-through)."""
    return float((gray < INK_THRESHOLD).mean())


def estimate_skew(gray: np.ndarray, max_angle: float = 5.0) -> float:
    """Estimate page skew in degrees from long near-horizontal lines / text rows.

    Uses a probabilistic Hough transform on the ink mask; returns 0 if unsure.
    """
    h, w = gray.shape
    scale = 1000 / max(h, w)
    small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    mask = (small < INK_THRESHOLD).astype(np.uint8) * 255
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1)))  # merge words into rows
    lines = cv2.HoughLinesP(mask, 1, np.pi / 720, threshold=80, minLineLength=small.shape[1] // 4, maxLineGap=10)
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in lines[:, 0]:
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(a) <= max_angle:
            angles.append(a)
    if len(angles) < 3:
        return 0.0
    return float(np.median(angles))


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotate around the centre, filling the border with white."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    border = (255, 255, 255) if img.ndim == 3 else 255
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=border)


def preprocess_page(img: Image.Image, cfg: PreprocessConfig, index: int = 0) -> PreparedPage:
    """Deskew, denoise and contrast-fix one page."""
    rgb = np.array(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    angle = 0.0
    if cfg.deskew:
        angle = estimate_skew(gray)
        if abs(angle) >= 0.2:
            rgb = rotate(rgb, angle)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    enhanced = gray
    if cfg.denoise:
        # Median filter removes scan speckle cheaply (~20 ms/page vs ~10 s for NL-means).
        enhanced = cv2.medianBlur(enhanced, 3)
    if cfg.contrast:
        enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(enhanced)
        # Push faint bleed-through towards white while keeping pen strokes dark.
        enhanced = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)

    ratio = ink_ratio(gray)
    blank = ratio < cfg.blank_page_ink_ratio
    log.debug("page %d: angle=%.2f ink=%.4f blank=%s", index, angle, ratio, blank)
    return PreparedPage(
        index=index,
        display=Image.fromarray(rgb),
        enhanced=Image.fromarray(cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)),
        angle=angle,
        ink_ratio=ratio,
        is_blank=blank,
    )


def prepare_sheet(path: str | Path, cfg: PreprocessConfig, max_side: int = 2339) -> list[PreparedPage]:
    """Load and preprocess every page of an answer sheet."""
    pages = [preprocess_page(p, cfg, i) for i, p in enumerate(load_pages(path, max_side))]
    log.info("Prepared %d page(s) from %s (%d blank)", len(pages), Path(path).name, sum(p.is_blank for p in pages))
    return pages
