"""Load answer sheets (PDF, scan or phone photo) and clean them up with OpenCV.

Steps per page (each can be switched off in config.yaml -> preprocess):
1. EXIF orientation (phone photos) and downscaling of very large images  [load_pages]
2. Perspective correction: find the paper's 4 corners and warp it flat   [photos]
3. Rotation: EXIF + optional trained orientation classifier (`orientation_fn`, 0/90/180/270)
4. Shadow / uneven-lighting removal (only when the background is uneven)
5. Deskew (small angles), median denoise, CLAHE contrast

Two images are kept per page:
- `display`: the flattened colour page, used for annotation (so OCR boxes line up), and
- `enhanced`: the cleaned greyscale page, sent to the VLM and OCR.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.config import PreprocessConfig

log = logging.getLogger(__name__)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".heic", ".heif"}
INK_THRESHOLD = 130  # grey level below which a pixel counts as pen ink (bleed-through is lighter)

try:  # HEIC/HEIF (iPhone photos) support is optional
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_OK = True
except ImportError:  # pragma: no cover - depends on the environment
    HEIF_OK = False


@dataclass
class PreparedPage:
    """One page after preprocessing."""

    index: int
    display: Image.Image   # flattened colour image (annotation canvas)
    enhanced: Image.Image  # cleaned image for VLM / OCR
    angle: float           # applied deskew rotation in degrees
    ink_ratio: float       # fraction of dark-ink pixels
    is_blank: bool
    warped: bool = False         # perspective-corrected
    rotated: int = 0             # 0 / 90 / 180 / 270 degrees applied
    shadow_removed: bool = False


# ------------------------------------------------------------------ loading
def load_pages(path: str | Path, max_side: int = 2339) -> list[Image.Image]:
    """Load a PDF (one image per page, via PyMuPDF) or an image file as RGB images.

    PDF pages are rendered so the longest side is `max_side` px (DPI is unreliable: the dataset
    scans sit on oversized 24.8-inch pages). Images get their EXIF rotation applied and are
    downscaled to `max_side` (a 12 MP phone photo becomes ~2.3k px).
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
    if suffix in {".heic", ".heif"} and not HEIF_OK:
        raise ValueError("HEIC/HEIF images need the 'pillow-heif' package (pip install pillow-heif).")
    if suffix in IMAGE_EXTS:
        try:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")  # phone photos store rotation in EXIF
        except OSError as exc:
            raise ValueError(f"Could not read image {path.name}: {exc}") from exc
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return [im]
    raise ValueError(f"Unsupported file type '{suffix}'. Upload a PDF or an image ({', '.join(sorted(IMAGE_EXTS))}).")


# ---------------------------------------------------------- photo corrections
def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def find_page_quad(gray: np.ndarray, min_area: float = 0.2, max_area: float = 0.95) -> np.ndarray | None:
    """Find the paper's 4 corners in a photo (bright page on a darker background).

    Returns None when no convincing page outline exists (e.g. a flat scan that is all page).
    """
    h, w = gray.shape
    scale = 800 / max(h, w)
    small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))  # fill text
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    ratio = cv2.contourArea(c) / float(small.shape[0] * small.shape[1])
    if not (min_area <= ratio <= max_area):
        return None
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.05, 0.08):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return _order_corners(approx) / scale
    return None


def warp_to_page(rgb: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Perspective-warp the quadrilateral to a flat, upright rectangle."""
    tl, tr, br, bl = quad
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    # Perspective foreshortening squashes the page; snap to A4 proportions when close to it.
    a4 = 2 ** 0.5
    ratio = height / max(width, 1)
    if abs(ratio - a4) / a4 < 0.15:
        height = int(width * a4)
    elif abs(1 / ratio - a4) / a4 < 0.15:  # landscape page
        width = int(height * a4)
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(rgb, m, (width, height), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))


def background(gray: np.ndarray) -> np.ndarray:
    """Estimate the paper background (lighting) by removing the ink with a large close + blur."""
    h, w = gray.shape
    k = max(15, (min(h, w) // 40) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    return cv2.medianBlur(bg, 21)


def lighting_unevenness(gray: np.ndarray) -> float:
    """Relative spread of the background brightness (0 = perfectly even scan)."""
    bg = background(gray).astype(np.float32)
    hi = float(np.percentile(bg, 95)) or 1.0
    return (hi - float(np.percentile(bg, 5))) / hi


def remove_shadows(rgb: np.ndarray) -> np.ndarray:
    """Divide each channel by its estimated background so shadows/gradients become white paper."""
    out = []
    for ch in cv2.split(rgb):
        bg = background(ch).astype(np.float32) + 1.0
        norm = np.clip(ch.astype(np.float32) / bg * 255.0, 0, 255)
        out.append(norm.astype(np.uint8))
    return cv2.merge(out)


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotate around the centre by a small angle, filling the border with white."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    border = (255, 255, 255) if img.ndim == 3 else 255
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=border)


def ink_ratio(gray: np.ndarray) -> float:
    """Fraction of pixels dark enough to be pen ink (ignores faint bleed-through)."""
    return float((gray < INK_THRESHOLD).mean())


def estimate_skew(gray: np.ndarray, max_angle: float = 5.0) -> float:
    """Estimate page skew in degrees from near-horizontal text rows (Hough); 0 if unsure."""
    h, w = gray.shape
    scale = 1000 / max(h, w)
    small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    mask = (small < INK_THRESHOLD).astype(np.uint8) * 255
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1)))  # merge words into rows
    lines = cv2.HoughLinesP(mask, 1, np.pi / 720, threshold=80, minLineLength=small.shape[1] // 4, maxLineGap=10)
    if lines is None:
        return 0.0
    angles = [a for x1, y1, x2, y2 in lines[:, 0]
              if abs(a := float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))) <= max_angle]
    return float(np.median(angles)) if len(angles) >= 3 else 0.0


# ------------------------------------------------------------------- main
OrientationFn = Callable[[np.ndarray], int]  # returns clockwise degrees needed to make the page upright


def preprocess_page(img: Image.Image, cfg: PreprocessConfig, index: int = 0,
                    orientation_fn: OrientationFn | None = None) -> PreparedPage:
    """Flatten, orient, de-shadow, deskew, denoise and contrast-fix one page."""
    rgb = np.array(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    warped, rotated, shadow = False, 0, False

    # Blank / bleed-through-only pages: skip all further work (they are never sent to a model).
    early_ratio = ink_ratio(gray)
    if early_ratio < cfg.blank_page_ink_ratio and find_page_quad(gray) is None:
        im = Image.fromarray(rgb)
        return PreparedPage(index=index, display=im, enhanced=im, angle=0.0, ink_ratio=early_ratio, is_blank=True)

    if cfg.perspective and (quad := find_page_quad(gray)) is not None:
        rgb = warp_to_page(rgb, quad)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        warped = True

    if cfg.shadow_removal and lighting_unevenness(gray) > cfg.shadow_threshold:
        rgb = remove_shadows(rgb)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        shadow = True

    # Coarse rotation: EXIF is already applied in load_pages; a trained orientation classifier
    # (PaddleOCR, real mode) handles 90/180/270. Simple ink-profile heuristics were tested on the
    # dataset and were wrong too often on messy handwriting, so none is used.
    if cfg.rotation and orientation_fn is not None:
        rotated = orientation_fn(rgb) % 360
        if rotated in (90, 180, 270):
            code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rotated]
            rgb = cv2.rotate(rgb, code)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        else:
            rotated = 0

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
    log.debug("page %d: warped=%s shadow=%s rotated=%d angle=%.2f ink=%.4f blank=%s",
              index, warped, shadow, rotated, angle, ratio, blank)
    return PreparedPage(
        index=index, display=Image.fromarray(rgb),
        enhanced=Image.fromarray(cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)),
        angle=angle, ink_ratio=ratio, is_blank=blank, warped=warped, rotated=rotated, shadow_removed=shadow,
    )


def prepare_sheet(path: str | Path | list[str] | list[Path], cfg: PreprocessConfig, max_side: int = 2339,
                  orientation_fn: OrientationFn | None = None) -> list[PreparedPage]:
    """Load and preprocess every page of an answer sheet.

    `path` is one PDF/image, or a list of files that are the pages of ONE sheet (e.g. several phone
    photos, or a PDF followed by an extra photo), in that order.
    """
    paths = [Path(p) for p in (path if isinstance(path, (list, tuple)) else [path])]
    raw = [img for p in paths for img in load_pages(p, max_side)]
    pages = [preprocess_page(p, cfg, i, orientation_fn) for i, p in enumerate(raw)]
    log.info("Prepared %d page(s) from %s (%d blank, %d flattened, %d de-shadowed, %d rotated)",
             len(pages), ", ".join(p.name for p in paths), sum(p.is_blank for p in pages), sum(p.warped for p in pages),
             sum(p.shadow_removed for p in pages), sum(p.rotated != 0 for p in pages))
    return pages
