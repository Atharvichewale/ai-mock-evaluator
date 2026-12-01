"""Helpers that fake a phone photo of an answer sheet (for tests and demos)."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def make_phone_photo(page: Image.Image, size: tuple[int, int] = (2400, 3200), shadow: bool = True) -> Image.Image:
    """Place a page on a dark table at an angle (perspective) with an uneven shadow.

    Returns the photo; the page corners in the photo are roughly 8-20% inside each edge.
    """
    w, h = size
    src = np.array(page.convert("RGB"))
    ph, pw = src.shape[:2]
    # Dark, slightly textured table
    rng = np.random.default_rng(0)
    table = (rng.normal(70, 8, (h, w, 3))).clip(0, 255).astype(np.uint8)
    table = cv2.GaussianBlur(table, (7, 7), 0)
    corners_src = np.float32([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]])
    corners_dst = np.float32([[0.16 * w, 0.10 * h], [0.88 * w, 0.14 * h], [0.92 * w, 0.92 * h], [0.10 * w, 0.88 * h]])
    m = cv2.getPerspectiveTransform(corners_src, corners_dst)
    warped = cv2.warpPerspective(src, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), m, (w, h)) > 0
    photo = table.copy()
    photo[mask] = warped[mask]
    if shadow:  # darken towards the bottom-right like a hand/phone shadow
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        light = 1.0 - 0.45 * np.clip((xx / w + yy / h - 0.8), 0, 1)
        photo = (photo.astype(np.float32) * light[..., None]).clip(0, 255).astype(np.uint8)
    return Image.fromarray(photo)
