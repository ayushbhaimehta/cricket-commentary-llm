"""Reads a score such as 112-2 by the shape of its digits, for score fonts Tesseract is poor at.

The 2026 West Indies board prints tall, narrow digits. Tesseract read 190 of 245 of them, mostly losing a thin 1 ("112-2" as
12-2), which hides balls. The shapes here come from that font alone. Learned on one of its two grounds and tried on the other,
all 245 were read right, no picture without a board was read, and none of 144 pictures of two 2022 boards: when any mark is not
one of the known digits the answer is None, and Tesseract reads the box as before.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

H, W = 24, 16
FAR, GAP = 0.45, 0.08  # how close a shape must be to a known digit, and how much closer than to any other


@lru_cache(None)
def _bank() -> tuple[np.ndarray, np.ndarray]:
    with np.load(Path(__file__).with_name("score_digits.npz"), allow_pickle=False) as z:
        return z["shapes"].astype("float32"), z["digit"].astype(int)


def _marks(g: np.ndarray) -> list[np.ndarray | None] | None:
    """The marks in the box from left to right: a digit's shape, or None for the dash. No list if it does not look like a score."""
    import cv2

    s = 48 / max(1, g.shape[0])
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    lo, hi = np.percentile(g, (5, 97))
    if hi - lo < 60:
        return None
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    light = (b > 0).mean() < 0.5
    ink, face, ground = (b > 0, g, lo) if light else (b == 0, 255 - g, 255 - hi)
    _, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype("uint8"), connectivity=8)
    found = sorted((x, y, w, h, a, i) for i, (x, y, w, h, a) in enumerate(st) if i and a >= 14 and h > 3 and w < 0.8 * g.shape[1])
    top = max((h for _, _, _, h, _, _ in found), default=0)
    if top < 20:
        return None
    out: list[np.ndarray | None] = []
    for x, y, w, h, a, i in found:
        if h > 0.8 * top and 0.12 * top < w < 0.95 * top:
            im = np.where(lab[y:y + h, x:x + w] == i, face[y:y + h, x:x + w], ground).astype("float32")
            v = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
            v = v - v.mean()
            out.append(np.r_[v.ravel() / max(float(np.linalg.norm(v)), 1e-3), 1.2 * w / h])
        elif h < 0.45 * top and w > 0.8 * h and 0.25 * g.shape[0] < y + h / 2 < 0.8 * g.shape[0]:
            out.append(None)
        elif a > 0.02 * top * top:
            return None
    return out


def read_score(gray: np.ndarray) -> str | None:
    """'112-2', or None unless every mark is surely one of the known digits, with one dash between them."""
    marks = _marks(gray)
    if not marks or sum(m is None for m in marks) != 1 or marks[0] is None or marks[-1] is None or len(marks) > 6:
        return None
    shapes, digit = _bank()
    out = ""
    for m in marks:
        if m is None:
            out += "-"
            continue
        d = np.linalg.norm(shapes - m, axis=1)
        near = np.array([d[digit == c].min() for c in range(10)])
        first, second = np.argsort(near)[:2]
        if near[first] > FAR or near[second] - near[first] < GAP:
            return None
        out += str(first)
    return out
