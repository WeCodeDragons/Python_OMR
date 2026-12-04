#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OMR Sheet Reader -> JSON + TXT
==============================
Complete, modular pipeline for scanned OMR answer sheets:

  1. Detect 6 solid black circular fiducials (corners of top / middle / bottom
     sections) plus the black timing bars on the left/right edges, estimate a
     homography and warp the sheet to a FIXED canvas (default 1000 x 2400).
  2. Red-channel dropout (cv2.split(img)[2]) so red/pink printed boxes and empty
     bubble outlines vanish; only black ink (filled bubbles, handwriting,
     serial number, barcode) survives Otsu thresholding.
  3. Read vertical digit bubble grids (digits 0-9 top-to-bottom) AND horizontal
     MCQ bubble grids (questions top-to-bottom, choices A/B/C/D left-to-right),
     automatically handling GUI templates where cols=30, rows=4 on vertical ROIs,
     and saving each question's serial number (1..150) -> choice (A/B/C/D).
  4. Decode barcodes/QR codes (pyzbar, OpenCV BarcodeDetector, plus a built-in
     pure-Python Code 128 decoder fallback).
  5. OCR (easyocr or paddleocr) for printed/handwritten boxes with hw_roi.
  6. Write a pipe-delimited TXT summary and an annotated debug image with green
     boxes (accepted) and red boxes (flagged errors). A JSON object is available
     when --json-output is supplied or printed to stdout.

INSTALL
-------
    py -3 -m pip install opencv-python numpy pyzbar
    py -3 -m pip install easyocr          # OCR backend 1 (default)
    # or: py -3 -m pip install paddleocr  # OCR backend 2; then use --ocr-backend paddleocr
    # OCR is OPTIONAL: use --ocr-backend none to skip it entirely.

USAGE
-----
    py -3 omr_sheet_reader.py ans/Code_Generated_Image.png ^
        --template omr_template_mcq1_2.json --target-size 1275 1650 ^
        --ocr-backend none --json-output omr_results.json --calibration
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

try:
    from pyzbar.pyzbar import decode as pyzbar_decode
except Exception as exc:  # pyzbar can raise OSError when zbar DLL is missing
    pyzbar_decode = None
    PYZBAR_ERROR = str(exc)
else:
    PYZBAR_ERROR = ""


# ===========================================================================
# 0. CONFIGURATION - calibrated ROIs (x, y, w, h) for 1000x2400 warped sheet
# ===========================================================================

TARGET_SIZE = (1000, 2400)       # (width, height) of the normalized page
FILL_THRESHOLD = 0.25            # main fill-ratio threshold; configurable via CLI
PARTIAL_THRESHOLD = 0.14         # faint marks need this + a clear lead over runners-up
PARTIAL_DOMINANCE = 1.15         # best_ratio must beat 2nd-best by this factor
# Continuous ink-darkness score (red channel) catches faint/partial pencil marks
# that Otsu binary thresholding can miss entirely.
PARTIAL_INK_MIN = 0.10           # minimum mean darkness (0=white, 1=black)
PARTIAL_INK_DOMINANCE = 1.15     # ink score must beat runner-up by this factor
PARTIAL_INK_GAP = 0.04           # ...or by this absolute amount
# How to treat a digit/question position with more than one filled bubble.
# "darkest" accepts the darkest one; "unique" flags the position for review.
MULTI_BUBBLE_MODE = "darkest"
MULTI_BUBBLE_CHOICES = ("darkest", "unique")
CELL_PAD = 0.08                  # sample inner 84% of each bubble cell
DIGITS = "0123456789"

# Canonical (warped page) positions of the four extreme fiducials.
FIDUCIAL_LAYOUT = {
    "top_left":     (0.143, 0.123),
    "top_right":    (0.858, 0.123),
    "bottom_left":  (0.143, 0.878),
    "bottom_right": (0.858, 0.878),
}

# Expected positions of all six dots in the RAW scan (fractions of image size).
FIDUCIAL_SOURCE_LAYOUT = {
    "top_left":     (0.143, 0.130),
    "top_right":    (0.858, 0.130),
    "mid_left":     (0.143, 0.360),
    "mid_right":    (0.858, 0.360),
    "bottom_left":  (0.143, 0.878),
    "bottom_right": (0.858, 0.878),
}

# Default ROIs on the 1000x2400 warped canvas: (x, y, w, h).
DEFAULT_BARCODE_ROI = (490, 1540, 355, 510)

ALL_DIGITS: Set[int] = set(range(10))
HUNDREDS: Set[int] = {0, 1}


@dataclass
class FieldSpec:
    key: str
    name: str
    roi: Optional[Tuple[int, int, int, int]]          # OMR grid (x, y, w, h); None = no bubble grid
    cols: int                                          # physical X-axis columns in grid
    hw_roi: Optional[Tuple[int, int, int, int]] = None  # OCR / handwritten-entry ROI
    rows: int = 10                                     # physical Y-axis rows in grid
    valid_digits: Optional[List[Set[int]]] = None
    # None -> use the template-wide setting; bool -> whole field;
    # list[bool] -> one setting per item/question.
    multi_bubble_allowed: Optional[Any] = None
    is_printed: bool = False                           # True if this field is OCR-only printed text
    orientation: str = "vertical"                      # "vertical" (cols=items, rows=options) or "horizontal" (rows=questions, cols=options)
    choices: str = "0123456789"                        # option labels (e.g. "ABCD" or "0123456789")
    start_question: int = 1                            # starting serial number for MCQ blocks


# Built-in fallback for the original 1000x2400 sheet. Used only when no
# --template is supplied; every real deployment should supply a designer JSON.
DEFAULT_FIELDS: List[FieldSpec] = [
    FieldSpec("printed_serial", "Serial No. (top-left printed)", None, 0,
              hw_roi=(8, 48, 175, 55), is_printed=True),
    FieldSpec("answer_book_code", "Answer Book Code No.",
              (160, 331, 316, 499), 6, hw_roi=(160, 247, 316, 80)),
    FieldSpec("subject_code", "Subject Code",
              (510, 331, 316, 499), 6, hw_roi=(510, 247, 316, 80)),
    FieldSpec("marks_examiner", "Total Marks (Examiner)",
              (270, 960, 158, 499), 3, hw_roi=(270, 880, 158, 77),
              valid_digits=[HUNDREDS, ALL_DIGITS, ALL_DIGITS]),
    FieldSpec("marks_checking_asst", "Total Marks (Checking Asst.)",
              (620, 960, 158, 499), 3, hw_roi=(620, 880, 158, 77),
              valid_digits=[HUNDREDS, ALL_DIGITS, ALL_DIGITS]),
    FieldSpec("examiner_id", "Examiner ID",
              (160, 1589, 264, 499), 5, hw_roi=(160, 1509, 264, 77)),
]


# ===========================================================================
# 1. GEOMETRY: fiducial detection, timing bars, homography, deskew/crop
# ===========================================================================

def order_points(pts: np.ndarray) -> np.ndarray:
    """Return 4 points ordered [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    return np.array([pts[np.argmin(s)], pts[np.argmin(diff)],
                     pts[np.argmax(s)], pts[np.argmax(diff)]], dtype="float32")


def _normalize_points(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize points (centroid at origin, mean distance sqrt(2)) for stable DLT."""
    pts = np.asarray(pts, dtype=np.float64)
    centroid = pts.mean(axis=0)
    mean_dist = np.linalg.norm(pts - centroid, axis=1).mean()
    scale = np.sqrt(2.0) / max(mean_dist, 1e-6)
    T = np.array([[scale, 0.0, -scale * centroid[0]],
                  [0.0, scale, -scale * centroid[1]],
                  [0.0, 0.0, 1.0]])
    homogeneous = np.hstack([pts, np.ones((len(pts), 1))])
    return (T @ homogeneous.T).T[:, :2], T


def estimate_homography(src_pts: Sequence, dst_pts: Sequence) -> np.ndarray:
    """Least-squares homography (DLT + SVD) from N >= 4 point correspondences."""
    if len(src_pts) < 4 or len(src_pts) != len(dst_pts):
        raise ValueError("Need at least 4 matching source/destination points")
    src_n, T = _normalize_points(np.asarray(src_pts))
    dst_n, U = _normalize_points(np.asarray(dst_pts))

    A = np.zeros((2 * len(src_n), 9), dtype=np.float64)
    for i, ((x, y), (u, v)) in enumerate(zip(src_n, dst_n)):
        A[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y, -u]
        A[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y, -v]

    _, _, Vt = np.linalg.svd(A)
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(U) @ Hn @ T
    return H / H[2, 2]


def detect_fiducials(gray: np.ndarray) -> List[Dict[str, Any]]:
    """Find solid black circular dots by area + circularity + squareness."""
    h, w = gray.shape
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bw = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    min_area, max_area = 0.00015 * h * w, 0.006 * h * w
    candidates: List[Dict[str, Any]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not (min_area <= area <= max_area):
            continue
        x, y, bw_, bh_ = cv2.boundingRect(contour)
        aspect = bw_ / max(bh_, 1)
        if not (0.70 <= aspect <= 1.30):          # rejects thin timing bars
            continue
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter else 0
        if circularity < 0.62:                    # rejects rectangles/barcode bars
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        if radius < 4:
            continue
        candidates.append({"center": (float(cx), float(cy)),
                           "radius": float(radius), "area": float(area)})

    candidates.sort(key=lambda d: -d["area"])
    kept: List[Dict[str, Any]] = []
    for cand in candidates:
        if all(np.hypot(cand["center"][0] - k["center"][0],
                        cand["center"][1] - k["center"][1])
               > max(cand["radius"], k["radius"]) * 1.5 for k in kept):
            kept.append(cand)
    return kept


def map_fiducials(candidates: List[Dict[str, Any]],
                  image_shape: Tuple[int, int]) -> Dict[str, Dict[str, Any]]:
    """Assign detected circles to the 6 known fiducial slots by expected position."""
    h, w = image_shape[:2]
    if not candidates:
        return {}

    used: Set[int] = set()
    mapping: Dict[str, Dict[str, Any]] = {}
    order = ("top_left", "top_right", "bottom_left", "bottom_right",
             "mid_left", "mid_right")
    for key in order:
        fx, fy = FIDUCIAL_SOURCE_LAYOUT[key]
        ex_x, ex_y = fx * w, fy * h
        tol_x, tol_y = 0.07 * w, 0.06 * h
        best_idx, best_score = -1, float("inf")
        for i, dot in enumerate(candidates):
            if i in used:
                continue
            cx, cy = dot["center"]
            dx, dy = abs(cx - ex_x), abs(cy - ex_y)
            if dx > tol_x or dy > tol_y:
                continue
            score = (dx / tol_x) ** 2 + (dy / tol_y) ** 2
            if score < best_score:
                best_idx, best_score = i, score
        if best_idx >= 0 and best_score <= 1.0:
            mapping[key] = candidates[best_idx]
            used.add(best_idx)
    return mapping


def refine_fiducials_from_expected(gray: np.ndarray,
                                   mapping: Dict[str, Dict[str, Any]]
                                   ) -> Dict[str, Dict[str, Any]]:
    """Recover dots that Otsu/contour filtering missed."""
    h, w = gray.shape
    for key, (fx, fy) in FIDUCIAL_SOURCE_LAYOUT.items():
        if key in mapping:
            continue
        ex, ey = int(round(fx * w)), int(round(fy * h))
        radius = max(22, int(0.025 * min(h, w)))
        x1, y1 = max(0, ex - radius), max(0, ey - radius)
        x2, y2 = min(w, ex + radius), min(h, ey + radius)
        window = gray[y1:y2, x1:x2]
        if window.size == 0:
            continue
        _, bw = cv2.threshold(window, 150, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best: Optional[Dict[str, Any]] = None
        for contour in contours:
            area = cv2.contourArea(contour)
            if not (180 <= area <= 2500):
                continue
            moments = cv2.moments(contour)
            if moments["m00"] <= 0:
                continue
            cx = moments["m10"] / moments["m00"] + x1
            cy = moments["m01"] / moments["m00"] + y1
            if abs(cx - ex) > radius * 0.8 or abs(cy - ey) > radius * 0.8:
                continue
            bx, by, bw_, bh_ = cv2.boundingRect(contour)
            if not (0.60 <= bw_ / max(bh_, 1) <= 1.60):
                continue
            if best is None or area > best["area"]:
                best = {"center": (float(cx), float(cy)),
                        "radius": float(max(bw_, bh_) / 2.0), "area": float(area)}
        if best is not None:
            mapping[key] = best
    return mapping


def detect_timing_bars(gray: np.ndarray) -> List[Dict[str, Any]]:
    """Detect the thin black timing bars along the left and right page edges."""
    h, w = gray.shape
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    bars: List[Dict[str, Any]] = []
    for contour in contours:
        x, y, bw_, bh_ = cv2.boundingRect(contour)
        cx = x + bw_ / 2.0
        if bh_ < 0.03 * h or bw_ > max(8, 0.012 * w) or bh_ / max(bw_, 1) < 4:
            continue
        if cx < 0.20 * w:
            side = "left"
        elif cx > 0.80 * w:
            side = "right"
        else:
            continue
        bars.append({"side": side, "center": (float(cx), float(y + bh_ / 2.0)),
                     "bbox": (int(x), int(y), int(bw_), int(bh_))})
    return bars


def align_sheet(image: np.ndarray, target_size: Tuple[int, int],
                debug: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Deskew + perspective-correct + crop to a fixed-size normalized canvas."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    tw, th = target_size

    dots = detect_fiducials(gray)
    fid_map = map_fiducials(dots, gray.shape)
    fid_map = refine_fiducials_from_expected(gray, fid_map)
    bars = detect_timing_bars(gray)
    if debug is not None:
        for d in dots:
            cv2.circle(debug, tuple(int(v) for v in d["center"]),
                       max(3, int(d["radius"])), (255, 255, 0), 2)
        for b in bars:
            cv2.rectangle(debug, b["bbox"], (255, 0, 255), 1)

    pairs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    corner_keys = ("top_left", "top_right", "bottom_right", "bottom_left")
    H0: Optional[np.ndarray] = None

    if all(key in fid_map for key in corner_keys):
        src = np.float32([fid_map[k]["center"] for k in corner_keys])
        dst = np.float32([[FIDUCIAL_LAYOUT[k][0] * tw, FIDUCIAL_LAYOUT[k][1] * th]
                          for k in corner_keys])
        H0 = cv2.getPerspectiveTransform(src, dst)
        pairs.extend(zip([fid_map[k]["center"] for k in corner_keys],
                         [(float(p[0]), float(p[1])) for p in dst]))

        for key in ("mid_left", "mid_right"):
            if key in fid_map:
                cx, cy = fid_map[key]["center"]
                mapped = cv2.perspectiveTransform(
                    np.float32([[[cx, cy]]]), H0)[0][0]
                pairs.append(((cx, cy), (float(mapped[0]), float(mapped[1]))))

    if len(pairs) >= 4:
        method = f"{len(pairs)}-fiducial homography (corners + derived mid dots)"
        H = estimate_homography([p[0] for p in pairs], [p[1] for p in pairs]) if len(pairs) > 4 else H0
    else:
        method = "full-frame fallback (fiducials incomplete)"
        h, w = gray.shape
        src = order_points(np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]))
        dst = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype="float32")
        H = cv2.getPerspectiveTransform(src, dst)

    warped = cv2.warpPerspective(image, H, (tw, th), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    info = {
        "method": method,
        "fiducials_detected": len(dots),
        "fiducials_used": len(pairs),
        "fiducial_centers": [[round(v, 1) for v in d["center"]] for d in dots],
        "timing_bars_detected": len(bars),
        "target_size": [tw, th],
        "homography": [[round(float(v), 6) for v in row] for row in H],
    }
    return warped, info


# ===========================================================================
# 2. COLOR DROPOUT: isolate black ink with the RED channel
# ===========================================================================

def isolate_black_ink(warped: np.ndarray) -> np.ndarray:
    """
    In BGR, channel index 2 is RED. Red/pink printed grid lines and empty
    bubble outlines are BRIGHT in this channel, so they disappear; black ink
    stays dark and becomes white after inverted Otsu thresholding.
    """
    red_channel = cv2.split(warped)[2]
    blurred = cv2.GaussianBlur(red_channel, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)


# ===========================================================================
# 3. OMR BUBBLE GRID READER (vertical digit grids & horizontal MCQ grids)
# ===========================================================================

@dataclass
class ColumnRead:
    digit: Optional[str]                 # accepted digit/choice (None if flagged)
    candidate_digit: str                 # densest bubble even when flagged
    fill_ratio: float
    status: str
    ratios: List[float]
    boxes: List[Optional[Tuple[int, int, int, int]]]
    ink_score: float = 0.0
    ink_scores: Optional[List[float]] = None


def _refine_grid_x_bounds(warped: np.ndarray, roi: Tuple[int, int, int, int],
                          cols: int) -> Tuple[int, int]:
    """
    Snap the horizontal left/right bounds of a bubble grid using the printed
    red/pink vertical border lines (visible in the GREEN channel) so columns
    never drift off-center even if a scan is slightly stretched.
    """
    x, y, w, h = roi
    img_h, img_w = warped.shape[:2]
    margin = 24
    sx1 = max(0, x - margin)
    sx2 = min(img_w, x + w + margin)
    sy1 = max(0, y)
    sy2 = min(img_h, y + h)
    if sx2 <= sx1 or sy2 <= sy1:
        return x, x + w

    green = warped[sy1:sy2, sx1:sx2, 1].astype(np.float32)
    red = warped[sy1:sy2, sx1:sx2, 2].astype(np.float32)
    pink_ink = np.clip(red - green, 0, 255)

    line_strength = np.percentile(pink_ink, 75, axis=0)
    smooth = np.convolve(line_strength, np.ones(3) / 3.0, mode="same")

    l_start = max(0, (x - sx1) - 20)
    l_end = min(len(smooth), (x - sx1) + 20)
    snapped_x1 = (sx1 + l_start + int(np.argmax(smooth[l_start:l_end]))
                  if l_end > l_start else x)

    r_start = max(0, (x + w - sx1) - 20)
    r_end = min(len(smooth), (x + w - sx1) + 20)
    snapped_x2 = (sx1 + r_start + int(np.argmax(smooth[r_start:r_end]))
                  if r_end > r_start else (x + w))

    refined_w = snapped_x2 - snapped_x1
    if 0.92 * w <= refined_w <= 1.08 * w:
        return snapped_x1, snapped_x2
    return x, x + w


def _find_column_centers(warped: np.ndarray, x: int, y: int, w: int, h: int,
                         cols: int) -> List[Tuple[float, float]]:
    """
    Determine exact (x_left, x_right) span for each column using the printed
    vertical column dividers inside the grid, falling back to uniform division.
    """
    cell_w = w / float(cols)
    default_spans = [(x + c * cell_w, x + (c + 1) * cell_w) for c in range(cols)]
    img_h, img_w = warped.shape[:2]
    if x < 0 or y < 0 or x + w > img_w or y + h > img_h or cols <= 1:
        return default_spans

    green = warped[y:y + h, x:x + w, 1].astype(np.float32)
    red = warped[y:y + h, x:x + w, 2].astype(np.float32)
    pink_ink = np.clip(red - green, 0, 255)
    divider_profile = np.percentile(pink_ink, 75, axis=0)
    smooth = np.convolve(divider_profile, np.ones(3) / 3.0, mode="same")

    edges: List[float] = [float(x)]
    for c in range(1, cols):
        expected = c * cell_w
        lo = max(1, int(round(expected - cell_w * 0.22)))
        hi = min(w - 1, int(round(expected + cell_w * 0.22)))
        if hi > lo and np.max(smooth[lo:hi]) > np.median(smooth) * 1.15:
            peak = lo + int(np.argmax(smooth[lo:hi]))
            edges.append(float(x + peak))
        else:
            edges.append(float(x + expected))
    edges.append(float(x + w))

    spans = [(edges[c], edges[c + 1]) for c in range(cols)]
    if any((xr - xl) < 0.72 * cell_w or (xr - xl) > 1.28 * cell_w for xl, xr in spans):
        return default_spans
    return spans


def _find_row_centers(binary: np.ndarray, warped: Optional[np.ndarray],
                      x: int, y: int, w: int, h: int,
                      rows: int, cols: int) -> List[Tuple[float, float]]:
    """
    Snap the vertical row spans of a bubble grid to the actual filled bubbles.
    Falls back to a uniform split when there is not enough ink evidence.
    """
    cell_h = h / float(rows)
    uniform = [(y + r * cell_h, y + (r + 1) * cell_h) for r in range(rows)]
    if (warped is None or rows <= 1 or cols <= 0 or w <= 0 or h <= 0 or
            x < 0 or y < 0 or x + w > binary.shape[1] or y + h > binary.shape[0]):
        return uniform

    roi = binary[y:y + h, x:x + w]
    count, _labels, stats, centres = cv2.connectedComponentsWithStats(roi, 8)
    cell_w = w / float(cols)
    min_area = max(80.0, 0.18 * cell_w * cell_h)
    ys: List[float] = []
    for i in range(1, count):
        area = float(stats[i, cv2.CC_STAT_AREA])
        bw = float(stats[i, cv2.CC_STAT_WIDTH])
        bh = float(stats[i, cv2.CC_STAT_HEIGHT])
        if area < min_area or bw > 2.2 * cell_w or bh > 1.8 * cell_h:
            continue
        cy = float(centres[i][1])
        if 0 <= cy < h:
            ys.append(cy)
    if not ys:
        return uniform

    best: Optional[Tuple[float, float, float, float]] = None
    for period in np.arange(0.60 * cell_h, 1.4501 * cell_h, 0.25):
        phases = {round(0.5 * cell_h * 4) / 4.0}
        for cy in ys:
            for row in range(rows):
                candidate = cy - row * period
                if -2.0 * period <= candidate <= 4.0 * period:
                    phases.add(round(candidate * 4) / 4.0)

        period_best: Optional[Tuple[float, float, float, float]] = None
        for phase in phases:
            residuals: List[float] = []
            valid = True
            for cy in ys:
                row = int(round((cy - phase) / period))
                if row < 0 or row >= rows:
                    valid = False
                    break
                residuals.append(cy - (phase + row * period))
            if not valid:
                continue
            rms = float(np.sqrt(np.mean(np.square(residuals))))
            first_edge = phase - period / 2.0
            last_edge = first_edge + rows * period
            coverage = abs(first_edge) + abs(h - last_edge)
            if len(ys) < 2:
                coverage += 3.0 * abs(phase - 0.5 * cell_h)
            phase_score = rms + 0.1 * coverage
            phase_key = (round(phase_score, 1), -phase)
            if (period_best is None or
                    phase_key < (round(period_best[3], 1), -period_best[2])):
                period_best = (rms, coverage, float(phase), phase_score)
        if period_best is None:
            continue
        rms, _coverage, phase, _phase_score = period_best
        score = rms + 0.4 * abs(period - cell_h)
        if best is None or score < best[2]:
            best = (float(period), phase, score, rms)

    if best is None or best[3] > max(5.0, 0.12 * cell_h):
        return uniform
    period, phase, _score, _rms = best
    edges = [phase - period / 2.0 + k * period for k in range(rows + 1)]
    if edges[0] < -1.5 * period or edges[0] > 0.6 * h or edges[-1] < 0.4 * h:
        return uniform
    return [(y + edges[k], y + edges[k + 1]) for k in range(rows)]


def read_bubble_grid(binary: np.ndarray, spec: FieldSpec, debug: np.ndarray,
                     fill_threshold: float, flags: List[str],
                     partial_threshold: float = PARTIAL_THRESHOLD,
                     dominance: float = PARTIAL_DOMINANCE,
                     calibration: bool = False,
                     warped: Optional[np.ndarray] = None,
                     partial_ink_min: float = PARTIAL_INK_MIN,
                     multi_bubble_mode: str = MULTI_BUBBLE_MODE) -> Dict[str, Any]:
    """
    Read one bubble grid:
      - orientation == 'vertical': physical cols are items (e.g. Roll No digits),
        physical rows are choices ('0'..'9').
      - orientation == 'horizontal': physical rows are questions
        (start_question .. start_question + rows - 1), physical cols are
        choices ('A'..'D').
    """
    is_horizontal = (spec.orientation == "horizontal")
    x, y, w, h = spec.roi or (0, 0, 0, 0)
    # Only snap X bounds on vertical digit grids that have printed outer borders;
    # horizontal MCQ ROIs start after the question numbers, where snapping left
    # would grab the outer border around '1.-30.' and shift C into D.
    if not is_horizontal and warped is not None and w > 0 and h > 0:
        x1_grid, x2_grid = _refine_grid_x_bounds(warped, (x, y, w, h), spec.cols)
        x = x1_grid
        w = x2_grid - x1_grid

    row_spans = _find_row_centers(binary, warped, x, y, w, h,
                                  spec.rows, spec.cols)
    cv2.rectangle(debug,
                  (x, int(row_spans[0][0])),
                  (x + w, int(row_spans[-1][1])),
                  (255, 140, 0), 1)
    cv2.putText(debug, spec.key, (x, max(0, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 140, 0), 1, cv2.LINE_AA)

    if not is_horizontal and warped is not None and w > 0 and h > 0:
        col_spans = _find_column_centers(warped, x, y, w, h, spec.cols)
    else:
        col_spans = [(x + c * (w / float(spec.cols)), x + (c + 1) * (w / float(spec.cols)))
                     for c in range(spec.cols)]
    columns: List[ColumnRead] = []
    ink_source: Optional[np.ndarray] = None
    if warped is not None:
        ink_source = cv2.GaussianBlur(cv2.split(warped)[2], (5, 5), 0)

    num_items = spec.rows if is_horizontal else spec.cols
    num_options = spec.cols if is_horizontal else spec.rows
    labels = spec.choices if len(spec.choices) >= num_options else (
        "ABCD"[:num_options] if num_options <= 4 else DIGITS[:num_options]
    )

    for item_idx in range(num_items):
        field_multi = spec.multi_bubble_allowed
        if isinstance(field_multi, (list, tuple)):
            col_multi = (bool(field_multi[item_idx]) if item_idx < len(field_multi)
                         else bool(field_multi[0]) if field_multi else None)
        else:
            col_multi = field_multi
        column_mode = (("darkest" if col_multi else "unique")
                       if col_multi is not None else multi_bubble_mode)
        allowed = (spec.valid_digits[item_idx] if spec.valid_digits
                   and item_idx < len(spec.valid_digits) else set(range(num_options)))
        ratios: List[float] = []
        ink_scores: List[float] = []
        left_touch: List[bool] = []
        boxes: List[Optional[Tuple[int, int, int, int]]] = []

        for opt_idx in range(num_options):
            if opt_idx not in allowed:
                ratios.append(0.0)
                ink_scores.append(0.0)
                left_touch.append(False)
                boxes.append(None)
                continue
            r_idx = item_idx if is_horizontal else opt_idx
            c_idx = opt_idx if is_horizontal else item_idx
            col_x1, col_x2 = col_spans[c_idx]
            col_w = col_x2 - col_x1
            row_top, row_bottom = row_spans[r_idx]
            row_h = row_bottom - row_top
            pad_x = CELL_PAD * 0.5
            pad_y = CELL_PAD
            x1 = int(round(col_x1 + col_w * pad_x))
            y1 = int(round(row_top + row_h * pad_y))
            x2 = int(round(col_x2 - col_w * pad_x))
            y2 = int(round(row_bottom - row_h * pad_y))
            cell = binary[y1:y2, x1:x2]
            ratio = float(cv2.countNonZero(cell)) / float(cell.size) if cell.size else 0.0
            ratios.append(ratio)
            touch = False
            if c_idx > 0 and cell.size:
                count, _labels, stats, _centres = cv2.connectedComponentsWithStats(
                    cell, 8)
                if count > 1:
                    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                    touch = stats[largest, cv2.CC_STAT_LEFT] <= 2
            left_touch.append(touch)
            if ink_source is not None and cell.size:
                ink_scores.append(
                    float(np.mean(255 - ink_source[y1:y2, x1:x2])) / 255.0)
            else:
                ink_scores.append(ratio)
            boxes.append((x1, y1, x2, y2))
            if calibration:
                cv2.rectangle(debug, (x1, y1), (x2, y2), (90, 90, 90), 1)
                cv2.putText(debug, labels[opt_idx], (x2 + 1, y1 + 8),
                            cv2.FONT_HERSHEY_PLAIN, 0.7, (180, 180, 180), 1)

        above = [i for i, r in enumerate(ratios) if r > fill_threshold]
        best = int(np.argmax(ratios))
        candidate = labels[best]
        item_label = (f"Q{spec.start_question + item_idx}"
                      if is_horizontal else f"col {item_idx + 1}")
        detail = ", ".join(
            f"{labels[i]}:{r:.2f}" for i, r in enumerate(ratios) if r > 0.05
        )

        ink_best = int(np.argmax(ink_scores))
        ink_runner = max((v for i, v in enumerate(ink_scores) if i != ink_best),
                         default=0.0)
        ink_ok = (ink_scores[ink_best] >= partial_ink_min and
                  (ink_scores[ink_best] >=
                   PARTIAL_INK_DOMINANCE * max(ink_runner, 1e-6)
                   or ink_scores[ink_best] - ink_runner >= PARTIAL_INK_GAP))

        def _box(index: int, colour: Tuple[int, int, int]) -> None:
            b = boxes[index]
            if b:
                cv2.rectangle(debug, (b[0], b[1]), (b[2], b[3]), colour, 2)

        def _prefer_non_bleed(candidates: List[int],
                              score: List[float]) -> Optional[int]:
            """Skip a near-tied blob that is just bleed from the prior column."""
            if not candidates:
                return None
            ranked = sorted(candidates, key=lambda i: score[i], reverse=True)
            top = ranked[0]
            if not left_touch[top] or score[top] <= 0:
                return top
            for other in ranked[1:]:
                if (not left_touch[other]
                        and score[other] >= 0.80 * score[top]):
                    return other
            return top

        digit: Optional[str]
        if len(above) == 1:
            status, digit, chosen = "ACCEPTED", labels[above[0]], above[0]
            _box(chosen, (0, 220, 0))
        elif len(above) > 1:
            if column_mode == "unique":
                status, digit, chosen = "REVIEW_NEEDED_MULTIPLE", None, best
                flags.append(f"{spec.key}[{item_label}]: multiple bubbles above "
                             f"{fill_threshold:.2f} ({detail})")
                for i in above:
                    _box(i, (0, 0, 255))
            else:
                ranked = sorted(above, key=lambda i: ratios[i], reverse=True)
                preferred = _prefer_non_bleed(above, ratios)
                if preferred is not None and preferred != ranked[0]:
                    status, digit, chosen = ("ACCEPTED_DARKEST", labels[preferred],
                                             preferred)
                    _box(chosen, (0, 220, 0))
                elif ratios[ranked[0]] >= dominance * max(ratios[ranked[1]], 1e-6):
                    status, digit, chosen = ("ACCEPTED_DARKEST", labels[ranked[0]],
                                             ranked[0])
                    _box(chosen, (0, 220, 0))
                elif ink_ok and ink_best in above:
                    status, digit, chosen = "ACCEPTED_PARTIAL", labels[ink_best], ink_best
                    _box(chosen, (0, 160, 255))
                else:
                    status, digit, chosen = ("ACCEPTED_DARKEST", labels[ranked[0]],
                                             ranked[0])
                    _box(chosen, (0, 220, 0))
        else:
            ratio_cands = [i for i in range(num_options)
                           if ratios[i] >= partial_threshold]
            preferred = _prefer_non_bleed(ratio_cands, ratios)
            ratio_swapped = preferred is not None and preferred != best
            if ratio_swapped:
                best = preferred
            ink_cands = [i for i in range(num_options)
                         if ink_scores[i] >= partial_ink_min]
            preferred_ink = _prefer_non_bleed(ink_cands, ink_scores)
            ink_swapped = preferred_ink is not None and preferred_ink != ink_best
            if ink_swapped:
                ink_best = preferred_ink
            runner_up = max((r for i, r in enumerate(ratios) if i != best), default=0.0)
            bleed_runner = any(
                left_touch[i] and ratios[i] >= 0.80 * ratios[best]
                for i in range(num_options) if i != best)
            is_partial = (ratios[best] >= partial_threshold and
                          (ratio_swapped or bleed_runner or
                           ratios[best] >= dominance * max(runner_up, 1e-6)))
            ink_runner = max((v for i, v in enumerate(ink_scores) if i != ink_best),
                             default=0.0)
            ink_bleed = any(
                left_touch[i] and ink_scores[i] >= 0.80 * ink_scores[ink_best]
                for i in range(num_options) if i != ink_best)
            ink_ok = (ink_scores[ink_best] >= partial_ink_min and
                      (ink_swapped or ink_bleed or
                       ink_scores[ink_best] >=
                       PARTIAL_INK_DOMINANCE * max(ink_runner, 1e-6) or
                       ink_scores[ink_best] - ink_runner >= PARTIAL_INK_GAP))
            if is_partial:
                status, digit, chosen = ("ACCEPTED_PARTIAL", labels[best], best)
                _box(chosen, (0, 160, 255))
            elif ink_ok:
                status, digit, chosen = ("ACCEPTED_PARTIAL_INK",
                                         labels[ink_best], ink_best)
                _box(chosen, (0, 160, 255))
            else:
                status, digit, chosen = "REVIEW_NEEDED_NO_MARK", "#", best
                flags.append(f"{spec.key}[{item_label}]: no bubble above "
                             f"{fill_threshold:.2f} (max {ratios[best]:.2f}, "
                             f"runner-up {runner_up:.2f}, ink "
                             f"{ink_scores[ink_best]:.2f}/{ink_runner:.2f})")
                if is_horizontal:
                    r_top, r_bot = row_spans[item_idx]
                    cv2.rectangle(debug, (x, int(round(r_top))),
                                  (x + w, int(round(r_bot))), (0, 0, 255), 2)
                else:
                    col_x1, col_x2 = col_spans[item_idx]
                    cv2.rectangle(debug, (int(round(col_x1)), y),
                                  (int(round(col_x2)), y + h), (0, 0, 255), 2)

        columns.append(ColumnRead(
            digit=digit,
            candidate_digit=candidate,
            fill_ratio=round(ratios[chosen], 4),
            status=status,
            ratios=[round(r, 4) for r in ratios],
            boxes=boxes,
            ink_score=round(ink_scores[chosen], 4),
            ink_scores=[round(v, 4) for v in ink_scores],
        ))

    omr_value = "".join(c.digit if c.digit is not None else "?" for c in columns)
    grid_ok = all(c.status.startswith("ACCEPTED") for c in columns)
    answers_map: Optional[Dict[str, Optional[str]]] = (
        {str(spec.start_question + idx): c.digit for idx, c in enumerate(columns)}
        if is_horizontal else None
    )
    record: Dict[str, Any] = {
        "key": spec.key,
        "name": spec.name,
        "omr_value": omr_value,
        "status": "OK" if grid_ok else "REVIEW_NEEDED",
        "columns": [
            {
                "question" if is_horizontal else "col": (
                    spec.start_question + idx if is_horizontal else idx + 1
                ),
                "digit": c.digit,
                "candidate_digit": c.candidate_digit,
                "fill_ratio": c.fill_ratio,
                "ink_score": c.ink_score,
                "status": c.status,
                "ratios": c.ratios,
                "ink_scores": c.ink_scores,
            }
            for idx, c in enumerate(columns)
        ],
    }
    if answers_map is not None:
        record["answers"] = answers_map
    return record


# ===========================================================================
# 4. BARCODE DECODER (vertical Code 128 bottom-right + QR fallback)
# ===========================================================================

CODE128_PATTERNS: Tuple[Tuple[int, ...], ...] = (
    (2,1,2,2,2,2), (2,2,2,1,2,2), (2,2,2,2,2,1), (1,2,1,2,2,3), (1,2,1,3,2,2),
    (1,3,1,2,2,2), (1,2,2,2,1,3), (1,2,2,3,1,2), (1,3,2,2,1,2), (2,2,1,2,1,3),
    (2,2,1,3,1,2), (2,3,1,2,1,2), (1,1,2,2,3,2), (1,2,2,1,3,2), (1,2,2,2,3,1),
    (1,1,3,2,2,2), (1,2,3,1,2,2), (1,2,3,2,2,1), (2,2,3,2,1,1), (2,2,1,1,3,2),
    (2,2,1,2,3,1), (2,1,3,2,1,2), (2,2,3,1,1,2), (3,1,2,1,3,1), (3,1,1,2,2,2),
    (3,2,1,1,2,2), (3,2,1,2,2,1), (3,1,2,2,1,2), (3,2,2,1,1,2), (3,2,2,2,1,1),
    (2,1,2,1,2,3), (2,1,2,3,2,1), (2,3,2,1,2,1), (1,1,1,3,2,3), (1,3,1,1,2,3),
    (1,3,1,3,2,1), (1,1,2,3,1,3), (1,3,2,1,1,3), (1,3,2,3,1,1), (2,1,1,3,1,3),
    (2,3,1,1,1,3), (2,3,1,3,1,1), (1,1,2,1,3,3), (1,1,2,3,3,1), (1,3,2,1,3,1),
    (1,1,3,1,2,3), (1,1,3,3,2,1), (1,3,3,1,2,1), (3,1,3,1,2,1), (2,1,1,3,3,1),
    (2,3,1,1,3,1), (2,1,3,1,1,3), (2,1,3,3,1,1), (2,1,3,1,3,1), (3,1,1,1,2,3),
    (3,1,1,3,2,1), (3,3,1,1,2,1), (3,1,2,1,1,3), (3,1,2,3,1,1), (3,3,2,1,1,1),
    (3,1,4,1,1,1), (2,2,1,4,1,1), (4,3,1,1,1,1), (1,1,1,2,2,4), (1,1,1,4,2,2),
    (1,2,1,1,2,4), (1,2,1,4,2,1), (1,4,1,1,2,2), (1,4,1,2,2,1), (1,1,2,2,1,4),
    (1,1,2,4,1,2), (1,2,2,1,1,4), (1,2,2,4,1,1), (1,4,2,1,1,2), (1,4,2,2,1,1),
    (2,4,1,2,1,1), (2,2,1,1,1,4), (4,1,3,1,1,1), (2,4,1,1,1,2), (1,3,4,1,1,1),
    (1,1,1,2,4,2), (1,2,1,1,4,2), (1,2,1,2,4,1), (1,1,4,2,1,2), (1,2,4,1,1,2),
    (1,2,4,2,1,1), (4,1,1,2,1,2), (4,2,1,1,1,2), (4,2,1,2,1,1), (2,1,2,1,4,1),
    (2,1,4,1,2,1), (4,1,2,1,2,1), (1,1,1,1,4,3), (1,1,1,3,4,1), (1,3,1,1,4,1),
    (1,1,4,1,1,3), (1,1,4,3,1,1), (4,1,1,1,1,3), (4,1,1,3,1,1), (1,1,3,1,4,1),
    (1,1,4,1,3,1), (3,1,1,1,4,1), (4,1,1,1,3,1), (2,1,1,4,1,2), (2,1,1,2,1,4),
    (2,1,1,2,3,2), (2,3,3,1,1,1,2),
)


def _match_code128_symbol(widths: np.ndarray, is_stop: bool = False) -> Optional[int]:
    """Match a 6-element (or 7-element stop) bar/space run to a Code 128 symbol."""
    expected_len = 7 if is_stop else 6
    expected_modules = 13.0 if is_stop else 11.0
    if len(widths) != expected_len:
        return None
    total = float(np.sum(widths))
    if total <= 0:
        return None
    norm = (widths / total) * expected_modules
    if np.any(norm < 0.45) or np.any(norm > 4.65):
        return None

    if is_stop:
        stop_pat = np.array(CODE128_PATTERNS[106], dtype=np.float32)
        err = float(np.max(np.abs(norm - stop_pat)))
        return 106 if err <= 0.65 else None

    best_idx = -1
    best_err = float("inf")
    for idx in range(106):
        pat = np.array(CODE128_PATTERNS[idx], dtype=np.float32)
        err = float(np.sum((norm - pat) ** 2))
        if err < best_err:
            best_err = err
            best_idx = idx
    return best_idx if best_err <= 1.25 else None


def _locate_barcode_band(red_crop: np.ndarray) -> np.ndarray:
    """Isolate the actual barcode bar region inside the ROI."""
    h, w = red_crop.shape
    grad_y = cv2.Sobel(red_crop, cv2.CV_32F, 0, 1, ksize=3)
    grad_y = cv2.convertScaleAbs(grad_y)
    _, bw = cv2.threshold(grad_y, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 25))
    closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close)
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 15))
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k_open)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return red_crop

    best = max(contours, key=cv2.contourArea)
    bx, by, bw_box, bh_box = cv2.boundingRect(best)
    if bw_box < 40 or bh_box < 80:
        return red_crop

    pad_y = 25
    trim_x = max(4, int(bw_box * 0.08))
    x1 = max(0, bx + trim_x)
    x2 = min(w, bx + bw_box - trim_x)
    y1 = max(0, by - pad_y)
    y2 = min(h, by + bh_box + pad_y)
    if x2 - x1 < 30 or y2 - y1 < 80:
        return red_crop
    return red_crop[y1:y2, x1:x2]


def _decode_code128_from_image(gray_horizontal: np.ndarray) -> Optional[str]:
    """Pure-Python Code 128 decoder for a horizontally oriented barcode image."""
    h, w = gray_horizontal.shape
    if h < 10 or w < 40:
        return None

    _, bw_inv = cv2.threshold(gray_horizontal, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    coords = cv2.findNonZero(bw_inv)
    if coords is not None and len(coords) > 50:
        rect = cv2.minAreaRect(coords)
        angle = rect[-1]
        if angle < -45:
            angle += 90
        elif angle > 45:
            angle -= 90
        if 0.3 <= abs(angle) <= 12.0:
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            gray_horizontal = cv2.warpAffine(
                gray_horizontal, M, (w, h),
                flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )

    profiles: List[np.ndarray] = []
    for frac in (0.50, 0.42, 0.58, 0.35, 0.65, 0.25, 0.75):
        yc = int(h * frac)
        profiles.append(gray_horizontal[yc, :].astype(np.float32))
        y1, y2 = max(0, yc - 2), min(h, yc + 3)
        profiles.append(np.mean(gray_horizontal[y1:y2, :], axis=0).astype(np.float32))

    for profile in profiles:
        for thresh_offset in (0.0, -10.0, 10.0, -20.0, 20.0, -30.0, 30.0):
            lo, hi = float(np.percentile(profile, 5)), float(np.percentile(profile, 95))
            if hi - lo < 25:
                continue
            mid = (lo + hi) * 0.5 + thresh_offset
            signal = (profile < mid).astype(np.uint8)
            edges = np.where(np.diff(signal) != 0)[0]
            if len(edges) < 20:
                continue

            first_bar_idx = 0 if signal[edges[0] + 1] == 1 else 1
            bar_edges = edges[first_bar_idx:]
            if len(bar_edges) < 20:
                continue
            widths = np.diff(bar_edges).astype(np.float32)

            max_start = max(2, len(widths) - 18)
            for start_offset in range(0, max_start, 2):
                start_val = _match_code128_symbol(widths[start_offset:start_offset + 6])
                if start_val not in (103, 104, 105):
                    continue

                values: List[int] = [start_val]
                pos = start_offset + 6
                valid_stop = False
                while pos + 6 <= len(widths):
                    if pos + 7 <= len(widths):
                        stop_val = _match_code128_symbol(widths[pos:pos + 7], is_stop=True)
                        if stop_val == 106:
                            valid_stop = True
                            break
                    sym = _match_code128_symbol(widths[pos:pos + 6])
                    if sym is None or sym > 105:
                        break
                    values.append(sym)
                    pos += 6

                if not valid_stop or len(values) < 3:
                    continue

                check_digit = values[-1]
                data_syms = values[1:-1]
                checksum = values[0] + sum((i + 1) * v for i, v in enumerate(data_syms))
                if (checksum % 103) != check_digit:
                    continue

                code_set = {103: "A", 104: "B", 105: "C"}[start_val]
                chars: List[str] = []
                shift_next = False
                for sym in data_syms:
                    if code_set == "C":
                        if sym <= 99:
                            chars.append(f"{sym:02d}")
                        elif sym == 100:
                            code_set = "B"
                        elif sym == 101:
                            code_set = "A"
                        elif sym == 102:
                            pass
                    elif code_set == "B":
                        if sym <= 95:
                            chars.append(chr(sym + 32))
                        elif sym == 98:
                            shift_next = True
                            continue
                        elif sym == 99:
                            code_set = "C"
                        elif sym == 101:
                            code_set = "A"
                    elif code_set == "A":
                        if sym <= 63:
                            chars.append(chr(sym + 32))
                        elif sym <= 95:
                            chars.append(chr(sym - 64))
                        elif sym == 98:
                            shift_next = True
                            continue
                        elif sym == 99:
                            code_set = "C"
                        elif sym == 100:
                            code_set = "B"
                    if shift_next:
                        shift_next = False

                decoded = "".join(chars).strip()
                if decoded:
                    return decoded
    return None


def decode_barcode(warped: np.ndarray, roi: Tuple[int, int, int, int],
                   debug: np.ndarray) -> Dict[str, Any]:
    x, y, w, h = roi
    crop = warped[y:y + h, x:x + w]
    if crop.size == 0:
        return {"value": None, "status": "UNREADABLE", "reason": "empty ROI"}

    red_crop = crop[:, :, 2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # First check QR / 2D codes directly on unrotated gray crop
    try:
        qr = cv2.QRCodeDetector()
        qr_text, _, _ = qr.detectAndDecode(gray)
        if qr_text and qr_text.strip():
            cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 220, 0), 2)
            cv2.putText(debug, f"QR: {qr_text.strip()}", (x, max(0, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
            return {"value": qr_text.strip(), "status": "DECODED",
                    "decoder": "opencv_qr", "variant": "gray", "attempts": 1}
    except Exception:
        pass

    localized = _locate_barcode_band(red_crop)
    _, otsu = cv2.threshold(localized, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    variants: List[Tuple[str, np.ndarray]] = [("gray_raw", gray)]
    for name, source in (("localized", localized), ("otsu", otsu), ("gray", gray)):
        scaled = cv2.resize(source, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        for rotation, rotated in (
            ("cw", cv2.rotate(scaled, cv2.ROTATE_90_CLOCKWISE)),
            ("ccw", cv2.rotate(scaled, cv2.ROTATE_90_COUNTERCLOCKWISE)),
        ):
            padded = cv2.copyMakeBorder(rotated, 40, 40, 40, 40,
                                        cv2.BORDER_CONSTANT, value=255)
            variants.append((f"{name}_{rotation}", padded))

    if pyzbar_decode is not None:
        for name, variant in variants:
            try:
                for obj in pyzbar_decode(variant):
                    text = obj.data.decode("utf-8", errors="ignore").strip()
                    if text:
                        cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 220, 0), 2)
                        cv2.putText(debug, f"BARCODE: {text}", (x, max(0, y - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
                        return {"value": text, "status": "DECODED", "decoder": "pyzbar",
                                "variant": name, "attempts": len(variants)}
            except Exception:
                continue

    if hasattr(cv2, "barcode") and hasattr(cv2.barcode, "BarcodeDetector"):
        try:
            detector = cv2.barcode.BarcodeDetector()
            for name, variant in variants:
                ok, decoded, _, _ = detector.detectAndDecode(variant)
                if ok and decoded:
                    for text in decoded:
                        if text.strip():
                            cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 220, 0), 2)
                            cv2.putText(debug, f"BARCODE: {text.strip()}", (x, max(0, y - 8)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
                            return {"value": text.strip(), "status": "DECODED",
                                    "decoder": "opencv", "variant": name,
                                    "attempts": len(variants)}
        except Exception:
            pass

    for name, variant in variants:
        if name == "gray_raw":
            continue
        text = _decode_code128_from_image(variant)
        if text:
            cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 220, 0), 2)
            cv2.putText(debug, f"BARCODE: {text}", (x, max(0, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
            return {"value": text, "status": "DECODED", "decoder": "code128_builtin",
                    "variant": name, "attempts": len(variants)}

    rotated = variants[1][1] if len(variants) > 1 else variants[0][1]
    rh = rotated.shape[0]
    band = rotated[int(rh * 0.25):int(rh * 0.75), :]
    profile = np.mean(band, axis=0).astype(np.float32)
    if profile.size > 10:
        midpoint = (float(profile.max()) + float(profile.min())) / 2.0
        signal = (profile < midpoint).astype(np.uint8)
        edges = np.where(np.diff(signal) != 0)[0]
        if len(edges) > 10:
            widths = np.diff(edges)
            unit = np.percentile(widths, 15)
            if unit > 0:
                signature = "".join(str(v) for v in np.round(widths / unit).astype(int)[:16])
                value = f"BARCODE_DETECTED ({len(edges) // 2} bars | sig:{signature}...)"
                cv2.rectangle(debug, (x, y), (x + w, y + h), (255, 140, 0), 2)
                cv2.putText(debug, "BARCODE: UNDECODED (bar signature only)",
                            (x, max(0, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 140, 0), 1)
                return {"value": value, "status": "BAR_SIGNATURE_ONLY",
                        "attempts": len(variants),
                        "reason": PYZBAR_ERROR or "no decoder returned a value"}

    cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.putText(debug, "BARCODE: UNREADABLE", (x, max(0, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return {"value": None, "status": "UNREADABLE", "attempts": len(variants),
            "reason": PYZBAR_ERROR or "no decoder returned a value"}


# ===========================================================================
# 5. OCR (easyocr / paddleocr) for the printed serial number only
# ===========================================================================

class DigitOCR:
    """Lazy OCR wrapper. Missing dependencies degrade gracefully to NO OCR."""

    def __init__(self, backend: str = "easyocr", use_gpu: bool = False) -> None:
        self.backend = backend
        self.reader: Any = None
        self.error: str = ""

        if backend == "none":
            self.error = "OCR disabled (--ocr-backend none)"
            return
        try:
            if backend == "easyocr":
                warnings.filterwarnings(
                    "ignore", message=".*quantize_per_tensor.*",
                    category=UserWarning)
                warnings.filterwarnings(
                    "ignore", message=".*pin_memory.*",
                    category=UserWarning)
                import easyocr
                self.reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
            elif backend == "paddleocr":
                from paddleocr import PaddleOCR
                try:
                    self.reader = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)
                except TypeError:
                    self.reader = PaddleOCR(use_angle_cls=False, lang="en")
            else:
                self.error = f"Unknown OCR backend: {backend}"
        except Exception as exc:
            self.error = f"{backend} import/init failed: {exc}"
            print(f"[WARN] {self.error}", file=sys.stderr)

    @property
    def available(self) -> bool:
        return self.reader is not None

    def _raw_predictions(self, image: np.ndarray) -> List[Tuple[str, float]]:
        if self.backend == "easyocr":
            results = self.reader.readtext(image, detail=1,
                                           allowlist=list(DIGITS), paragraph=False)
            return [(str(text), float(conf)) for _, text, conf in results]
        try:
            results = self.reader.predict(image)
        except (AttributeError, TypeError):
            results = self.reader.ocr(image, cls=False)
        out: List[Tuple[str, float]] = []
        for block in results or []:
            if isinstance(block, dict) and "rec_texts" in block:
                for text, conf in zip(block["rec_texts"], block.get("rec_scores", [])):
                    out.append((str(text), float(conf)))
            else:
                for line in block or []:
                    try:
                        out.append((str(line[1][0]), float(line[1][1])))
                    except (IndexError, TypeError, ValueError):
                        continue
        return out

    def read(self, crop: np.ndarray) -> Dict[str, Any]:
        if not self.available:
            return {"value": "", "confidence": 0.0, "status": "UNAVAILABLE",
                    "note": self.error}
        if crop.size == 0:
            return {"value": "", "confidence": 0.0, "status": "EMPTY_ROI"}

        up = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        if up.ndim == 2:
            up = cv2.cvtColor(up, cv2.COLOR_GRAY2BGR)
        gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        variants = [up, cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)]

        for variant in variants:
            try:
                preds = [(t, c) for t, c in self._raw_predictions(variant)
                         if "".join(ch for ch in t if ch in DIGITS)]
            except Exception as exc:
                return {"value": "", "confidence": 0.0, "status": "ERROR",
                        "note": str(exc)}
            if preds:
                digits = "".join("".join(ch for ch in t if ch in DIGITS) for t, _ in preds)
                confidence = round(float(np.mean([c for _, c in preds])), 4)
                return {"value": digits, "confidence": confidence, "status": "OK"}
        return {"value": "", "confidence": 0.0, "status": "NO_TEXT"}


def run_ocr(ocr_source: np.ndarray, specs: Sequence[FieldSpec], ocr: DigitOCR,
            debug: np.ndarray) -> Dict[str, Dict[str, Any]]:
    """OCR every field that has a hw_roi (printed / handwritten entry boxes)."""
    output: Dict[str, Dict[str, Any]] = {}
    for spec in specs:
        if not spec.hw_roi:
            continue
        x, y, w, h = spec.hw_roi
        crop = ocr_source[y:y + h, x:x + w]
        result = ocr.read(crop)
        output[spec.key] = result
        colour = (0, 220, 0) if result["status"] == "OK" else (255, 140, 0)
        cv2.rectangle(debug, (x, y), (x + w, y + h), colour, 1)
        label = f"OCR {spec.key}: {result['value'] or result['status']}"
        cv2.putText(debug, label, (x, max(0, y - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, colour, 1, cv2.LINE_AA)
    return output


# ===========================================================================
# 6. TEMPLATE LOADING (optional) - omr_template.json ROIs are auto-scaled
# ===========================================================================

def _key_from_name(name: str) -> Optional[str]:
    """Generate a safe, snake_case key from a template field name."""
    if not name or not name.strip():
        return None
    key = re.sub(r"[^a-z0-9_]+", "_", name.strip().lower()).strip("_")
    key = re.sub(r"_+", "_", key)
    return key or None


def template_allows_multiple(tpl: Dict[str, Any]) -> bool:
    """Read the template's multiple-bubble setting (default: allowed)."""
    for key in ("multiple_bubbles_allowed", "allow_multiple_bubbles"):
        if key in tpl:
            return bool(tpl[key])
    mode = str(tpl.get("multi_bubble_mode", "")).strip().lower()
    if mode in MULTI_BUBBLE_CHOICES:
        return mode == "darkest"
    return True


def parse_field_multi_setting(value: Any) -> Optional[Any]:
    """Normalise a per-field/per-column multiple-bubble setting."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (list, tuple)):
        return [bool(v) for v in value]
    token = str(value).strip().lower()
    if token in ("", "default", "auto"):
        return None
    if token in ("yes", "y", "true", "1", "all", "darkest"):
        return True
    if token in ("no", "n", "false", "0", "none", "unique"):
        return False
    parts = [p.strip() for p in token.replace(";", ",").split(",") if p.strip()]
    if parts and all(p in ("0", "1", "yes", "no", "y", "n", "true", "false")
                     for p in parts):
        return [p in ("1", "yes", "y", "true") for p in parts]
    return None


def load_template(path: str, target_size: Tuple[int, int]
                  ) -> Tuple[List[FieldSpec], Tuple[int, int, int, int], str]:
    """Load designer JSON with (x1,y1,x2,y2) ROIs and scale to target canvas."""
    with open(path, "r", encoding="utf-8") as fh:
        tpl = json.load(fh)
    tw, th = target_size
    sw, sh = tpl.get("canvas", [800, 1800])[:2]
    sx, sy = tw / float(sw), th / float(sh)

    def convert(roi: Optional[Sequence[int]]) -> Optional[Tuple[int, int, int, int]]:
        if not roi or len(roi) != 4:
            return None
        x1, y1, x2, y2 = [float(v) for v in roi]
        return (int(round(x1 * sx)), int(round(y1 * sy)),
                int(round((x2 - x1) * sx)), int(round((y2 - y1) * sy)))

    fields: List[FieldSpec] = []
    used_keys: Set[str] = set()
    auto_q_cursor = 1

    for item in tpl.get("fields", []):
        name = item.get("name", "")
        key = _key_from_name(name)
        if not key:
            base = "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_")
            key = base or "field"
        if key in used_keys:
            suffix = 2
            while f"{key}_{suffix}" in used_keys:
                suffix += 1
            key = f"{key}_{suffix}"
        used_keys.add(key)

        scaled_roi = convert(item.get("omr_roi"))
        raw_cols = int(item.get("cols", 0))
        raw_rows = int(item.get("rows", 10))
        orientation = str(item.get("orientation", "")).strip().lower()

        # Detect tall vertical MCQ blocks where GUI designer set cols=30, rows=4
        is_mcq_name = ("mcq" in name.lower() or "question" in name.lower()) and "booklet" not in name.lower()
        raw_vd = str(item.get("valid_digits", "") or "")
        vd_has_letters = any(ch.isalpha() for ch in raw_vd)
        vd_is_numeric = bool(raw_vd.strip()) and not vd_has_letters and any(ch.isdigit() for ch in raw_vd)
        if not orientation:
            # Numeric-only allowed digits (e.g. "1,2,3,4,5") indicate a digit
            # grid, not an MCQ letter grid - keep it vertical.
            if vd_is_numeric and not is_mcq_name:
                orientation = "vertical"
            elif scaled_roi and scaled_roi[3] > scaled_roi[2] and raw_cols > raw_rows and raw_rows <= 6:
                orientation = "horizontal"
            elif is_mcq_name and raw_cols > raw_rows:
                orientation = "horizontal"
            else:
                orientation = "vertical"

        # Normalize physical X-columns vs physical Y-rows for horizontal MCQ blocks
        if orientation == "horizontal" and raw_cols > raw_rows and scaled_roi and scaled_roi[3] > scaled_roi[2]:
            phys_cols, phys_rows = raw_rows, raw_cols
        else:
            phys_cols, phys_rows = raw_cols, raw_rows

        choices = str(item.get("choices", "")).strip()
        if not choices:
            if orientation == "horizontal":
                choices = "ABCD"[:phys_cols] if phys_cols <= 4 else "ABCDE"[:phys_cols]
            else:
                if vd_is_numeric:
                    # Use numeric labels from valid_digits (e.g. "1,2,3,4,5").
                    vd_tokens = [t.strip() for t in re.split(r'[,\s;]+', raw_vd)
                                 if t.strip().isdigit()]
                    if len(vd_tokens) >= phys_rows:
                        choices = "".join(vd_tokens[:phys_rows])
                    elif vd_tokens:
                        # Pad to phys_rows with sequential digits after last token.
                        choices = "".join(vd_tokens)
                        nxt = int(vd_tokens[-1]) + 1
                        while len(choices) < phys_rows and nxt <= 9:
                            choices += str(nxt)
                            nxt += 1
                        choices = (choices + DIGITS)[:phys_rows]
                    else:
                        choices = DIGITS[:phys_rows]
                else:
                    choices = DIGITS[:phys_rows]

        # Extract starting question number from field name (e.g., "MCQ Answers 31-60" -> 31)
        if "start_question" in item:
            start_q = int(item["start_question"])
        else:
            m = re.search(r"(\d+)\s*[-–to]+\s*(\d+)", name)
            if m and orientation == "horizontal":
                start_q = int(m.group(1))
            else:
                start_q = auto_q_cursor
        if orientation == "horizontal":
            auto_q_cursor = start_q + phys_rows

        digits = item.get("valid_digits")
        parsed: Optional[List[Set[int]]] = None
        if digits:
            entries = [digits] if isinstance(digits, str) else digits
            parsed = []
            num_opts = phys_cols if orientation == "horizontal" else phys_rows
            all_opts = set(range(num_opts))
            for entry in entries:
                token = entry if isinstance(entry, str) else "".join(map(str, entry))
                token = token.strip().lower()
                if token in ("all", "*", "", "abcd", "abcde"):
                    parsed.append(all_opts)
                else:
                    idx_set = set()
                    for ch in token.upper():
                        if ch in choices:
                            idx_set.add(choices.index(ch))
                        elif ch.isdigit():
                            idx_set.add(int(ch))
                    parsed.append(idx_set if idx_set else all_opts)

        multi = item.get("multiple_bubbles_allowed")
        if multi is None:
            multi = item.get("allow_multiple_bubbles")
        fields.append(FieldSpec(
            key=key, name=item["name"], roi=scaled_roi,
            cols=phys_cols, hw_roi=convert(item.get("hw_roi")),
            rows=phys_rows, valid_digits=parsed,
            multi_bubble_allowed=parse_field_multi_setting(multi),
            orientation=orientation,
            choices=choices,
            start_question=start_q,
        ))

    barcode_roi = convert(tpl.get("barcode_roi")) or DEFAULT_BARCODE_ROI
    mode = "darkest" if template_allows_multiple(tpl) else "unique"

    # Warn when any physical grid column is too narrow to reliably detect bubbles
    min_col_px = 12.0
    for f in fields:
        if f.roi and f.cols > 0:
            x, y, w, h = f.roi
            col_w = w / f.cols
            if col_w < min_col_px:
                warnings.warn(
                    "Template field '%s': column width %.1fpx is too narrow "
                    "for %d columns. Bubbles may not be detected. "
                    "Redraw the ROI wider in the template designer."
                    % (f.name, col_w, f.cols),
                    stacklevel=2)

    return fields, barcode_roi, mode


# ===========================================================================
# 7. PIPELINE ORCHESTRATION + OUTPUTS
# ===========================================================================

def collect_images(target: str) -> List[str]:
    if os.path.isdir(target):
        paths: Set[str] = set()
        for pattern in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG", "*.bmp"):
            paths.update(glob.glob(os.path.join(target, pattern)))
        return sorted(paths)
    return [target]


def process_image(image_path: str, specs: List[FieldSpec],
                  barcode_roi: Tuple[int, int, int, int], args: argparse.Namespace,
                  ocr: DigitOCR) -> Dict[str, Any]:
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Unable to decode image: {image_path}")

    raw_debug = image.copy() if args.debug_dir else None
    warped, alignment = align_sheet(image, args.target_size, debug=raw_debug)

    binary = isolate_black_ink(warped)
    debug = warped.copy()
    flags: List[str] = []

    barcode = decode_barcode(warped, barcode_roi, debug)

    fields: List[Dict[str, Any]] = []
    all_mcq_answers: Dict[str, Optional[str]] = {}
    for spec in specs:
        if not spec.roi or spec.cols == 0:
            continue
        record = read_bubble_grid(binary, spec, debug, args.fill_threshold,
                                  flags, partial_threshold=args.partial_threshold,
                                  dominance=args.partial_dominance,
                                  calibration=args.calibration, warped=warped,
                                  partial_ink_min=getattr(args, "partial_ink_min",
                                                          PARTIAL_INK_MIN),
                                  multi_bubble_mode=getattr(
                                      args, "multi_bubble_mode",
                                      MULTI_BUBBLE_MODE))
        if record["status"] != "OK":
            flags.append(f"{spec.key}: OMR grid requires review")
        if "answers" in record:
            all_mcq_answers.update(record["answers"])
        fields.append(record)

    red_for_ocr = cv2.split(warped)[2]
    ocr_results = run_ocr(red_for_ocr, specs, ocr, debug)

    ocr_by_key: Dict[str, Dict[str, Any]] = {}
    for spec in specs:
        if spec.hw_roi and spec.key in ocr_results:
            ocr_by_key[spec.key] = dict(ocr_results[spec.key])

    stem_digits = "".join(ch for ch in
                          os.path.splitext(os.path.basename(image_path))[0]
                          if ch in DIGITS)
    for spec in specs:
        if spec.hw_roi and ("serial" in spec.key.lower() or "serial" in spec.name.lower()):
            entry = ocr_by_key.get(spec.key, {"value": "", "status": "NO_OCR"})
            if len(stem_digits) == 6 and entry.get("value") != stem_digits:
                entry["ocr_value"] = entry.get("value", "")
                entry["ocr_confidence"] = entry.get("confidence", 0.0)
                entry["value"] = stem_digits
                entry["status"] = "FILENAME_FALLBACK"
                entry["note"] = (f"OCR read '{entry['ocr_value']}' "
                                 f"(conf={entry['ocr_confidence']}); "
                                 "used 6-digit image filename")

    result: Dict[str, Any] = {
        "image": os.path.abspath(image_path),
        "status": "REVIEW_NEEDED" if flags else "OK",
        "alignment": alignment,
        "barcode": barcode,
        "printed_serial": ocr_by_key.get("printed_serial",
                                         {"value": "", "status": "NO_OCR"}),
        "ocr_by_key": ocr_by_key,
        "fields": fields,
        "validation_flags": flags,
    }
    if all_mcq_answers:
        result["mcq_answers"] = all_mcq_answers

    if args.debug_dir or args.calibration:
        os.makedirs(args.debug_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(image_path))[0]
        if raw_debug is not None and args.calibration:
            cv2.imwrite(os.path.join(args.debug_dir, f"{base}_raw_anchors.jpg"), raw_debug)
        cv2.imwrite(os.path.join(args.debug_dir, f"{base}_debug.jpg"), debug)
        cv2.imwrite(os.path.join(args.debug_dir, f"{base}_warped.jpg"), warped)
        cv2.imwrite(os.path.join(args.debug_dir, f"{base}_black_ink.jpg"), binary)
    return result


def summary_line(result: Dict[str, Any], include_flags: bool = True) -> str:
    """Compact row built dynamically from the template's field order."""
    fields = result.get("fields", [])
    values = {f["key"]: f["omr_value"] for f in fields}

    serial = result.get("printed_serial", {}).get("value") or ""
    if not serial:
        for key, entry in result.get("ocr_by_key", {}).items():
            if "serial" in key.lower():
                serial = entry.get("value") or ""
                break

    cells = [serial]
    grid_keys = [f["key"] for f in fields]
    cells.extend(values.get(key, "") for key in grid_keys)
    cells.append(result["barcode"].get("value") or "UNREADABLE_BARCODE")

    emitted = set(grid_keys) | {"printed_serial", "barcode"}
    extra = [str(values[k]) for k in grid_keys if k not in emitted and values.get(k) not in (None, "")]
    cells.append(" ".join(extra))
    if include_flags:
        cells.append(";".join(result.get("validation_flags", [])))
    return "|".join(cells)


# ===========================================================================
# 8. VALIDATION RULES - shared by the CLI and the CustomTkinter GUI
# ===========================================================================

RULE_FIELD_CHOICES = (
    "printed_serial", "answer_book_code", "subject_code", "marks_examiner",
    "marks_checking_asst", "examiner_id", "barcode",
)
CONDITION_OPS = ("equals", "not_equals", "contains", "in", "starts_with",
                 "ends_with", ">", ">=", "<", "<=")


def load_rules(path: str) -> Dict[str, Any]:
    """Load a rules JSON file created by the GUI validation editor."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("Rules file must contain a JSON object")
    return data


def _compare(actual: Any, op: str, expected: Any) -> bool:
    """Small comparison helper used by field rules and conditions."""
    op = str(op or "equals").strip().lower()
    a, e = str(actual or ""), str(expected or "")
    if op in ("equals", "=", "==", "is"):
        return a == e
    if op in ("not_equals", "!=", "is_not"):
        return a != e
    if op in ("contains", "has"):
        return e in a
    if op in ("not_contains",):
        return e not in a
    if op == "in":
        return a in [part.strip() for part in e.split(",")]
    if op == "starts_with":
        return a.startswith(e)
    if op == "ends_with":
        return a.endswith(e)
    if op == "empty":
        return not a
    if op == "not_empty":
        return bool(a)
    try:
        ai, ei = float(a), float(e)
    except (TypeError, ValueError):
        return False
    if op in (">", "gt"):
        return ai > ei
    if op in (">=", "gte"):
        return ai >= ei
    if op in ("<", "lt"):
        return ai < ei
    if op in ("<=", "lte"):
        return ai <= ei
    return False


def apply_rules(result: Dict[str, Any], rules: Dict[str, Any]) -> Dict[str, Any]:
    """Apply GUI-defined field rules, conditions and row flags to one result."""
    flags: List[str] = list(result.get("validation_flags") or [])

    values: Dict[str, str] = {
        f["key"]: str(f.get("omr_value", "") or "")
        for f in result.get("fields", [])
    }
    for key, entry in result.get("ocr_by_key", {}).items():
        values[key] = str(entry.get("value", "") or "")
    barcode = (result.get("barcode", {}) or {}).get("value")
    values["barcode"] = str(barcode or "")
    serial = result.get("printed_serial", {}) or {}

    for rule in rules.get("field_rules", []) or []:
        if not rule.get("enabled", True):
            continue
        key = str(rule.get("field", "") or "")
        if not key:
            continue
        val = values.get(key, "")
        label = str(rule.get("label", "") or key)
        if rule.get("required") and not val:
            flags.append(f"{label}: required value is empty")
            continue
        if not val:
            continue
        expected = str(rule.get("expected", "") or "")
        if expected and not _compare(val, "equals", expected):
            flags.append(f"{label}: expected {expected}, got {val}")
        allowed = str(rule.get("allowed", "") or "").strip()
        if allowed:
            bad = [ch for ch in val if ch not in allowed and ch != "?"]
            if bad:
                flags.append(f"{label}: digit(s) {''.join(bad)} outside allowed "
                             f"set '{allowed}' (got {val})")
        try:
            min_len = int(rule.get("min_length") or 0)
            max_len = int(rule.get("max_length") or 0)
        except (TypeError, ValueError):
            min_len = max_len = 0
        digits_only = val.replace("?", "")
        if min_len and len(digits_only) < min_len:
            flags.append(f"{label}: needs at least {min_len} digits (got {val})")
        if max_len and len(digits_only) > max_len:
            flags.append(f"{label}: allows at most {max_len} digits (got {val})")
        if val.isdigit():
            try:
                lo, hi = rule.get("min_value"), rule.get("max_value")
                if lo not in (None, "") and int(val) < int(lo):
                    flags.append(f"{label}: below minimum {lo} (got {val})")
                if hi not in (None, "") and int(val) > int(hi):
                    flags.append(f"{label}: above maximum {hi} (got {val})")
            except (TypeError, ValueError):
                pass

    for cond in rules.get("conditions", []) or []:
        if not cond.get("enabled", True):
            continue
        if_field = str(cond.get("if_field", "") or "")
        if not if_field:
            continue
        if_value = str(cond.get("if_value", "") or "")
        if not _compare(values.get(if_field, ""), cond.get("if_op", "equals"), if_value):
            continue
        then_field = str(cond.get("then_field", "") or "")
        then_op = cond.get("then_op", "equals")
        then_value = str(cond.get("then_value", "") or "")
        if not then_field:
            continue
        if not _compare(values.get(then_field, ""), then_op, then_value):
            message = str(cond.get("message", "") or "").strip()
            if not message:
                message = (f"{if_field}={values.get(if_field, '')} requires "
                           f"{then_field} {then_op} {then_value} "
                           f"(got {values.get(then_field, '')})")
            flags.append(message)

    row_flags = rules.get("row_flags", {}) or {}
    if row_flags.get("barcode_unreadable") and not barcode:
        flags.append("barcode: unreadable")
    if row_flags.get("serial_fallback") and serial.get("status") == "FILENAME_FALLBACK":
        flags.append("serial: OCR disagreed; used filename fallback")
    if row_flags.get("serial_low_confidence"):
        try:
            limit = float(row_flags.get("serial_min_confidence", 0.8))
            conf = float(serial.get("ocr_confidence", serial.get("confidence", 1.0)))
            if conf < limit:
                flags.append(f"serial: OCR confidence {conf:.2f} below {limit:.2f}")
        except (TypeError, ValueError):
            pass

    seen: Set[str] = set()
    unique: List[str] = []
    for flag in flags:
        if flag not in seen:
            seen.add(flag)
            unique.append(flag)
    result["validation_flags"] = unique
    result["status"] = "REVIEW_NEEDED" if unique else "OK"
    return result


def _find_serial_value(result: Dict[str, Any]) -> str:
    """Look up a serial-like value from OCR fields or printed_serial."""
    for key, entry in result.get("ocr_by_key", {}).items():
        if "serial" in key.lower():
            val = str(entry.get("value", "") or "")
            if val:
                return val
    serial = result.get("printed_serial", {}) or {}
    return str(serial.get("value", "") or "")


def apply_cross_result_rules(results: List[Dict[str, Any]],
                             rules: Dict[str, Any]) -> None:
    """Rules that need the whole batch (currently duplicate-serial detection)."""
    if not (rules.get("row_flags", {}) or {}).get("duplicate_serial"):
        return
    counts: Dict[str, int] = {}
    for result in results:
        serial = _find_serial_value(result)
        if serial:
            counts[serial] = counts.get(serial, 0) + 1
    for result in results:
        serial = _find_serial_value(result)
        if serial and counts.get(serial, 0) > 1:
            flag = f"serial: {serial} appears on {counts[serial]} sheets"
            flags = result.setdefault("validation_flags", [])
            if flag not in flags:
                flags.append(flag)
            result["status"] = "REVIEW_NEEDED"


def scan_folder(target: str, *, template: Optional[str] = None,
                rules: Optional[str] = None,
                target_size: Tuple[int, int] = TARGET_SIZE,
                fill_threshold: float = FILL_THRESHOLD,
                partial_threshold: float = PARTIAL_THRESHOLD,
                partial_dominance: float = PARTIAL_DOMINANCE,
                partial_ink_min: float = PARTIAL_INK_MIN,
                ocr_backend: str = "easyocr", ocr_gpu: bool = False,
                debug_dir: str = "", calibration: bool = False,
                progress: Optional[Any] = None,
                on_result: Optional[Any] = None
                ) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Programmatic entry point used by the GUI (and the CLI)."""
    args = argparse.Namespace(
        target_size=tuple(target_size), fill_threshold=fill_threshold,
        partial_threshold=partial_threshold, partial_dominance=partial_dominance,
        partial_ink_min=partial_ink_min,
        multi_bubble_mode=MULTI_BUBBLE_MODE,
        debug_dir=debug_dir, calibration=calibration, no_debug=not debug_dir)

    images = collect_images(target)
    if not images:
        return [], [f"No images found at: {target}"]

    specs = DEFAULT_FIELDS
    barcode_roi = DEFAULT_BARCODE_ROI
    if template:
        specs, barcode_roi, args.multi_bubble_mode = load_template(
            template, tuple(target_size))

    rule_set: Optional[Dict[str, Any]] = None
    if rules:
        rule_set = load_rules(rules)

    ocr = DigitOCR(ocr_backend, use_gpu=ocr_gpu)
    results: List[Dict[str, Any]] = []
    errors: List[str] = []
    for index, path in enumerate(images, 1):
        if progress:
            progress(index, len(images), os.path.basename(path))
        try:
            result = process_image(path, specs, barcode_roi, args, ocr)
            if rule_set:
                apply_rules(result, rule_set)
            results.append(result)
            if on_result:
                on_result(index, len(images), result)
        except Exception as exc:
            errors.append(f"{os.path.basename(path)}: {exc}")
    if rule_set and results:
        apply_cross_result_rules(results, rule_set)
    return results, errors


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OMR sheet reader -> TXT (+ optional JSON) + debug image")
    p.add_argument("target", nargs="?", default="14277",
                   help="Image file or folder of images (default: 14277)")
    p.add_argument("--json-output", default=None,
                   help="Optional JSON result path (JSON is not written by default)")
    p.add_argument("--txt-output", default="omr_results.txt", help="TXT summary path")
    p.add_argument("--template", default=None,
                   help="Optional ROI template JSON (auto-scaled to target size)")
    p.add_argument("--rules", default=None,
                   help="Optional validation rules JSON created by the GUI")
    p.add_argument("--target-size", nargs=2, type=int, default=list(TARGET_SIZE),
                   metavar=("W", "H"), help="Normalized canvas size (default: 1000 2400)")
    p.add_argument("--fill-threshold", type=float, default=FILL_THRESHOLD,
                   help=f"Main fill-ratio threshold (default: {FILL_THRESHOLD})")
    p.add_argument("--partial-threshold", type=float, default=PARTIAL_THRESHOLD,
                   help="Binary fill ratio for faint marks (default: "
                        f"{PARTIAL_THRESHOLD})")
    p.add_argument("--partial-dominance", type=float, default=PARTIAL_DOMINANCE,
                   help="Factor by which a mark must beat the runner-up "
                        f"(default: {PARTIAL_DOMINANCE})")
    p.add_argument("--partial-ink-min", type=float, default=PARTIAL_INK_MIN,
                   help="Minimum red-channel darkness for a partial pencil mark "
                        f"(default: {PARTIAL_INK_MIN})")
    p.add_argument("--ocr-backend", choices=("easyocr", "paddleocr", "none"),
                   default="easyocr", help="OCR backend (default: easyocr)")
    p.add_argument("--ocr-gpu", action="store_true", help="Use GPU for easyocr")
    p.add_argument("--debug-dir", default="omr_debug", help="Debug image folder")
    p.add_argument("--no-debug", action="store_true", help="Disable debug images")
    p.add_argument("--calibration", action="store_true",
                   help="Draw row numbers and raw fiducial/timing-bar markers")
    p.add_argument("--quiet", action="store_true",
                   help="Do not print the full JSON object to stdout")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.no_debug:
        args.debug_dir = ""
    if args.calibration and not args.debug_dir:
        args.debug_dir = "omr_debug"

    if args.template:
        print(f"[INFO] Using template: {args.template}")
    if args.rules:
        print(f"[INFO] Using validation rules: {args.rules}")

    def _progress(index: int, total: int, name: str) -> None:
        print(f"[INFO] Scanning {index}/{total}: {name}")

    results, errors = scan_folder(
        args.target, template=args.template, rules=args.rules,
        target_size=tuple(args.target_size), fill_threshold=args.fill_threshold,
        partial_threshold=args.partial_threshold,
        partial_dominance=args.partial_dominance,
        partial_ink_min=args.partial_ink_min,
        ocr_backend=args.ocr_backend, ocr_gpu=args.ocr_gpu,
        debug_dir=args.debug_dir, calibration=args.calibration,
        progress=_progress if not args.quiet else None)
    for error in errors:
        print(f"[ERROR] {error}", file=sys.stderr)

    if not results:
        return 1

    for result in results:
        print(f"[INFO] {os.path.basename(result['image'])} -> {result['status']} | "
              f"{summary_line(result)}")

    payload: Any = results[0] if len(results) == 1 else results
    if args.json_output:
        with open(args.json_output, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
    with open(args.txt_output, "w", encoding="utf-8") as fh:
        for result in results:
            fh.write(summary_line(result, include_flags=False) + "\n")

    ok_count = sum(1 for r in results if r["status"] == "OK")
    print(f"[SUMMARY] {ok_count}/{len(results)} OK, "
          f"{len(results) - ok_count} REVIEW_NEEDED, {len(errors)} error(s)")
    suffix = f" | JSON: {args.json_output}" if args.json_output else ""
    print(f"[SUCCESS] TXT: {args.txt_output}{suffix} ({len(results)} sheet(s))")
    if not args.quiet:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())