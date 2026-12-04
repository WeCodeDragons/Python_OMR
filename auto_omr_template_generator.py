import cv2
import numpy as np
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

# Optional OCR backends for semantic field & orientation verification
try:
    from paddleocr import PaddleOCR
    HAS_PADDLE = True
except ImportError:
    HAS_PADDLE = False

try:
    import easyocr
    HAS_EASYOCR = True
except ImportError:
    HAS_EASYOCR = False


class AutoOMRTemplateGenerator:
    """
    Automatically analyzes an OMR sheet image using:
    1. Orientation lock so the image is never flipped/upside-down.
    2. Detection of the 4 corner printed margin registration squares + perspective warp.
    3. Robust bubble detection with row/col topology inference.
    4. Semantic OCR anchoring when OCR backends are available.
    """

    def __init__(self, target_width: Optional[int] = 1120, target_height: Optional[int] = 1600, use_ocr: bool = True):
        self.target_w = target_width
        self.target_h = target_height
        self.use_ocr = use_ocr
        self._paddle = None
        self._easy = None

        if self.use_ocr:
            if HAS_PADDLE:
                try:
                    self._paddle = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
                except Exception:
                    self._paddle = None
            elif HAS_EASYOCR:
                try:
                    self._easy = easyocr.Reader(["en"], gpu=False, verbose=False)
                except Exception:
                    self._easy = None

    def _run_ocr(self, img: np.ndarray) -> list[dict]:
        """Runs available OCR and returns standardized detections."""
        detections = []
        if self._paddle is not None:
            try:
                result = self._paddle.ocr(img, cls=True)
            except Exception:
                result = None
            if result and result[0]:
                for line in result[0]:
                    pts = np.array(line[0], dtype=np.float32)
                    text = line[1][0].strip()
                    x1, y1 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
                    x2, y2 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
                    detections.append({
                        "text": text,
                        "bbox": (x1, y1, x2, y2),
                        "center": ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                    })
        elif self._easy is not None:
            try:
                result = self._easy.readtext(img)
            except Exception:
                result = []
            for bbox_pts, text, _conf in result:
                pts = np.array(bbox_pts, dtype=np.float32)
                x1, y1 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
                x2, y2 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
                detections.append({
                    "text": text.strip(),
                    "bbox": (x1, y1, x2, y2),
                    "center": ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                })
        return detections

    def ensure_upright_orientation(self, img: np.ndarray) -> np.ndarray:
        """Guarantees the image is upright before perspective warping."""
        h, w = img.shape[:2]
        if w > h:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            h, w = img.shape[:2]

        header_keywords = ("ROLL", "NUMBER", "RESPONSE", "QUESTION", "SKETCH", "PAPER")
        footer_keywords = ("SIGNATURE", "CANDIDATE", "SUPERVISOR", "OFFICE", "INVIGILATOR")

        if self._paddle is not None or self._easy is not None:
            scale = 800.0 / max(h, w)
            small = cv2.resize(img, (int(w * scale), int(h * scale)))
            sh = small.shape[0]
            ocr_hits = self._run_ocr(small)
            top_score = 0
            bottom_score = 0
            for item in ocr_hits:
                txt = item["text"].upper()
                cy = item["center"][1]
                is_top = cy < sh * 0.45
                is_bottom = cy > sh * 0.65
                if any(k in txt for k in header_keywords):
                    top_score += 1 if is_top else -1
                if any(k in txt for k in footer_keywords):
                    bottom_score += 1 if is_bottom else -1
            if (top_score + bottom_score) < 0:
                img = cv2.rotate(img, cv2.ROTATE_180)
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, inv = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)
            top_ink = float(np.sum(inv[: int(h * 0.25), :]))
            bot_ink = float(np.sum(inv[int(h * 0.75):, :]))
            if bot_ink > top_ink * 1.35:
                img = cv2.rotate(img, cv2.ROTATE_180)
        return img

    def detect_margin_squares(self, img: np.ndarray) -> np.ndarray:
        """Detects 4 corner margin registration squares and returns [TL,TR,BR,BL]."""
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 110, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []

        min_side = min(w, h) * 0.020
        max_side = min(w, h) * 0.060
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            aspect = cw / float(ch) if ch > 0 else 0
            area = cv2.contourArea(cnt)
            extent = area / float(cw * ch) if (cw * ch) > 0 else 0
            if (min_side <= cw <= max_side) and (min_side <= ch <= max_side):
                if (0.75 <= aspect <= 1.3) and (extent >= 0.80):
                    cx, cy = x + cw / 2.0, y + ch / 2.0
                    candidates.append((cx, cy, area))

        if len(candidates) < 3:
            raise ValueError(
                f"Expected 4 corner margin squares, but found {len(candidates)}. "
                "Ensure the printed black squares are visible."
            )

        pts = np.array([(c[0], c[1]) for c in candidates], dtype=np.float32)
        areas = np.array([c[2] for c in candidates], dtype=np.float32)

        def _pick(mask, score_fn):
            idxs = np.where(mask)[0]
            if len(idxs) == 0:
                return None
            ranked = sorted(idxs, key=lambda i: (score_fn(i), areas[i]), reverse=True)
            return int(ranked[0])

        cx_img, cy_img = w / 2.0, h / 2.0
        quadrants = {
            "tl": _pick((pts[:, 0] < cx_img) & (pts[:, 1] < cy_img), lambda i: -(pts[i, 0] + pts[i, 1])),
            "tr": _pick((pts[:, 0] >= cx_img) & (pts[:, 1] < cy_img), lambda i: pts[i, 0] - pts[i, 1]),
            "br": _pick((pts[:, 0] >= cx_img) & (pts[:, 1] >= cy_img), lambda i: pts[i, 0] + pts[i, 1]),
            "bl": _pick((pts[:, 0] < cx_img) & (pts[:, 1] >= cy_img), lambda i: pts[i, 1] - pts[i, 0]),
        }

        selected = {k: (pts[v].copy() if v is not None else None) for k, v in quadrants.items()}
        missing = [k for k, v in selected.items() if v is None]
        if len(missing) == 1:
            m = missing[0]
            tl, tr, br, bl = selected["tl"], selected["tr"], selected["br"], selected["bl"]
            if m == "br" and tl is not None and tr is not None and bl is not None:
                selected["br"] = tr + bl - tl
            elif m == "bl" and tl is not None and tr is not None and br is not None:
                selected["bl"] = tl + br - tr
            elif m == "tr" and tl is not None and br is not None and bl is not None:
                selected["tr"] = tl + br - bl
            elif m == "tl" and tr is not None and br is not None and bl is not None:
                selected["tl"] = tr + bl - br
            missing = [k for k, v in selected.items() if v is None]

        if missing:
            if len(candidates) < 4:
                raise ValueError(
                    f"Expected 4 corner margin squares, but found {len(candidates)}. "
                    "Ensure the printed black squares are visible."
                )
            tl = pts[np.argmin(pts[:, 0] + pts[:, 1])]
            tr = pts[np.argmax(pts[:, 0] - pts[:, 1])]
            br = pts[np.argmax(pts[:, 0] + pts[:, 1])]
            bl = pts[np.argmin(pts[:, 0] - pts[:, 1])]
            return np.array([tl, tr, br, bl], dtype=np.float32)

        return np.array([selected[k] for k in ("tl", "tr", "br", "bl")], dtype=np.float32)

    def load_and_normalize(self, image_path: str) -> tuple[np.ndarray, np.ndarray]:
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Could not load image at: {image_path}")

        img = self.ensure_upright_orientation(img)
        src_pts = self.detect_margin_squares(img)
        tl, tr, br, bl = src_pts

        if self.target_w is None:
            width_top = np.linalg.norm(tr - tl)
            width_bottom = np.linalg.norm(br - bl)
            self.target_w = int(round(max(width_top, width_bottom)))
        if self.target_h is None:
            height_left = np.linalg.norm(bl - tl)
            height_right = np.linalg.norm(br - tr)
            self.target_h = int(round(max(height_left, height_right)))

        dst_pts = np.array([
            [0, 0], [self.target_w - 1, 0],
            [self.target_w - 1, self.target_h - 1], [0, self.target_h - 1]
        ], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(img, matrix, (self.target_w, self.target_h))
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        block_size = max(15, int(round(self.target_w * 0.022)) | 1)
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, block_size, 12
        )
        return warped, thresh

    def _infer_grid_dimensions(self, box_list: list[tuple[int, int, int, int]]) -> tuple[int, int]:
        centers = sorted([(x + w / 2.0, y + h / 2.0) for (x, y, w, h) in box_list])
        xs = sorted([c[0] for c in centers])
        ys = sorted([c[1] for c in centers])
        tol = max(10.0, self.target_w * 0.0125)

        def count_tracks(vals: list[float]) -> int:
            if not vals:
                return 0
            tracks = [[vals[0]]]
            for v in vals[1:]:
                if abs(v - float(np.mean(tracks[-1]))) <= tol:
                    tracks[-1].append(v)
                else:
                    tracks.append([v])
            return len(tracks)

        return count_tracks(ys), count_tracks(xs)

    def detect_bubbles(self, thresh: np.ndarray) -> list[tuple[int, int, int, int]]:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: list[tuple[int, int, int, int]] = []

        min_b = max(10, int(self.target_w * 0.011))
        max_b = max(24, int(self.target_w * 0.030))

        def _add(cx: float, cy: float, bw: float, bh: float) -> None:
            x = int(round(cx - bw / 2))
            y = int(round(cy - bh / 2))
            bw_i = int(round(bw))
            bh_i = int(round(bh))
            Hh, Ww = thresh.shape[:2]
            x = max(0, min(x, Ww - bw_i))
            y = max(0, min(y, Hh - bh_i))
            roi = thresh[y:y + bh_i, x:x + bw_i]
            if roi.size == 0:
                return
            ink = float(np.count_nonzero(roi)) / float(roi.size)
            if ink < 0.06 or ink > 0.96:
                return
            candidates.append((x, y, bw_i, bh_i))

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if not (min_b <= w <= max_b and min_b <= h <= max_b):
                continue
            aspect_ratio = w / float(h) if h > 0 else 0
            if not (0.70 <= aspect_ratio <= 1.45):
                continue
            hull = cv2.convexHull(cnt)
            area = cv2.contourArea(hull)
            peri = cv2.arcLength(hull, True)
            circ = (4 * np.pi * area / (peri ** 2)) if peri > 0 else 0
            if circ < 0.58:
                continue
            _add(x + w / 2.0, y + h / 2.0, float(w), float(h))

        inv = cv2.bitwise_not(thresh)
        blur = cv2.GaussianBlur(inv, (5, 5), 1)
        try:
            circles = cv2.HoughCircles(
                blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(12, int(self.target_w * 0.012)),
                param1=60, param2=18,
                minRadius=max(6, int(self.target_w * 0.006)),
                maxRadius=max(12, int(self.target_w * 0.015))
            )
        except cv2.error:
            circles = None
        if circles is not None:
            for cx, cy, r in np.around(circles[0]).astype(int):
                d = int(r * 2)
                if min_b <= d <= max_b:
                    _add(float(cx), float(cy), float(d), float(d))

        if not candidates:
            return []
        centers = np.array([[x + w / 2.0, y + h / 2.0] for x, y, w, h in candidates])
        order = sorted(range(len(candidates)), key=lambda i: (candidates[i][2] * candidates[i][3]), reverse=True)
        keep: list[int] = []
        min_dist = max(10.0, self.target_w * 0.009)
        for i in order:
            if all(np.linalg.norm(centers[i] - centers[k]) >= min_dist for k in keep):
                keep.append(i)
        return [candidates[i] for i in keep]

    def _split_cluster_by_x_gaps(self, boxes: list[tuple[int, int, int, int]]) -> list[list[tuple[int, int, int, int]]]:
        if len(boxes) < 4:
            return [boxes]
        xs_arr = np.array(sorted(b[0] + b[2] / 2.0 for b in boxes))
        uniq_x = np.unique(np.round(xs_arr / 2.0) * 2.0)
        uniq_x.sort()
        if len(uniq_x) <= 1:
            return [boxes]
        gaps = np.diff(uniq_x)
        if len(gaps) == 0:
            return [boxes]
        med_gap = float(np.median(gaps[gaps > 0])) if np.any(gaps > 0) else 20.0
        split_thresh = max(self.target_w * 0.025, med_gap * 2.5)
        split_xs = []
        for i, g in enumerate(gaps):
            if g >= split_thresh:
                split_xs.append((uniq_x[i] + uniq_x[i + 1]) / 2.0)
        if not split_xs:
            return [boxes]
        bands: list[list[tuple[int, int, int, int]]] = [[] for _ in range(len(split_xs) + 1)]
        for b in boxes:
            cx = b[0] + b[2] / 2.0
            bi = 0
            while bi < len(split_xs) and cx > split_xs[bi]:
                bi += 1
            bands[bi].append(b)
        return [band for band in bands if len(band) >= 4]

    def cluster_bubbles_into_grids(self, bubbles: list[tuple[int, int, int, int]]) -> list[list[tuple[int, int, int, int]]]:
        if not bubbles:
            return []
        centers = np.array([[x + w / 2.0, y + h / 2.0] for (x, y, w, h) in bubbles])
        visited = np.zeros(len(bubbles), dtype=bool)
        clusters: list[list[tuple[int, int, int, int]]] = []
        max_dist = self.target_w * 0.034

        for i in range(len(bubbles)):
            if visited[i]:
                continue
            queue = [i]
            visited[i] = True
            cluster_indices = []
            while queue:
                curr = queue.pop(0)
                cluster_indices.append(curr)
                dists = np.linalg.norm(centers - centers[curr], axis=1)
                neighbors = np.where((dists <= max_dist) & (~visited))[0]
                for n in neighbors:
                    visited[n] = True
                    queue.append(n)
            if len(cluster_indices) >= 4:
                cluster_boxes = [bubbles[idx] for idx in cluster_indices]
                clusters.extend(self._split_cluster_by_x_gaps(cluster_boxes))

        merged: list[list[tuple[int, int, int, int]]] = []
        used = [False] * len(clusters)
        for i, c in enumerate(clusters):
            if used[i]:
                continue
            xs = [b[0] for b in c]; ys = [b[1] for b in c]
            x2s = [b[0] + b[2] for b in c]; y2s = [b[1] + b[3] for b in c]
            bb = [min(xs), min(ys), max(x2s), max(y2s)]
            cur = list(c)
            used[i] = True
            changed = True
            while changed:
                changed = False
                for j, c2 in enumerate(clusters):
                    if used[j]:
                        continue
                    xs2 = [b[0] for b in c2]; ys2 = [b[1] for b in c2]
                    x2s2 = [b[0] + b[2] for b in c2]; y2s2 = [b[1] + b[3] for b in c2]
                    bb2 = [min(xs2), min(ys2), max(x2s2), max(y2s2)]
                    x_gap = max(0, max(bb[0], bb2[0]) - min(bb[2], bb2[2]))
                    y_gap = max(0, max(bb[1], bb2[1]) - min(bb[3], bb2[3]))
                    x_overlap = min(bb[2], bb2[2]) - max(bb[0], bb2[0])
                    y_overlap = min(bb[3], bb2[3]) - max(bb[1], bb2[1])
                    min_h = max(1, min(bb[3] - bb[1], bb2[3] - bb2[1]))
                    min_w = max(1, min(bb[2] - bb[0], bb2[2] - bb2[0]))
                    w1 = bb[2] - bb[0]; w2 = bb2[2] - bb2[0]
                    cx1 = (bb[0] + bb[2]) / 2.0; cx2 = (bb2[0] + bb2[2]) / 2.0
                    same_col = x_overlap > min_w * 0.6 and abs(cx1 - cx2) < max(w1, w2) * 0.6
                    h1 = bb[3]-bb[1]; h2 = bb2[3]-bb2[1]
                    tall_merge = same_col and y_gap <= self.target_h * 0.10
                    # don't merge a tiny strip into a tall grid (e.g. qp_code into MCQ)
                    if tall_merge and min(h1,h2) < self.target_h * 0.06 and max(h1,h2) > self.target_h * 0.25:
                        # block merging small top strips (qp_code) into tall columns, but allow bottom fragments
                        small_bb = bb2 if h2 < h1 else bb
                        tall_bb = bb if h2 < h1 else bb2
                        if small_bb[1] < tall_bb[1] + (tall_bb[3]-tall_bb[1]) * 0.2:
                            tall_merge = False
                    side_merge = x_gap <= self.target_w * 0.015 and y_overlap > min_h * 0.6 and abs(cx1-cx2) < max(w1,w2)
                    merged_w = max(bb[2], bb2[2]) - min(bb[0], bb2[0])
                    max_allowed_w = self.target_w * 0.20
                    if (tall_merge or side_merge) and merged_w <= max_allowed_w and w2 <= max_allowed_w:
                        cur.extend(c2)
                        xs = [b[0] for b in cur]; ys = [b[1] for b in cur]
                        x2s = [b[0] + b[2] for b in cur]; y2s = [b[1] + b[3] for b in cur]
                        bb = [min(xs), min(ys), max(x2s), max(y2s)]
                        used[j] = True
                        changed = True
            merged.append(cur)
        return merged

    def classify_and_format_fields(
        self,
        clusters: list[list[tuple[int, int, int, int]]],
        ocr_anchors: list[dict]
    ) -> list[dict]:
        fields = []
        mcq_clusters = []
        W, H = float(self.target_w), float(self.target_h)

        roll_anchor_ny = None
        qp_anchor_ny = None
        for item in ocr_anchors:
            txt = item["text"].upper()
            if "ROLL" in txt:
                roll_anchor_ny = item["center"][1] / H
            elif "QUESTION PAPER" in txt or "CODE OF" in txt:
                qp_anchor_ny = item["center"][1] / H

        for box_list in clusters:
            xs = [b[0] for b in box_list]
            ys = [b[1] for b in box_list]
            x2s = [b[0] + b[2] for b in box_list]
            y2s = [b[1] + b[3] for b in box_list]
            x_min, y_min, x_max, y_max = min(xs), min(ys), max(x2s), max(y2s)
            nw = (x_max - x_min) / W
            nh = (y_max - y_min) / H
            ny_min = y_min / H
            ny_max = y_max / H
            inferred_rows, inferred_cols = self._infer_grid_dimensions(box_list)

            is_roll_region = (ny_max < 0.29 and nh > 0.10 and 0.09 <= nw <= 0.22)
            if roll_anchor_ny is not None:
                is_roll_region = is_roll_region and (ny_min >= roll_anchor_ny - 0.03)

            if is_roll_region:
                fields.append({
                    "name": "rollno",
                    "kind": "grid",
                    "omr_roi": [int(x_min), int(y_min), int(x_max), int(y_max)],
                    "hw_roi": None,
                    "cols": inferred_cols if 4 <= inferred_cols <= 12 else 5,
                    "rows": inferred_rows if 4 <= inferred_rows <= 12 else 10,
                    "valid_digits": "1,2,3,4,5,6,7,8,9,0"
                })
            elif (0.24 <= ny_min <= 0.32 and nh < 0.05 and 0.06 <= nw <= 0.20) or (
                qp_anchor_ny is not None and abs(ny_min - qp_anchor_ny) < 0.05 and nh < 0.06
            ):
                fields.append({
                    "name": "qp_code",
                    "kind": "grid",
                    "omr_roi": [int(x_min), int(y_min), int(x_max), int(y_max)],
                    "hw_roi": None,
                    "cols": 1,
                    "rows": inferred_cols if inferred_cols >= 4 else 5,
                    "valid_digits": ",".join(str(i) for i in range(1, max(5, inferred_cols) + 1))
                })
            elif ny_min >= 0.27 and nh > 0.30 and 0.05 <= nw <= 0.20:
                mcq_clusters.append((x_min, y_min, x_max, y_max, inferred_rows, inferred_cols))

        mcq_clusters.sort(key=lambda rect: rect[0])
        current_q = 1
        for x_min, y_min, x_max, y_max, inf_rows, inf_cols in mcq_clusters:
            q_count = inf_rows if 10 <= inf_rows <= 35 else 25
            opt_count = inf_cols if inf_cols in (4, 5) else 4
            valid_opts = ",".join(["A", "B", "C", "D", "E"][:opt_count])
            fields.append({
                "name": f"MCQ Answers{current_q}-{current_q + q_count - 1}",
                "kind": "grid",
                "omr_roi": [int(x_min), int(y_min), int(x_max), int(y_max)],
                "hw_roi": None,
                "cols": q_count,
                "rows": opt_count,
                "valid_digits": valid_opts
            })
            current_q += q_count
        return fields

    def detect_serial_number_box(self, thresh: np.ndarray, ocr_anchors: list[dict]) -> Optional[dict]:
        W, H = float(self.target_w), float(self.target_h)
        for item in ocr_anchors:
            txt = item["text"].upper()
            x1, y1, x2, y2 = item["bbox"]
            if "RESPONSE SHEET" in txt or "SR. NO" in txt or "SERIAL" in txt:
                box_x1 = max(int(W * 0.69), int(x1 - W * 0.022))
                box_y1 = int(y2 + H * 0.003)
                box_x2 = min(int(W * 0.985), int(x2 + W * 0.022))
                box_y2 = int(y2 + H * 0.043)
                return {
                    "name": "Serial No. (Top Right Printed)",
                    "kind": "printed",
                    "omr_roi": None,
                    "hw_roi": [box_x1, box_y1, box_x2, box_y2],
                    "cols": 0,
                    "rows": 10,
                    "valid_digits": "all"
                }
        contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            nx, ny, nw, nh = x / W, y / H, w / W, h / H
            if (0.71 <= nx <= 0.79) and (0.17 <= ny <= 0.22) and (0.20 <= nw <= 0.27) and (0.037 <= nh <= 0.072):
                return {
                    "name": "Serial No. (Top Right Printed)",
                    "kind": "printed",
                    "omr_roi": None,
                    "hw_roi": [int(x + w * 0.055), int(y + h * 0.32), int(x + w * 0.945), int(y + h * 0.93)],
                    "cols": 0,
                    "rows": 10,
                    "valid_digits": "all"
                }
        return None

    def generate_template(self, image_path: str, output_json_path: str, debug_img_path: str = None) -> dict:
        resized, thresh = self.load_and_normalize(image_path)
        header_cutoff = int(self.target_h * 0.33)
        ocr_anchors = self._run_ocr(resized[:header_cutoff, :]) if self.use_ocr else []

        bubbles = self.detect_bubbles(thresh)
        clusters = self.cluster_bubbles_into_grids(bubbles)
        fields = self.classify_and_format_fields(clusters, ocr_anchors)

        serial_field = self.detect_serial_number_box(thresh, ocr_anchors)
        if serial_field:
            fields.append(serial_field)

        ocr_engine = "paddleocr" if self._paddle else ("easyocr" if self._easy else "none")
        template_data = {
            "template_name": "Auto Generated OMR Template",
            "canvas": [self.target_w, self.target_h],
            "source_image": Path(image_path).name,
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "multiple_bubbles_allowed": True,
            "barcode_roi": None,
            "fiducial_margin_mode": "inner_printed_squares",
            "orientation_locked": True,
            "ocr_engine": ocr_engine,
            "fields": fields
        }

        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(template_data, f, indent=2)

        if debug_img_path:
            vis = resized.copy()
            for field in fields:
                roi = field["omr_roi"] or field["hw_roi"]
                color = (0, 200, 0) if field["kind"] == "grid" else (255, 100, 0)
                if roi:
                    cv2.rectangle(vis, (roi[0], roi[1]), (roi[2], roi[3]), color, 2)
                    cv2.putText(vis, field["name"], (roi[0], max(15, roi[1] - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            cv2.imwrite(debug_img_path, vis)

        return template_data


if __name__ == "__main__":
    try:
        generator = AutoOMRTemplateGenerator()
        template = generator.generate_template(
            image_path="omr1.jpeg",
            output_json_path="omr_template_auto.json",
            debug_img_path="omr_template_preview.png"
        )
        print(
            f"Successfully generated template ({template['canvas'][0]}x{template['canvas'][1]}) "
            f"with {len(template['fields'])} fields."
        )
    except Exception as e:
        print(f"Error generating OMR template: {e}")
