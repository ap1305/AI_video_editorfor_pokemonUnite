r"""
gameplay_extracter/extract_matches.py
======================================
Standalone Pokemon Unite match extractor.

Takes a YouTube URL  OR  a local video file.
Finds ONLY real gameplay (GO to Time's Up / surrender end) using the
calibrated in-game countdown timer as the sole reliable HUD signal.
Exports every validated match as a lossless stream-copy MP4.

Usage
-----
  .venv\Scripts\python.exe gameplay_extracter/extract_matches.py
  .venv\Scripts\python.exe gameplay_extracter/extract_matches.py <url_or_path>

Dependencies
------------
  pip install opencv-python easyocr yt-dlp
  ffmpeg must be on PATH

Outputs
-------
  gameplay_extracter/output/<vod>_match_NNN_<start>s_to_<end>s.mp4
  gameplay_extracter/debug/timeline_<vod>.json
  gameplay_extracter/debug/rejected_<vod>.json
  gameplay_extracter/debug/<vod>_timer_roi_debug.jpg
"""

import json
import math
import os
import re
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

# WINDOWS / OpenMP GUARD -- MUST run before cv2 / numpy / easyocr (torch) import.
# easyocr ships PyTorch, which bundles its own libiomp5md.dll; OpenCV bundles one
# too. When both get linked the process aborts with "OMP Error #15: Initializing
# libiomp5md.dll, but found libiomp5md.dll already initialized." That abort is
# exactly what killed extraction the moment OCR initialized. Allowing the
# duplicate runtime is the supported workaround for this stack.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Windows consoles default to cp1252, which cannot encode the emoji that appear
# in YouTube VOD titles/filenames (e.g. the 🔴 "LIVE" marker). A bare print() of
# such a path raises UnicodeEncodeError and aborts the run. Force UTF-8 on the
# streams and degrade gracefully if a glyph still can't be shown.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Paths (all relative to this file so the tool is truly self-contained)
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(_HERE, "output")
DEBUG_DIR  = os.path.join(_HERE, "debug")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DEBUG_DIR,  exist_ok=True)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _fmt_t(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def _ffprobe_duration(path: str) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=60,
        )
        return float(out.stdout.strip())
    except Exception:
        return 0.0


def _yt_dlp_download(url: str) -> str:
    """
    Download best quality video+audio from a YouTube URL using yt-dlp.
    Quality is NOT compromised: best available video+audio, merged to mp4.
    """
    out_template = os.path.join(OUTPUT_DIR, "%(title)s [%(id)s].%(ext)s")
    cmd = [
        "yt-dlp",
        "-f", "bestvideo+bestaudio/best",
        "--merge-output-format", "mp4",
        "--output", out_template,
        "--no-playlist",
        url,
    ]
    print(f"\nDownloading: {url}")
    print("(best quality video+audio -- this may take a while for long VODs)\n")
    result = subprocess.run(cmd, capture_output=False, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"yt-dlp failed with exit code {result.returncode}")

    # Find most recently modified mp4 in OUTPUT_DIR
    mp4s = sorted(
        [os.path.join(OUTPUT_DIR, f) for f in os.listdir(OUTPUT_DIR)
         if f.lower().endswith(".mp4") and "[" in f],
        key=os.path.getmtime, reverse=True,
    )
    if not mp4s:
        raise RuntimeError("yt-dlp finished but no mp4 found in output/")
    path = mp4s[0]
    print(f"\nDownload complete: {path}")
    return path


# ---------------------------------------------------------------------------
# Timer / HUD detection
# ---------------------------------------------------------------------------

class MatchExtractor:
    """
    State-machine full-match extractor for Pokemon Unite VODs.

    Phase 1  CALIBRATION   36-frame scan to locate the in-game countdown timer.
    Phase 2  COARSE SCAN   1 frame / coarse_step_sec, score each via timer structure.
    Phase 3  STATE MACHINE Hysteresis: stable HUD -> IN_MATCH; long HUD absence -> end.
    Phase 4  VALIDATION    OCR reads the timer digits and checks they count down ~1s/s.
    Phase 5  REFINEMENT    1s fine scan to snap exact GO / Time's Up boundaries.
    Phase 6  EXPORT        FFmpeg stream-copy (lossless, no re-encode).
    """

    def __init__(
        self,
        coarse_step_sec: float = 4.0,
        fine_step_sec: float = 1.0,
        analysis_width: int = 1280,
        # RECALL-tuned defaults: the in-game HUD detector fires only on a fraction
        # of frames in heavily-compressed / overlaid portrait streams, so a short
        # exit gap and a high presence bar used to SPLIT one match into fragments
        # and then drop them (too-short / too-sparse) -- losing whole gameplays.
        # Validated against two 90-min VODs: bridging gaps up to ~50s and relaxing
        # the gates recovers every match with no false positives (matches are
        # separated by minutes of lobby/queue, far wider than the bridge).
        enter_consecutive: int = 2,       # enter on 2 HUD hits (sparse detection)
        exit_gap_sec: float = 50.0,       # bridge intra-match HUD flicker up to ~50s
        min_match_sec: float = 240.0,     # allow short surrender matches; still kills draft/menu fragments
        max_match_sec: float = 1200.0,    # reject anything longer (detector-stuck guard)
        start_pre_pad_sec: float = 6.0,
        end_post_pad_sec: float = 14.0,        # hold AFTER the Time's Up / result screen is reached
        result_fallback_pad_sec: float = 30.0,  # pad after HUD loss when no result anchor is found
        structure_threshold: float = 0.70,
        ocr_consistency_min: float = 0.50,
        ocr_min_readings: int = 5,
        presence_ratio_min: float = 0.40,  # genuine but sparsely-detected matches must survive
        timer_cx_band: Tuple[float, float] = (0.40, 0.60),
        # The Pokemon Unite match countdown is ALWAYS rendered at the top-centre
        # of the play area. Restricting calibration to this central column stops
        # it from locking onto the off-centre ally-portrait / HP-bar cluster,
        # whose level numbers and bars read as digit-like blobs.
        use_ocr: bool = True,
    ):
        self.coarse_step        = float(coarse_step_sec)
        self.fine_step          = float(fine_step_sec)
        self.analysis_width     = int(analysis_width)
        self.enter_consecutive  = int(enter_consecutive)
        self.exit_gap_sec       = float(exit_gap_sec)
        self.min_match_sec      = float(min_match_sec)
        self.max_match_sec      = float(max_match_sec)
        self.start_pre_pad      = float(start_pre_pad_sec)
        self.end_post_pad       = float(end_post_pad_sec)
        self.result_fallback_pad = float(result_fallback_pad_sec)
        self.structure_threshold = float(structure_threshold)
        self.ocr_consistency_min = float(ocr_consistency_min)
        self.ocr_min_readings   = int(ocr_min_readings)
        self.presence_ratio_min = float(presence_ratio_min)
        self.timer_cx_band      = (float(timer_cx_band[0]), float(timer_cx_band[1]))
        self.use_ocr            = bool(use_ocr)
        self.timer_roi: Optional[Tuple[int, int, int, int]] = None
        self._ocr_engine        = None
        self._easyocr_reader    = None
        self.templates          = self._load_templates()

    # ------------------------------------------------------------ end anchors

    def _load_templates(self) -> Dict[str, np.ndarray]:
        """End-of-match anchors: the 'Time's Up' banner and the win/lose result
        screen. Used to snap the cut to the exact stats screen rather than a
        blunt fixed pad. Both are optional -- absence just falls back to padding.
        Located relative to the project root so the tool stays runnable from any
        working directory."""
        tdir = os.path.join(_HERE, "..", "assets", "templates", "pokemon_unite")
        out: Dict[str, np.ndarray] = {}
        for key, fname in (("time_up", "time_up.png"), ("result", "result_screen.png")):
            path = os.path.join(tdir, fname)
            if os.path.exists(path):
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    out[key] = img
        return out

    def _find_end_anchor(self, cap: cv2.VideoCapture,
                         t_lo: float, t_hi: float) -> Optional[float]:
        """Scan [t_lo, t_hi] for the 'Time's Up' / result-screen templates that
        appear right after the HUD vanishes. Returns the VOD time of the best
        match (the moment the stats screen lands) or None."""
        if not self.templates:
            return None
        best_t, best_score = None, 0.0
        for key in ("time_up", "result"):
            tpl0 = self.templates.get(key)
            if tpl0 is None:
                continue
            t = t_lo
            while t <= t_hi:
                frame = self._grab_frame(cap, t)
                if frame is not None:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    for s in (0.6, 0.85, 1.1, 1.4):
                        tpl = cv2.resize(tpl0, None, fx=s, fy=s)
                        if tpl.shape[0] >= gray.shape[0] or tpl.shape[1] >= gray.shape[1]:
                            continue
                        res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
                        _, mx, _, _ = cv2.minMaxLoc(res)
                        if mx > best_score:
                            best_score, best_t = mx, t
                t += 2.0
        return best_t if best_score >= 0.62 else None

    # ------------------------------------------------------------------ frame

    def _grab_frame(self, cap: cv2.VideoCapture, t_sec: float) -> Optional[np.ndarray]:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_sec) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        h, w = frame.shape[:2]
        scale = self.analysis_width / float(w)
        return cv2.resize(frame, (self.analysis_width, max(2, int(h * scale))))

    # ----------------------------------------------- digit-cluster detection

    def _digit_layers(self, region_bgr: np.ndarray
                      ) -> List[Tuple[str, np.ndarray, np.ndarray]]:
        """
        Two timer styles in Unite:
          normal phase    : WHITE digits on dark translucent plate
          Final Stretch   : RED/ORANGE digits on bright YELLOW plate
        """
        gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
        v    = region_bgr.max(axis=2)
        bright_mask = (((v >= 190) & (gray >= 140)) * 255).astype(np.uint8)
        g = region_bgr[:, :, 1].astype(np.int16)
        r = region_bgr[:, :, 2].astype(np.int16)
        redness   = np.clip(r - g, 0, 255).astype(np.uint8)
        red_mask  = (((redness >= 60) & (r >= 150)) * 255).astype(np.uint8)
        return [("bright", bright_mask, v.astype(np.uint8)),
                ("red",    red_mask,    redness)]

    def _cluster_in_mask(self, mask: np.ndarray, gray: np.ndarray
                         ) -> Tuple[float, Optional[Tuple[int, int, int, int]]]:
        band_h = mask.shape[0]
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        comps = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if h < 8 or h > band_h * 0.95:
                continue
            if w > h * 1.6 or area < 12:
                continue
            comps.append((x, y, w, h, cents[i][0], cents[i][1]))
        if len(comps) < 3:
            return 0.0, None
        comps.sort(key=lambda c: c[4])
        best_score, best_bbox = 0.0, None
        used = [False] * len(comps)
        for i in range(len(comps)):
            if used[i]:
                continue
            group = [comps[i]]
            used[i] = True
            for j in range(i + 1, len(comps)):
                if used[j]:
                    continue
                last, cand = group[-1], comps[j]
                h_ref    = max(last[3], cand[3])
                same_line = abs(cand[5] - last[5]) < h_ref * 0.6
                close     = (cand[0] - (last[0] + last[2])) < h_ref * 1.2
                similar   = 0.4 < (cand[3] / max(1, last[3])) < 2.5
                if same_line and close and similar:
                    group.append(cand)
                    used[j] = True
            if not (3 <= len(group) <= 7):
                continue
            gx1 = min(g[0] for g in group)
            gy1 = min(g[1] for g in group)
            gx2 = max(g[0] + g[2] for g in group)
            gy2 = max(g[1] + g[3] for g in group)
            gw, gh = gx2 - gx1, gy2 - gy1
            if gh == 0:
                continue
            aspect = gw / float(gh)
            if not (1.3 <= aspect <= 5.0):
                continue
            pad = max(2, gh // 4)
            py1, py2 = max(0, gy1 - pad), min(mask.shape[0], gy2 + pad)
            px1, px2 = max(0, gx1 - pad), min(mask.shape[1], gx2 + pad)
            sub_gray = gray[py1:py2, px1:px2]
            sub_mask = mask[py1:py2, px1:px2] > 0
            if sub_mask.any() and (~sub_mask).any():
                contrast = abs(float(np.median(sub_gray[sub_mask])) -
                               float(np.median(sub_gray[~sub_mask])))
            else:
                contrast = 0.0
            score = 0.5
            score += 0.25 if contrast >= 55 else (0.1 if contrast >= 30 else 0.0)
            score += 0.25 if 4 <= len(group) <= 6 else 0.1
            if score > best_score:
                best_score, best_bbox = score, (gx1, gy1, gw, gh)
        return best_score, best_bbox

    def _find_digit_cluster(self, region_bgr: np.ndarray
                            ) -> Tuple[float, Optional[Tuple[int, int, int, int]], Optional[np.ndarray]]:
        if region_bgr.size == 0:
            return 0.0, None, None
        gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
        best = (0.0, None, None)
        for _, mask, srcmap in self._digit_layers(region_bgr):
            score, bbox = self._cluster_in_mask(mask, gray)
            if score > best[0]:
                best = (score, bbox, srcmap)
        return best

    # -------------------------------------------------------------- ROI crop

    def _timer_roi_crop(self, frame: np.ndarray) -> np.ndarray:
        if self.timer_roi is not None:
            x, y, w, h = self.timer_roi
            return frame[y:y + h, x:x + w]
        return frame[: int(frame.shape[0] * 0.50), :]

    def _presence_score(self, frame_bgr: np.ndarray
                        ) -> Tuple[float, Optional[Tuple[int, int, int, int]], Optional[np.ndarray]]:
        roi = self._timer_roi_crop(frame_bgr)
        return self._find_digit_cluster(roi)

    # ----------------------------------------------------------- calibration

    def _calibrate_timer_roi(self, cap: cv2.VideoCapture, duration: float,
                              vod_name: str) -> bool:
        print("   [Calibration] Locating the in-game countdown timer...")
        ts = np.linspace(duration * 0.03, duration * 0.97, 36)
        ocr_hits, ocr_bboxes    = [], []
        cen_ocr_hits, cen_ocr_bboxes = [], []   # OCR-confirmed AND top-centre
        struct_hits, struct_bboxes = [], []
        sample_frame = None
        used_centered = False

        for t in ts:
            frame = self._grab_frame(cap, float(t))
            if frame is None:
                continue
            sample_frame = frame
            gray     = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            band_bgr = frame[: int(frame.shape[0] * 0.50), :]
            band     = gray[: int(gray.shape[0] * 0.50), :]
            band_w = band.shape[1]
            cx_lo, cx_hi = self.timer_cx_band
            for _, mask, srcmap in self._digit_layers(band_bgr):
                score, bbox = self._cluster_in_mask(mask, band)
                if bbox is None or score < 0.7:
                    continue
                x, y, w, h = bbox
                centered = cx_lo <= (x + w / 2.0) / band_w <= cx_hi
                if self._ocr_digit_crop(srcmap, bbox) is not None:
                    ocr_hits.append((x + w / 2.0, y + h / 2.0, 3.0))
                    ocr_bboxes.append(bbox)
                    if centered:
                        cen_ocr_hits.append((x + w / 2.0, y + h / 2.0, 3.0))
                        cen_ocr_bboxes.append(bbox)
                else:
                    struct_hits.append((x + w / 2.0, y + h / 2.0, score))
                    struct_bboxes.append(bbox)

        # Preference order:
        #  1) OCR-confirmed AND top-centre  -> the real match timer, unambiguous.
        #     Needs only 2 sightings: a centred cluster that reads as M:SS is the
        #     clock, never an ally portrait. This locks onto the timer instead of
        #     the off-centre HP-bar cluster that previously hijacked calibration.
        #  2) OCR-confirmed anywhere  3) structural  -> legacy fallbacks so this
        #     never regresses on layouts where the centre heuristic finds nothing.
        if len(cen_ocr_hits) >= 2:
            hits, bboxes = cen_ocr_hits, cen_ocr_bboxes
            used_centered = True
            print(f"   [Calibration] {len(cen_ocr_hits)} centred OCR-confirmed timer sightings.")
        elif len(ocr_hits) >= 4:
            hits, bboxes = ocr_hits, ocr_bboxes
            print(f"   [Calibration] {len(ocr_hits)} OCR-confirmed timer sightings.")
        elif len(struct_hits) >= 6:
            hits, bboxes = struct_hits, struct_bboxes
        else:
            hits  = ocr_hits + struct_hits
            bboxes = ocr_bboxes + struct_bboxes

        if not hits:
            print("   [Calibration] No timer location found -- scanning full top band (slower).")
            self.timer_roi = None
            return False

        clusters: List[Dict] = []
        for cx, cy, wgt in hits:
            placed = False
            for c in clusters:
                if abs(c["cx"] - cx) < 28 and abs(c["cy"] - cy) < 20:
                    tot = c["w"] + wgt
                    c["cx"] = (c["cx"] * c["w"] + cx * wgt) / tot
                    c["cy"] = (c["cy"] * c["w"] + cy * wgt) / tot
                    c["w"]  = tot
                    c["n"] += 1
                    placed  = True
                    break
            if not placed:
                clusters.append({"cx": cx, "cy": cy, "w": wgt, "n": 1})
        best = max(clusters, key=lambda c: c["w"])
        # A centred cluster that OCR read as a real M:SS clock is trustworthy with
        # far fewer votes than an ambiguous structural blob, so relax the gate there.
        min_votes = 2 if used_centered else 4
        if best["n"] < min_votes:
            print(f"   [Calibration] Timer location unstable ({best['n']} votes). Using band fallback.")
            self.timer_roi = None
            return False

        near  = [b for b in bboxes
                 if abs((b[0] + b[2] / 2) - best["cx"]) < 30 and
                    abs((b[1] + b[3] / 2) - best["cy"]) < 22]
        med_w = int(np.median([b[2] for b in near])) if near else 70
        med_h = int(np.median([b[3] for b in near])) if near else 24
        mx, my = int(med_w * 0.55), int(med_h * 1.1)
        x = max(0, int(best["cx"] - med_w / 2) - mx)
        y = max(0, int(best["cy"] - med_h / 2) - my)
        w = med_w + 2 * mx
        h = med_h + 2 * my
        self.timer_roi = (x, y, w, h)
        print(f"   [Calibration] Timer ROI locked: x={x} y={y} w={w} h={h} "
              f"({best['n']} supporting frames).")

        if sample_frame is not None:
            dbg = sample_frame.copy()
            cv2.rectangle(dbg, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.imwrite(os.path.join(DEBUG_DIR, f"{vod_name}_timer_roi_debug.jpg"), dbg)
        return True

    # ----------------------------------------------------------------------- OCR

    def _init_ocr(self):
        if self._ocr_engine is not None:
            return
        if not self.use_ocr:
            self._ocr_engine = "none"
            return
        try:
            import easyocr
            self._easyocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
            self._ocr_engine = "easyocr"
            print("   [OCR] Using easyocr for countdown validation.")
            return
        except Exception:
            pass
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            self._ocr_engine = "tesseract"
            print("   [OCR] Using pytesseract for countdown validation.")
            return
        except Exception:
            pass
        self._ocr_engine = "none"
        print("   [OCR] No OCR backend found -- install easyocr for best accuracy.")
        print("         Falling back to structural presence-only validation.")

    _TIME_RE         = re.compile(r"(\d{1,2})\s*[:;.]\s*(\d{2})")
    _TIME_NOCOLON_RE = re.compile(r"\b(\d{1,2})(\d{2})\b")

    def _parse_time_text(self, text: str) -> Optional[int]:
        m = self._TIME_RE.search(text)
        if not m:
            m = self._TIME_NOCOLON_RE.search(text.replace(" ", ""))
        if not m:
            return None
        mins, secs = int(m.group(1)), int(m.group(2))
        if secs > 59 or mins > 20:
            return None
        return mins * 60 + secs

    def _ocr_digit_crop(self, srcmap: np.ndarray,
                         bbox: Tuple[int, int, int, int]) -> Optional[int]:
        """OCR the detected digit cluster. Returns remaining seconds or None."""
        self._init_ocr()
        if self._ocr_engine == "none" or srcmap is None or bbox is None:
            return None
        x, y, w, h = bbox
        pad = max(3, h // 3)
        y1, y2 = max(0, y - pad), min(srcmap.shape[0], y + h + pad)
        x1, x2 = max(0, x - pad), min(srcmap.shape[1], x + w + pad)
        digits = srcmap[y1:y2, x1:x2]
        if digits.size == 0:
            return None
        scale  = max(1.0, 64.0 / max(1, digits.shape[0]))
        digits = cv2.resize(digits, None, fx=scale, fy=scale,
                            interpolation=cv2.INTER_CUBIC)
        _, binimg = cv2.threshold(digits, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binimg = cv2.copyMakeBorder(binimg, 12, 12, 12, 12,
                                    cv2.BORDER_CONSTANT, value=0)
        text = ""
        try:
            if self._ocr_engine == "easyocr":
                res  = self._easyocr_reader.readtext(
                    binimg, allowlist="0123456789:", detail=0)
                text = " ".join(res)
            else:
                import pytesseract
                inv  = cv2.bitwise_not(binimg)
                text = pytesseract.image_to_string(
                    inv, config="--psm 7 -c tessedit_char_whitelist=0123456789:")
        except Exception:
            return None
        return self._parse_time_text(text)

    def _read_timer_seconds(self, frame_bgr: np.ndarray) -> Optional[int]:
        roi   = self._timer_roi_crop(frame_bgr)
        if roi.size == 0:
            return None
        score, bbox, srcmap = self._find_digit_cluster(roi)
        if score < self.structure_threshold:
            return None
        return self._ocr_digit_crop(srcmap, bbox)

    # ------------------------------------------------------------ validation

    def _validate_countdown(self, readings: List[Tuple[float, int]]) -> Dict:
        """
        A real Unite match counts DOWN at ~1 sec/sec for 10 minutes.

        Consistency check: fraction of consecutive OCR pairs where the timer
        drop matches the elapsed VOD time (local coherence).

        Slope check: uses the P5->P95 percentile range of all timer readings
        divided by the VOD time span.  This is robust to bimodal OCR noise --
        Unite's HUD sometimes has a score/stat element near the timer that the
        ROI accidentally reads.  A real match: P95~530s P5~15s -> slope~0.9-1.05.
        Lobbies, menus and replays never produce a wide coherent timer range.
        """
        if len(readings) < self.ocr_min_readings:
            return {"ok": False, "method": "ocr",
                    "reason": f"only {len(readings)} timer readings"}

        # Consistency: local step-by-step coherence
        good = total = 0
        for (t1, r1), (t2, r2) in zip(readings, readings[1:]):
            dt = t2 - t1
            if dt <= 0 or dt > 120:
                continue
            total += 1
            if abs((r1 - r2) - dt) <= max(2.0, 0.25 * dt):
                good += 1
        consistency = good / total if total else 0.0

        # Slope: percentile range / VOD span
        vals  = np.array([r for _, r in readings])
        times = np.array([t for t, _ in readings])
        t_span = float(times[-1] - times[0])
        p5  = float(np.percentile(vals, 5))
        p95 = float(np.percentile(vals, 95))
        slope = (p95 - p5) / t_span if t_span > 0 else 0.0
        slope_ok = 0.55 <= slope <= 1.5

        ok = consistency >= self.ocr_consistency_min and slope_ok
        if ok:
            reason = "countdown coherent"
        elif not slope_ok:
            reason = (f"timer range too narrow for a full match "
                      f"(p5={p5:.0f}s p95={p95:.0f}s rate={slope:.2f})")
        else:
            reason = f"countdown incoherent ({consistency:.0%} of steps OK)"
        return {"ok": ok, "method": "ocr", "reason": reason,
                "consistency": round(consistency, 3),
                "drop_rate": round(slope, 3),
                "readings": len(readings),
                "timer_p5": round(p5, 1), "timer_p95": round(p95, 1)}

    # ------------------------------------------------------------ refinement

    def _refine_boundary(self, cap: cv2.VideoCapture, t_lo: float, t_hi: float,
                         find_first_present: bool) -> float:
        last_hit = None
        t = t_lo
        while t <= t_hi:
            frame = self._grab_frame(cap, t)
            if frame is not None:
                score, _, _ = self._presence_score(frame)
                if score >= self.structure_threshold:
                    if find_first_present:
                        return t
                    last_hit = t
            t += self.fine_step
        if find_first_present:
            return t_lo
        return last_hit if last_hit is not None else t_lo

    # ----------------------------------------------------------------- export

    def _cut_match(self, vod_path: str, start: float, end: float,
                   out_path: str) -> bool:
        """Stream-copy cut: lossless, instant, no re-encode."""
        dur = end - start
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{start:.2f}",
            "-i",  vod_path,
            "-t",  f"{dur:.2f}",
            "-c",  "copy",
            "-avoid_negative_ts", "make_zero",
            out_path,
        ]
        r = subprocess.run(cmd)
        return (r.returncode == 0
                and os.path.exists(out_path)
                and os.path.getsize(out_path) > 0)

    # ------------------------------------------------------------------ main

    def extract_matches(self, vod_path: str) -> List[str]:
        if not os.path.exists(vod_path):
            print(f"File not found: {vod_path}")
            return []

        vod_name = os.path.splitext(os.path.basename(vod_path))[0]
        vod_safe = re.sub(r'[<>:"/\\|?*\[\]]', '_', vod_name)[:80]

        print(f"\nAnalyzing VOD: {vod_path}")
        duration = _ffprobe_duration(vod_path)
        cap = cv2.VideoCapture(vod_path)
        if duration <= 0:
            fps    = cap.get(cv2.CAP_PROP_FPS) or 0
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            duration = frames / fps if fps > 0 else 0
        if duration <= 0:
            print("Could not determine video duration.")
            cap.release()
            return []
        print(f"   Duration: {_fmt_t(duration)}")

        # Phase 1 -- calibrate timer ROI
        self._calibrate_timer_roi(cap, duration, vod_safe)

        # Phase 2 -- coarse scan
        print(f"\n   [Coarse Scan] 1 frame every {self.coarse_step:.0f}s ...")
        timeline: List[Dict] = []
        n_steps = int(duration // self.coarse_step)
        report_every = max(1, n_steps // 15)
        for i in range(n_steps + 1):
            t     = i * self.coarse_step
            frame = self._grab_frame(cap, t)
            if frame is None:
                continue
            score, bbox, _ = self._presence_score(frame)
            present = score >= self.structure_threshold
            entry = {"t": round(t, 1), "score": round(float(score), 2),
                     "present": bool(present)}
            if present and self.use_ocr:
                rem = self._read_timer_seconds(frame)
                if rem is not None:
                    entry["timer_remaining"] = rem
            timeline.append(entry)
            if i % report_every == 0:
                pct = 100.0 * t / duration
                done = int(20 * t / duration)
                bar = "#" * done + "-" * (20 - done)
                print(f"      [{bar}] {pct:5.1f}%  {_fmt_t(t)}", flush=True)

        # Phase 3 -- hysteresis state machine
        exit_gap_samples = max(2, int(math.ceil(self.exit_gap_sec / self.coarse_step)))
        segments: List[Dict] = []
        in_match, consec_in, consec_out = False, 0, 0
        seg_start_idx = last_present_idx = 0

        for idx, e in enumerate(timeline):
            if e["present"]:
                consec_in  += 1
                consec_out  = 0
                last_present_idx = idx
                if not in_match and consec_in >= self.enter_consecutive:
                    in_match      = True
                    seg_start_idx = idx - (self.enter_consecutive - 1)
                    print(f"\n   HUD stable -> candidate match starts near "
                          f"{_fmt_t(timeline[seg_start_idx]['t'])}")
            else:
                consec_out += 1
                consec_in   = 0
                if in_match and consec_out >= exit_gap_samples:
                    in_match = False
                    segments.append({"start_idx": seg_start_idx,
                                     "end_idx":   last_present_idx})
                    print(f"   HUD gone {self.exit_gap_sec:.0f}s -> candidate ends near "
                          f"{_fmt_t(timeline[last_present_idx]['t'])}")
        if in_match:
            segments.append({"start_idx": seg_start_idx, "end_idx": last_present_idx})

        print(f"\n   {len(segments)} candidate segment(s) found. Validating...")

        # Phase 4 + 5 -- validate and refine
        accepted: List[Dict] = []
        rejected: List[Dict] = []
        for seg_num, seg in enumerate(segments, 1):
            s_t = timeline[seg["start_idx"]]["t"]
            e_t = timeline[seg["end_idx"]]["t"]
            raw_dur = e_t - s_t
            entries = timeline[seg["start_idx"]: seg["end_idx"] + 1]
            presence_ratio = sum(1 for e in entries if e["present"]) / max(1, len(entries))
            readings = [(e["t"], e["timer_remaining"])
                        for e in entries if "timer_remaining" in e]
            info = {"seg": seg_num, "raw_start": s_t, "raw_end": e_t,
                    "raw_duration": round(raw_dur, 1),
                    "presence_ratio": round(presence_ratio, 3),
                    "ocr_readings": len(readings)}

            print(f"\n   Segment {seg_num}: {_fmt_t(s_t)} -> {_fmt_t(e_t)}"
                  f"  ({raw_dur / 60:.1f} min, {len(readings)} OCR reads)")

            if raw_dur < self.min_match_sec:
                info["reject_reason"] = (f"too short ({raw_dur / 60:.1f} min < "
                                         f"{self.min_match_sec / 60:.0f} min)")
                rejected.append(info)
                print(f"      REJECTED: {info['reject_reason']}")
                continue
            if raw_dur > self.max_match_sec:
                info["reject_reason"] = (f"too long ({raw_dur / 60:.1f} min > "
                                         f"{self.max_match_sec / 60:.0f} min)")
                rejected.append(info)
                print(f"      REJECTED: {info['reject_reason']}")
                continue

            if readings:
                val = self._validate_countdown(readings)
                # If OCR fails only because of too few readings (bad ROI / portrait stream),
                # fall back to structural presence rather than hard-reject.
                if not val["ok"] and val.get("reason", "").startswith("only "):
                    ok = presence_ratio >= self.presence_ratio_min
                    val = {"method": "structure_fallback", "ok": ok,
                           "reason": ("stable HUD presence (OCR insufficient)" if ok else
                                      f"HUD presence too sparse ({presence_ratio:.0%})")}
            else:
                ok  = presence_ratio >= self.presence_ratio_min
                val = {"method": "structure_only", "ok": ok,
                       "reason": ("stable HUD presence" if ok else
                                  f"HUD presence too sparse ({presence_ratio:.0%})")}
            info["validation"] = val

            if not val["ok"]:
                info["reject_reason"] = f"validation failed: {val['reason']}"
                rejected.append(info)
                print(f"      REJECTED: {info['reject_reason']}")
                continue

            print(f"      Validated ({val['reason']}). Refining boundaries...")

            hud_start = self._refine_boundary(
                cap,
                max(0.0, s_t - self.coarse_step * (self.enter_consecutive + 2)),
                s_t + self.coarse_step, find_first_present=True)
            hud_end = self._refine_boundary(
                cap,
                e_t - self.coarse_step,
                min(duration, e_t + self.exit_gap_sec),
                find_first_present=False)

            # Snap the END to the real 'Time's Up' / win-lose stats screen that
            # follows HUD loss, instead of a blunt fixed pad. End the cut a short
            # hold after that screen lands so the result is on screen; if no
            # anchor is found, fall back to a generous pad past the last HUD frame.
            anchor = self._find_end_anchor(
                cap, max(0.0, hud_end - 4.0),
                min(duration, hud_end + self.exit_gap_sec))

            final_start = max(0.0, hud_start - self.start_pre_pad)
            if anchor is not None:
                info["end_anchor"] = round(anchor, 1)
                final_end = min(duration, anchor + self.end_post_pad)
            else:
                final_end = min(duration, hud_end + self.result_fallback_pad)
            info.update({"final_start":    round(final_start, 1),
                         "final_end":      round(final_end, 1),
                         "final_duration": round(final_end - final_start, 1)})
            accepted.append(info)
            print(f"      Final cut: {_fmt_t(final_start)} -> {_fmt_t(final_end)}"
                  f"  ({(final_end - final_start) / 60:.1f} min)")

        # Phase 6 -- export
        outputs: List[str] = []
        print(f"\n{'='*60}")
        print(f"Exporting {len(accepted)} validated match(es) "
              f"(lossless stream-copy)...")
        for i, m in enumerate(accepted, 1):
            out_name = (f"{vod_safe}_match_{i:03d}_"
                        f"{int(m['final_start'])}s_to_{int(m['final_end'])}s.mp4")
            out_path = os.path.join(OUTPUT_DIR, out_name)
            if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                print(f"   Match {i} already exists, skipping: {out_name}")
                outputs.append(out_path)
                continue
            print(f"   Match {i}: {_fmt_t(m['final_start'])} -> {_fmt_t(m['final_end'])} "
                  f"({m['final_duration'] / 60:.1f} min)")
            if self._cut_match(vod_path, m["final_start"], m["final_end"], out_path):
                size_mb = os.path.getsize(out_path) / 1024 / 1024
                outputs.append(out_path)
                print(f"      Saved ({size_mb:.0f} MB)")
            else:
                print(f"      ffmpeg failed for match {i}")
                m["export_error"] = True

        cap.release()

        # Debug JSON artifacts
        tl_path  = os.path.join(DEBUG_DIR, f"timeline_{vod_safe}.json")
        rej_path = os.path.join(DEBUG_DIR, f"rejected_{vod_safe}.json")
        with open(tl_path, "w") as f:
            json.dump({"vod": vod_path, "duration_sec": round(duration, 1),
                       "timer_roi": self.timer_roi,
                       "accepted": accepted, "samples": timeline}, f, indent=2)
        with open(rej_path, "w") as f:
            json.dump(rejected, f, indent=2)

        print(f"\nDone!  {len(outputs)} match(es) saved to:")
        print(f"   {OUTPUT_DIR}")
        for p in outputs:
            sz = os.path.getsize(p) / 1024 / 1024
            print(f"   * {os.path.basename(p)}  ({sz:.0f} MB)")
        print(f"\nDebug files:")
        print(f"   * {tl_path}")
        print(f"   * {rej_path}")
        print(f"{'='*60}\n")
        return outputs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _is_url(s: str) -> bool:
    return s.strip().lower().startswith(("http://", "https://", "www."))


def main():
    print("\n" + "="*60)
    print("  Pokemon Unite -- Gameplay Match Extractor")
    print("="*60)
    print("  Finds every real match (GO -> Time's Up) in a VOD.")
    print("  Exports each match as a lossless MP4 (stream-copy).")
    print("="*60 + "\n")

    if len(sys.argv) > 1:
        source = sys.argv[1].strip()
    else:
        print("Enter a YouTube URL  OR  the full path to a local video file.")
        print("(Supported: mp4, mkv, webm, mov)\n")
        source = input("URL or file path: ").strip().strip('"').strip("'")

    if not source:
        print("No input provided. Exiting.")
        sys.exit(1)

    if _is_url(source):
        try:
            vod_path = _yt_dlp_download(source)
        except Exception as e:
            print(f"Download failed: {e}")
            sys.exit(1)
    else:
        vod_path = source
        if not os.path.exists(vod_path):
            print(f"File not found: {vod_path}")
            sys.exit(1)

    print(f"\nOutput folder  : {OUTPUT_DIR}")
    print(f"Debug folder   : {DEBUG_DIR}\n")

    extractor = MatchExtractor(
        coarse_step_sec = float(os.environ.get("GE_COARSE_STEP", "4")),
        min_match_sec   = float(os.environ.get("GE_MIN_MATCH_SEC", "240")),
        max_match_sec   = float(os.environ.get("GE_MAX_MATCH_SEC", "1200")),
        exit_gap_sec    = float(os.environ.get("GE_EXIT_GAP_SEC", "50")),
        use_ocr         = os.environ.get("GE_NO_OCR", "").lower() not in ("1", "true"),
    )
    extractor.extract_matches(vod_path)


if __name__ == "__main__":
    main()
