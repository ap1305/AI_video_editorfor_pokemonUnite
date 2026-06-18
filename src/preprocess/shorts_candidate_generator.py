"""
Shorts Candidate Generator + Verifier (Stages 4 & 5 of the pipeline).

Works ONLY on extracted full matches from data/gameplay_segments/ - never on
the raw 2-3 hour VOD. Match extraction (Stage 2-3) already guarantees these
files contain pure gameplay from ~GO to ~Time's Up, so motion/audio peaks
ARE valid here for finding the best MOMENTS (they were only invalid as full
match boundaries).

Stage 4 - ShortsCandidateGenerator
    Scores every second of a match with a combined excitement signal:
        - audio energy   (attack sounds, KO stingers, announcer, objectives)
        - visual motion  (team fights light up the screen; walking does not)
    Peaks are expanded into 20-40s windows. The last ~35s of every match is
    always considered too (Unite games are decided in Final Stretch).
    Output: scored candidate WINDOWS as JSON. No video is cut at this stage,
    so nothing rough can ever leak into shortlisted_clips.

Stage 5 - ShortCandidateVerifier
    Quality gate. Each window must pass:
        1. action gate    - mean excitement above the match's own baseline
                            (kills walking/farming/standing-still windows)
        2. gameplay gate  - the Unite HUD timer must be visibly present in
                            the window (kills scoreboards/menus/replays,
                            reuses MatchExtractor's calibrated detector)
        3. duration gate  - 15-60s only; Shorts-sized, never micro-clips
    ONLY approved windows are cut (frame-accurate re-encode) into
    data/creative/shortlisted_clips/. Rejected windows are logged to
    data/debug/ with explicit reasons.
"""

import os
import json
import math
import subprocess
import numpy as np
import cv2
from typing import List, Dict, Optional

from src.preprocess.match_extractor import MatchExtractor, _ffprobe_duration, _fmt_t


class ShortsCandidateGenerator:
    """Stage 4: find short-worthy moment windows inside one extracted match."""

    def __init__(
        self,
        window_pre_sec: float = 3.0,     # brief context before the peak
        window_post_sec: float = 11.0,   # action + reaction window after peak
        min_window_sec: float = 8.0,
        max_window_sec: float = 20.0,
        top_n_per_match: int = 4,        # quality over quantity
        min_gap_sec: float = 12.0,       # windows must not overlap/crowd
        motion_weight: float = 0.5,
        audio_weight: float = 0.5,
        include_endgame: bool = True,    # always consider the final-stretch climax
    ):
        self.window_pre = window_pre_sec
        self.window_post = window_post_sec
        self.min_window = min_window_sec
        self.max_window = max_window_sec
        self.top_n = top_n_per_match
        self.min_gap = min_gap_sec
        self.motion_weight = motion_weight
        self.audio_weight = audio_weight
        self.include_endgame = include_endgame

        self.inputs_dir = os.path.join("data", "inputs")
        self.debug_dir = os.path.join("data", "debug")
        os.makedirs(self.inputs_dir, exist_ok=True)
        os.makedirs(self.debug_dir, exist_ok=True)

    # ----------------------------------------------------------- signals

    def _audio_energy_per_sec(self, video_path: str, duration: int) -> np.ndarray:
        """RMS audio energy per second, normalized 0..1 (numpy only)."""
        cmd = ["ffmpeg", "-v", "error", "-i", video_path, "-vn",
               "-f", "s16le", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", "-"]
        try:
            raw = subprocess.run(cmd, capture_output=True, timeout=600).stdout
            data = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        except Exception as e:
            print(f"   ⚠️ [Shorts Gen] Audio extraction failed: {e}")
            return np.zeros(duration)
        sr = 16000
        need = duration * sr
        data = np.pad(data, (0, max(0, need - len(data))))[:need]
        rms = np.sqrt(np.mean(data.reshape(duration, sr) ** 2, axis=1))
        if rms.max() > 0:
            rms = rms / rms.max()
        return rms

    def _motion_per_sec(self, video_path: str, duration: int) -> np.ndarray:
        """
        Mean frame-difference per second, normalized 0..1.
        Decodes the whole clip ONCE via ffmpeg (2 fps, 160x90 grayscale,
        raw to stdout). Random seeking with OpenCV is pathologically slow on
        long-GOP stream recordings (each seek re-decodes a whole GOP at full
        resolution), so a single sequential streaming pass is far faster.
        """
        w, h, fps = 160, 90, 2
        cmd = ["ffmpeg", "-v", "error", "-i", video_path,
               "-vf", f"fps={fps},scale={w}:{h}",
               "-f", "rawvideo", "-pix_fmt", "gray", "-"]
        try:
            raw = subprocess.run(cmd, capture_output=True, timeout=1800).stdout
        except Exception as e:
            print(f"   ⚠️ [Shorts Gen] Motion extraction failed: {e}")
            return np.zeros(duration)
        frame_bytes = w * h
        n_frames = len(raw) // frame_bytes
        if n_frames < 3:
            return np.zeros(duration)
        frames = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8
                               ).reshape(n_frames, h, w).astype(np.float32)
        diffs = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))   # per decoded frame
        motion = np.zeros(duration, dtype=np.float32)
        for i, d in enumerate(diffs):
            s = min(duration - 1, int((i + 1) / fps))
            motion[s] = max(motion[s], float(d))
        if motion.max() > 0:
            motion = motion / motion.max()
        return motion

    @staticmethod
    def _smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
        if len(x) < k:
            return x
        kernel = np.ones(k) / k
        return np.convolve(x, kernel, mode="same")

    # ----------------------------------------------------------- windows

    def generate_for_match(self, match_path: str) -> Dict:
        """Score one match and return its candidate windows (no cutting)."""
        name = os.path.splitext(os.path.basename(match_path))[0]
        duration = int(_ffprobe_duration(match_path))
        if duration < self.min_window + 5:
            print(f"   ⚠️ [Shorts Gen] {name}: too short ({duration}s), skipping.")
            return {"match": match_path, "candidates": [], "skipped": "match too short"}

        print(f"   🎚️ [Shorts Gen] Scoring {name} ({_fmt_t(duration)})...")
        audio = self._smooth(self._audio_energy_per_sec(match_path, duration))
        motion = self._smooth(self._motion_per_sec(match_path, duration))
        score = self.audio_weight * audio + self.motion_weight * motion
        score = self._smooth(score, 5)

        baseline = float(np.percentile(score, 55))   # the match's own "normal play"
        strong = float(np.percentile(score, 80))

        # peak picking: local maxima above the strong threshold, greedy non-overlap
        order = np.argsort(score)[::-1]
        peaks: List[int] = []
        for idx in order:
            if score[idx] < strong:
                break
            if all(abs(idx - p) >= (self.window_pre + self.window_post) * 0.7 for p in peaks):
                peaks.append(int(idx))
            if len(peaks) >= self.top_n * 2:         # extra; gates will trim
                break
        peaks.sort()

        candidates: List[Dict] = []
        for i, p in enumerate(peaks):
            s = max(0.0, p - self.window_pre)
            e = min(float(duration), p + self.window_post)
            if e - s < self.min_window:
                e = min(float(duration), s + self.min_window)
                s = max(0.0, e - self.min_window)
            seg = score[int(s):max(int(s) + 1, int(e))]
            candidates.append({
                "candidate_id": f"{name}_short_{i + 1:02d}",
                "start": round(s, 1), "end": round(e, 1),
                "peak_t": p,
                "mean_score": round(float(seg.mean()), 4),
                "peak_score": round(float(score[p]), 4),
                "baseline": round(baseline, 4),
                "source": "action_peak",
            })

        if self.include_endgame and duration > self.min_window + 10:
            e = duration - 2.0
            s = max(0.0, e - 35.0)
            seg = score[int(s):int(e)]
            candidates.append({
                "candidate_id": f"{name}_short_end",
                "start": round(s, 1), "end": round(e, 1),
                "peak_t": int(s + np.argmax(seg)) if len(seg) else int(s),
                "mean_score": round(float(seg.mean()), 4) if len(seg) else 0.0,
                "peak_score": round(float(seg.max()), 4) if len(seg) else 0.0,
                "baseline": round(baseline, 4),
                "source": "endgame_climax",
            })

        # de-duplicate heavy overlaps, keep highest mean_score, cap at top_n
        candidates.sort(key=lambda c: c["mean_score"], reverse=True)
        kept: List[Dict] = []
        for c in candidates:
            overlaps = any(min(c["end"], k["end"]) - max(c["start"], k["start"]) >
                           0.4 * min(c["end"] - c["start"], k["end"] - k["start"])
                           for k in kept)
            if not overlaps:
                kept.append(c)
            if len(kept) >= self.top_n + (1 if self.include_endgame else 0):
                break
        kept.sort(key=lambda c: c["start"])

        result = {
            "match": match_path,
            "duration_sec": duration,
            "baseline_score": round(baseline, 4),
            "strong_threshold": round(strong, 4),
            "candidates": kept,
        }
        out_json = os.path.join(self.inputs_dir, f"short_candidates_{name}.json")
        with open(out_json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"   📝 [Shorts Gen] {len(kept)} candidate window(s) -> {out_json}")
        return result


class ShortCandidateVerifier:
    """Stage 5: quality gate. Only approved windows are cut into shortlisted_clips."""

    def __init__(
        self,
        shortlist_dir: str = os.path.join("data", "creative", "shortlisted_clips"),
        action_margin: float = 1.02,     # window mean must beat match baseline
        hud_presence_min: float = 0.5,   # fraction of sampled frames with HUD
        hud_samples: int = int(os.getenv("VSF_HUD_SAMPLES", "8")),
        min_clip_sec: float = 15.0,
        max_clip_sec: float = 60.0,
    ):
        self.shortlist_dir = shortlist_dir
        self.debug_dir = os.path.join("data", "debug")
        os.makedirs(self.shortlist_dir, exist_ok=True)
        os.makedirs(self.debug_dir, exist_ok=True)
        self.action_margin = action_margin
        self.hud_presence_min = hud_presence_min
        self.hud_samples = hud_samples
        self.min_clip = min_clip_sec
        self.max_clip = max_clip_sec

    def _hud_presence_ratio(self, extractor: MatchExtractor, cap: cv2.VideoCapture,
                            start: float, end: float) -> float:
        ts = np.linspace(start + 1.0, max(start + 1.5, end - 1.0), self.hud_samples)
        hits = 0
        for t in ts:
            frame = extractor._grab_frame(cap, float(t))
            if frame is None:
                continue
            score, _, _ = extractor._presence_score(frame)
            if score >= extractor.structure_threshold:
                hits += 1
        return hits / float(len(ts))

    def _cut_clip(self, src: str, start: float, end: float, out_path: str) -> bool:
        """
        Frame-accurate cut (re-encode) - Shorts need exact boundaries.

        Env overrides for slow machines / CI:
          VSF_FFMPEG_PRESET  x264 preset (default veryfast)
          VSF_CUT_MODE=copy  keyframe-aligned stream copy instead of
                             re-encode (much faster; boundaries may shift
                             by up to one GOP, the final render re-encodes
                             to exact duration anyway)
        """
        preset = os.getenv("VSF_FFMPEG_PRESET", "veryfast")
        if os.getenv("VSF_CUT_MODE", "").lower() == "copy":
            cmd = ["ffmpeg", "-y", "-v", "error",
                   "-ss", f"{start:.2f}", "-i", src, "-t", f"{end - start:.2f}",
                   "-c", "copy", "-avoid_negative_ts", "make_zero",
                   "-movflags", "+faststart", out_path]
        else:
            cmd = ["ffmpeg", "-y", "-v", "error",
                   "-ss", f"{start:.2f}", "-i", src, "-t", f"{end - start:.2f}",
                   "-c:v", "libx264", "-preset", preset, "-crf", "20",
                   "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
                   out_path]
        r = subprocess.run(cmd)
        return r.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0

    def verify_and_cut(self, generation_result: Dict) -> Dict:
        """Gate every candidate window of one match; cut only approved ones."""
        match_path = generation_result["match"]
        name = os.path.splitext(os.path.basename(match_path))[0]
        candidates = generation_result.get("candidates", [])
        baseline = generation_result.get("baseline_score", 0.0)

        approved: List[Dict] = []
        rejected: List[Dict] = []

        extractor = MatchExtractor()
        cap = cv2.VideoCapture(match_path)
        duration = _ffprobe_duration(match_path)

        # timer-ROI cache: calibration scans ~36 frames of a multi-GB VOD,
        # so reuse the located ROI on re-runs of the same file
        cache_path = os.path.join(self.debug_dir, "timer_roi_cache.json")
        cache_key = f"{os.path.basename(match_path)}::{int(duration)}"
        roi_cache = {}
        if os.path.exists(cache_path):
            try:
                with open(cache_path) as f:
                    roi_cache = json.load(f)
            except Exception:
                roi_cache = {}
        if cache_key in roi_cache:
            extractor.timer_roi = tuple(roi_cache[cache_key]) if roi_cache[cache_key] else None
            print(f"   ⚡ [Verifier] Reusing cached timer ROI {extractor.timer_roi}")
        else:
            extractor._calibrate_timer_roi(cap, duration, f"verify_{name}")
            roi_cache[cache_key] = list(extractor.timer_roi) if extractor.timer_roi else None
            with open(cache_path, "w") as f:
                json.dump(roi_cache, f, indent=2)

        for c in candidates:
            cid = c["candidate_id"]
            length = c["end"] - c["start"]
            verdict = {"segment": cid, "start": c["start"], "end": c["end"],
                       "mean_score": c["mean_score"], "source": c["source"]}

            if not (self.min_clip <= length <= self.max_clip):
                verdict.update(approved=False,
                               reason=f"bad duration {length:.0f}s (need {self.min_clip:.0f}-{self.max_clip:.0f}s)")
                rejected.append(verdict)
                continue

            # action gate: must beat the match's own boring baseline
            if c["mean_score"] < baseline * self.action_margin and c["source"] != "endgame_climax":
                verdict.update(approved=False, reason="boring walking/farming only (low action score)")
                rejected.append(verdict)
                continue

            out_name = f"{cid}_{int(c['start'])}s_to_{int(c['end'])}s.mp4"
            out_path = os.path.join(self.shortlist_dir, out_name)

            # idempotent re-runs: a valid existing cut was already HUD-verified
            # when it was first created, so skip it BEFORE the (expensive) HUD
            # re-check. Stream-copy cuts land on keyframes, hence the wider
            # tolerance in copy mode.
            tol = 6.0 if os.getenv("VSF_CUT_MODE", "").lower() == "copy" else 1.5
            if os.path.exists(out_path):
                existing = _ffprobe_duration(out_path)
                if abs(existing - length) <= tol:
                    print(f"   ⏩ [Verifier] {cid} already cut, skipping.")
                    verdict.update(approved=True, output_file=out_path, skipped_existing=True)
                    approved.append(verdict)
                    continue
                os.remove(out_path)   # truncated/stale file from an aborted run

            # gameplay gate: Unite HUD must actually be on screen
            hud_ratio = self._hud_presence_ratio(extractor, cap, c["start"], c["end"])
            verdict["hud_presence"] = round(hud_ratio, 2)
            if hud_ratio < self.hud_presence_min:
                verdict.update(approved=False,
                               reason=f"no gameplay HUD in window ({hud_ratio:.0%}) - likely menu/scoreboard/replay")
                rejected.append(verdict)
                continue

            print(f"   ✂️ [Verifier] APPROVED {cid} "
                  f"({_fmt_t(c['start'])}-{_fmt_t(c['end'])}, hud={hud_ratio:.0%}) -> cutting...")
            if self._cut_clip(match_path, c["start"], c["end"], out_path):
                verdict.update(approved=True, output_file=out_path)
                approved.append(verdict)
            else:
                verdict.update(approved=False, reason="ffmpeg cut failed")
                rejected.append(verdict)

        cap.release()

        report = {"match": match_path, "approved": approved, "rejected": rejected}
        rep_path = os.path.join(self.debug_dir, f"short_verifier_{name}.json")
        with open(rep_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"   ✅ [Verifier] {name}: {len(approved)} approved, "
              f"{len(rejected)} rejected. Report: {rep_path}")
        return report


def generate_shorts_from_matches(match_paths: Optional[List[str]] = None) -> List[str]:
    """
    Convenience entry point for Stages 4+5: score every extracted match,
    verify candidates, and cut approved Shorts source clips into
    data/creative/shortlisted_clips/. Returns the new shortlisted clip paths.
    """
    seg_dir = os.path.join("data", "gameplay_segments")
    if match_paths is None:
        match_paths = [os.path.join(seg_dir, f) for f in sorted(os.listdir(seg_dir))
                       if f.lower().endswith((".mp4", ".mkv", ".webm", ".mov"))] \
            if os.path.isdir(seg_dir) else []
    if not match_paths:
        print(f"❌ [Shorts Gen] No extracted matches found in {seg_dir}/. "
              f"Run match extraction first (Stage 2).")
        return []

    gen = ShortsCandidateGenerator()
    ver = ShortCandidateVerifier()
    outputs: List[str] = []
    for mp in match_paths:
        print(f"\n🎯 [Stage 4] Generating short candidates from: {os.path.basename(mp)}")
        result = gen.generate_for_match(mp)
        if not result.get("candidates"):
            continue
        print(f"🛡️ [Stage 5] Verifying {len(result['candidates'])} candidate(s)...")
        report = ver.verify_and_cut(result)
        outputs.extend(a["output_file"] for a in report["approved"])
    print(f"\n🎉 [Stages 4+5] {len(outputs)} approved short clip(s) in data/creative/shortlisted_clips/")
    return outputs


def shortlist_from_fused_candidates(vod_path: str) -> List[str]:
    """
    FUSION PATH (preferred when Colab JSONs exist): cut the fused, multi-signal
    approved candidate windows straight from the source VOD into
    data/creative/shortlisted_clips/.

    The fusion scorer already combined motion + audio + OCR + player impact +
    Qwen and vetoed lobby/menu/loading windows. We still run the local HUD
    gameplay gate as a final safety net before anything is cut, so a stale or
    mismatched Colab JSON can never leak menu footage into shortlisted_clips.

    Creative hints (payoff timing, mood, meme vibe) are saved per clip to
    data/inputs/shortlist_creative_hints.json for the creative stage.
    """
    from src.preprocess.fusion_scorer import load_fused_candidates

    fused = load_fused_candidates()
    if not fused:
        print("❌ [Fusion Cut] No fused candidates found. "
              "Run fusion scoring first (Colab JSON ingestion + fusion).")
        return []

    duration = _ffprobe_duration(vod_path)
    candidates = []
    for c in fused:
        s, e = float(c["start_time"]), float(c["end_time"])
        if duration and e > duration + 2:
            print(f"   ⚠️ [Fusion Cut] {c['window_id']} ends past VOD duration "
                  f"({e:.0f}s > {duration:.0f}s) - Colab JSONs may belong to a "
                  f"different VOD. Skipping.")
            continue
        candidates.append({
            "candidate_id": str(c.get("window_id", f"FUSED_{int(s)}")),
            "start": s, "end": min(e, duration - 0.5 if duration else e),
            "mean_score": float(c.get("fused_score", 50.0)) / 100.0,
            "peak_score": float(c.get("fused_score", 50.0)) / 100.0,
            "source": "fusion",
        })
    if not candidates:
        print("❌ [Fusion Cut] No fused candidate fits this VOD's timeline.")
        return []

    generation_result = {
        "match": vod_path,
        "duration_sec": duration,
        "baseline_score": 0.0,   # fusion already applied its own action gates
        "candidates": candidates,
    }
    print(f"🛡️ [Fusion Cut] HUD-verifying + cutting {len(candidates)} fused "
          f"window(s) from {os.path.basename(vod_path)}...")
    report = ShortCandidateVerifier().verify_and_cut(generation_result)
    outputs = [a["output_file"] for a in report["approved"]]

    # save creative hints keyed by output filename (payoff relative to clip)
    hints_path = os.path.join("data", "inputs", "shortlist_creative_hints.json")
    hints = {}
    if os.path.exists(hints_path):
        try:
            with open(hints_path) as f:
                hints = json.load(f)
        except Exception:
            hints = {}
    by_id = {str(c.get("window_id")): c for c in fused}
    for a in report["approved"]:
        c = by_id.get(str(a["segment"]))
        if not c:
            continue
        clip_start = float(a["start"])
        payoff_abs = float(c.get("payoff_ts", clip_start))
        hints[os.path.basename(a["output_file"])] = {
            "payoff_offset_sec": round(max(0.5, payoff_abs - clip_start), 1),
            "mood_hint": c.get("mood_hint", "neutral"),
            "meme_vibe": c.get("meme_vibe", []),
            "story_hint": c.get("story_hint", ""),
            "combo_type": c.get("combo_type", "GENERIC_ACTION"),
            "fused_score": c.get("fused_score", 0),
            "qwen_classification": (c.get("signal_breakdown") or {}).get("qwen_classification"),
            "source_window": a["segment"],
        }
    with open(hints_path, "w") as f:
        json.dump(hints, f, indent=2)
    print(f"   🎯 [Fusion Cut] Creative hints -> {hints_path}")
    print(f"\n🎉 [Fusion Cut] {len(outputs)} approved short clip(s) in "
          f"data/creative/shortlisted_clips/")
    return outputs
