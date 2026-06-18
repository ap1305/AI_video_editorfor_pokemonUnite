"""
src/preprocess/local_analyzer.py
==================================
Local GPU equivalent of the Colab OCR_Audio_and_motion_json_v2.ipynb.

Runs on YOUR local GPU — no Colab needed.  Produces the exact same JSON
files the Colab notebook produces, so the rest of the pipeline works
without any changes.

Functions
---------
extract_gameplay_events(video_path, out_dir)  -> ocr_structured_log.json
extract_audio_hype(video_path, out_dir)       -> audio_hype_log.json
extract_motion_chaos(video_path, out_dir)     -> motion_events_log.json
fuse_signals(out_dir)                         -> candidate_windows.json
                                                 player_impact_events.json
run_full_analysis(video_path, out_dir)        -> runs all four in sequence

Usage
-----
  # Analyse a single gameplay segment
  python -m src.preprocess.local_analyzer "gameplay_extracter/output/match_001.mp4"

  # Or from another module
  from src.preprocess.local_analyzer import run_full_analysis
  run_full_analysis("gameplay_extracter/output/match_001.mp4", "data/inputs")

GPU notes
---------
  easyocr uses CUDA automatically when a GPU is present.
  Set env var LOCAL_ANALYZER_GPU=0 to force CPU (slow but works).
  Motion and audio are always CPU (fast regardless).
"""

import cv2
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter, deque
from typing import Dict, List, Optional

import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):
        return it

# ---------------------------------------------------------------------------
# Constants (mirrors the Colab notebook exactly)
# ---------------------------------------------------------------------------
CONTEXT_PAD_SECONDS      = 3.0
PAYOFF_TAIL_SECONDS      = 5.0
CLUSTER_GAP_SECONDS      = 5.0
IMPACT_COMBO_WINDOW      = 10.0
SIGNATURE_RESET_SECONDS  = 8.0
SCORE_RESET_SECONDS      = 12.0
OCR_SAMPLE_INTERVAL_FPS  = 2.0     # sample every 2 seconds (0.5 FPS) — KO/score events last 3-5s

OCR_BONUS = {
    "PENTA KO": 200, "QUADRA KO": 120, "TRIPLE KO": 80, "DOUBLE KO": 50,
    "OBJECTIVE": 150, "100_GOAL": 200, "50_GOAL": 100, "MASSIVE_SCORE": 200,
    "MAJOR_SCORE": 100, "GOAL": 25, "KO": 5, "PLAYER_DEATH": -20,
}

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _safe_float(v, default=0.0):
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default

def _get_ts(event):
    return _safe_float(event.get("timestamp", event.get("time", 0.0)))

def _parse_motion_score(raw_text):
    try:
        return _safe_float(raw_text.split(" | ")[0].replace("Chaos Score: ", ""))
    except Exception:
        return 0.0

# ---------------------------------------------------------------------------
# Phase 1a — OCR  (exact port of Colab Cell 2)
# ---------------------------------------------------------------------------

def _canonicalize(text):
    text = text.upper()
    if "100" in text:   return "100_GOAL"
    if "50" in text:    return "50_GOAL"
    if "DOUBLE" in text: return "DOUBLE KO"
    if "TRIPLE" in text: return "TRIPLE KO"
    if "QUADRA" in text: return "QUADRA KO"
    if "PENTA" in text:  return "PENTA KO"
    if "STREAK" in text: return "KO STREAK"
    if re.search(r'\b(RAYQUAZA|ZAPDOS|REGIELEKI|REGIROCK|REGICE|REGISTEEL)\b', text):
        return "OBJECTIVE"
    if "GOAL" in text: return "GOAL"
    if "KO" in text:   return "KO"
    return text

def _classify_event(text):
    text = text.upper()
    if "100" in text: return "MASSIVE_SCORE", 50
    if "50"  in text: return "MAJOR_SCORE",   30
    if re.search(r'\b(YOU WERE DEFEATED|DEFEATED)\b', text) and \
       not re.search(r'\b(SECURED|STOLEN)\b', text):
        return "PLAYER_DEATH", -10
    if re.search(r'\b(DOUBLE|TRIPLE|QUADRA|PENTA)\s+KO\b|\b\d+\s+KO\s+STREAK\b', text):
        return "MULTI_KO", 10
    if re.search(r'\b(RAYQUAZA|ZAPDOS|REGIELEKI|REGIROCK|REGICE|REGISTEEL)\s+(SECURED|STOLEN)\b', text):
        return "MAJOR_OBJECTIVE", 10
    if re.search(r'\b(SECURED|STOLEN)\b', text): return "MINOR_OBJECTIVE", 5
    if re.search(r'\b(GOAL|DESTROYED)\b', text): return "SCORING", 4
    if re.search(r'\bKO\b', text):               return "SINGLE_KO", 2
    return "ACTION_DETECTED", 1

def _normalize_score(text):
    raw = text.upper().strip()
    tokens = re.findall(r'[A-Z0-9]+', raw)
    for tok in tokens:
        if tok in {"100","1OO","I00","IOO","L00","10O","JOO"}: return "100"
        if re.match(r'^(100|1OO|I00|IOO|L00|10O|JOO)[A-Z]$', tok): return "100"
        if tok in {"50","5O","S0"}: return "50"
        if re.match(r'^(50|5O|S0)[A-Z]$', tok): return "50"
        if tok == "SO" and re.search(r'\b(SCORE|GOAL)\b', raw): return "50"
    return None


def extract_gameplay_events(video_path: str, out_dir: str = "data/inputs") -> str:
    """
    Dual-crop easyocr scan at 2 FPS.
    Broad crop: KOs, objectives, deaths.
    Sniper crop: 50 / 100 score events.
    Produces: <out_dir>/ocr_structured_log.json
    """
    print(f"\n[OCR] Booting easyocr engine for: {video_path}")
    use_gpu = os.environ.get("LOCAL_ANALYZER_GPU", "1") != "0"

    import easyocr
    reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)

    os.makedirs(out_dir, exist_ok=True)
    debug_dir = os.path.join(out_dir, "ocr_debug_crops")
    os.makedirs(debug_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_every = max(1, int(fps * OCR_SAMPLE_INTERVAL_FPS))

    allowlist       = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 :"
    score_allowlist = "0123456789IOOLJS "
    VALID_SHORT     = {"KO", "GO", "GG", "UP"}

    structured_events = []
    rolling_memory    = deque(maxlen=5)
    last_sig, last_sig_t  = None, 0.0
    last_score_sig, last_score_t = None, -999.0

    print(f"[OCR] Scanning at 2 FPS ({total_frames} frames total)...")
    pbar = tqdm(total=total_frames, desc="OCR scan", unit="frame")
    cur  = 0

    while cap.isOpened():
        ret = cap.grab()
        if not ret:
            break
        t = round(cur / fps, 1)

        if cur % sample_every == 0:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                h, w = frame.shape[:2]

                # -- PASS 1: broad crop (KO / objective / death) -------------
                crop_b = cv2.resize(
                    frame[int(h*0.15):int(h*0.60), 0:w],
                    None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                results_b = reader.readtext(crop_b, detail=1, allowlist=allowlist)

                words, best_conf = [], 0.0
                for _, text, prob in results_b:
                    txt = text.upper().strip()
                    if _normalize_score(txt) is not None:
                        continue
                    txt = re.sub(r'\b\d{2}\s*:?\s*\d{2}\b', '', txt)
                    txt = re.sub(
                        r'\b(POK|MON|UNIB|UNIT|ROAD|MASTER|POKMON|UNITE|FPS)\b', '', txt
                    ).strip()
                    if not txt:
                        continue
                    if len(txt) <= 2 and txt not in VALID_SHORT:
                        continue
                    if prob > 0.35:
                        words.append(txt)
                        best_conf = max(best_conf, round(prob, 2))

                detected = re.sub(r'\s+', ' ', " ".join(words)).strip()
                cat, wt  = _classify_event(detected)

                if cat not in ("ACTION_DETECTED", "MASSIVE_SCORE", "MAJOR_SCORE"):
                    rolling_memory.append({"category": cat, "text": detected,
                                           "confidence": best_conf, "weight": wt})
                else:
                    rolling_memory.append({"category": "NONE", "confidence": 0.0})

                if len(rolling_memory) == 5:
                    cats = [x["category"] for x in rolling_memory if x["category"] != "NONE"]
                    if cats:
                        top_cat, cnt = Counter(cats).most_common(1)[0]
                        if cnt >= 2:
                            matches = [x for x in rolling_memory if x["category"] == top_cat]
                            avg_c   = round(sum(x["confidence"] for x in matches) / len(matches), 2)
                            best    = max(matches, key=lambda x: x["confidence"])
                            sig     = (top_cat, best["text"])
                            if sig != last_sig or (t - last_sig_t) > SIGNATURE_RESET_SECONDS:
                                structured_events.append({
                                    "timestamp":      t,
                                    "event_type":     top_cat,
                                    "priority_weight": best["weight"],
                                    "raw_text":       best["text"],
                                    "canonical_text": _canonicalize(best["text"]),
                                    "confidence":     avg_c,
                                })
                                last_sig, last_sig_t = sig, t

                # -- PASS 2: sniper crop (50 / 100 score) --------------------
                crop_s = cv2.resize(
                    frame[int(h*0.20):int(h*0.50), int(w*0.30):int(w*0.70)],
                    None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                results_s = reader.readtext(crop_s, detail=1, allowlist=score_allowlist)

                for bbox, text, prob in results_s:
                    norm = _normalize_score(text.upper().strip())
                    if norm and prob > 0.40:
                        box_area = (bbox[1][0]-bbox[0][0]) * (bbox[2][1]-bbox[1][1])
                        if box_area < 250:
                            continue
                        etype = "MASSIVE_SCORE" if norm == "100" else "MAJOR_SCORE"
                        sig   = f"{norm}_GOAL"
                        if sig != last_score_sig or (t - last_score_t) > SCORE_RESET_SECONDS:
                            structured_events.append({
                                "timestamp":      t,
                                "event_type":     etype,
                                "priority_weight": 50 if norm == "100" else 30,
                                "raw_text":       norm,
                                "canonical_text": sig,
                                "confidence":     round(prob, 2),
                            })
                            last_score_sig, last_score_t = sig, t
                            print(f"  [OCR] SCORE {etype} at {t}s")
                        break

        cur += 1
        pbar.update(1)

    pbar.close()
    cap.release()

    out_path = os.path.join(out_dir, "ocr_structured_log.json")
    with open(out_path, "w") as f:
        json.dump(structured_events, f, indent=4)

    print(f"[OCR] Done. {len(structured_events)} events -> {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Phase 1b — Audio hype  (exact port of Colab Cell 3)
# ---------------------------------------------------------------------------

def extract_audio_hype(video_path: str, out_dir: str = "data/inputs") -> str:
    """
    RMS loudness per second, top 10% = AUDIO_HYPE_SPIKE.
    Produces: <out_dir>/audio_hype_log.json
    """
    print(f"\n[Audio] Extracting hype events from: {video_path}")
    from scipy.io import wavfile

    os.makedirs(out_dir, exist_ok=True)
    temp_dir = os.path.join(out_dir, "..", "temp")
    os.makedirs(temp_dir, exist_ok=True)
    temp_wav = os.path.join(temp_dir, "temp_audio.wav")

    cmd = (f'ffmpeg -y -i "{video_path}" -vn -acodec pcm_s16le '
           f'-ar 44100 -ac 1 "{temp_wav}" -loglevel quiet')
    subprocess.call(cmd, shell=True)
    if not os.path.exists(temp_wav):
        print("[Audio] ERROR: ffmpeg audio extraction failed.")
        return ""

    sample_rate, data = wavfile.read(temp_wav)
    total_seconds = len(data) // sample_rate
    hype_events   = []

    for sec in range(total_seconds):
        chunk = data[sec * sample_rate:(sec + 1) * sample_rate]
        rms   = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
        hype_events.append({"timestamp": float(sec), "volume": rms})

    vols      = [e["volume"] for e in hype_events]
    threshold = float(np.percentile(vols, 90))

    spikes = [
        {
            "timestamp":      e["timestamp"],
            "event_type":     "AUDIO_HYPE_SPIKE",
            "priority_weight": 8,
            "raw_text":       f"Volume Level: {int(e['volume'])}",
        }
        for e in hype_events if e["volume"] >= threshold
    ]

    try:
        os.remove(temp_wav)
    except OSError:
        pass

    out_path = os.path.join(out_dir, "audio_hype_log.json")
    with open(out_path, "w") as f:
        json.dump(spikes, f, indent=4)

    print(f"[Audio] Done. {len(spikes)} hype spikes -> {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Phase 1c — Motion chaos  (exact port of Colab Cell 4)
# ---------------------------------------------------------------------------

def extract_motion_chaos(video_path: str, out_dir: str = "data/inputs") -> str:
    """
    Frame-diff at 2 FPS on a tight gameplay crop (ignores UI/minimap).
    Top 10% chaos scores = VISUAL_CHAOS_SPIKE.
    Produces: <out_dir>/motion_events_log.json
    """
    print(f"\n[Motion] Scanning chaos for: {video_path}")
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_every = max(1, int(fps * 0.5))

    chaos_events = []
    prev_gray    = None
    cur          = 0
    pbar = tqdm(total=total_frames, desc="Motion scan", unit="frame")

    while cap.isOpened():
        ret = cap.grab()
        if not ret:
            break
        t = round(cur / fps, 1)

        if cur % sample_every == 0:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                # tight gameplay crop: ignore HUD / minimap edges
                crop = frame[int(h*0.12):int(h*0.55),
                             int(w*0.10):int(w*0.90)]
                small     = cv2.resize(crop, None, fx=0.5, fy=0.5)
                curr_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

                if prev_gray is not None:
                    diff         = cv2.absdiff(prev_gray, curr_gray)
                    chaos_score  = float(np.mean(diff))
                    motion_pixels = int(np.count_nonzero(diff > 20))
                    if chaos_score > 2.0:
                        chaos_events.append({
                            "timestamp":      t,
                            "event_type":     "VISUAL_CHAOS_SPIKE",
                            "priority_weight": 6,
                            "raw_text":       (f"Chaos Score: {round(chaos_score,1)}"
                                               f" | Pixels: {motion_pixels}"),
                        })
                prev_gray = curr_gray

        cur += 1
        pbar.update(1)

    pbar.close()
    cap.release()

    if chaos_events:
        scores    = [_parse_motion_score(e["raw_text"]) for e in chaos_events]
        threshold = float(np.percentile(scores, 90))
        chaos_events = [e for e in chaos_events
                        if _parse_motion_score(e["raw_text"]) >= threshold]

    out_path = os.path.join(out_dir, "motion_events_log.json")
    with open(out_path, "w") as f:
        json.dump(chaos_events, f, indent=4)

    print(f"[Motion] Done. {len(chaos_events)} chaos spikes -> {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Phase 1.5 — Fusion  (exact port of Colab Cell 5)
# ---------------------------------------------------------------------------

def _overlap_ratio(cs, ce, ss, se):
    ov  = max(0, min(ce, se) - max(cs, ss))
    mn  = min(ce - cs, se - ss)
    return ov / mn if mn > 0 else 0.0

def _apply_nms(candidates, threshold=0.30):
    candidates = sorted(candidates,
                        key=lambda x: _safe_float(x.get("importance_score", 0)),
                        reverse=True)
    selected = []
    for cand in candidates:
        if all(_overlap_ratio(cand["start_time"], cand["end_time"],
                              s["start_time"], s["end_time"]) <= threshold
               for s in selected):
            selected.append(cand)
    return selected

def _build_impact_events(ocr_events: List[Dict]) -> List[Dict]:
    """Cluster OCR events into KO/score combos (exact Colab logic)."""
    if not ocr_events:
        return []
    sorted_ev = sorted(ocr_events, key=_get_ts)
    clusters: List[List] = []
    cur_cl: List = []

    for ev in sorted_ev:
        ts = _get_ts(ev)
        if not cur_cl or ts - _get_ts(cur_cl[-1]) <= IMPACT_COMBO_WINDOW:
            cur_cl.append(ev)
        else:
            clusters.append(cur_cl)
            cur_cl = [ev]
    if cur_cl:
        clusters.append(cur_cl)

    impacts = []
    for cl in clusters:
        timestamps = [_get_ts(e) for e in cl]
        c_start, c_end = min(timestamps), max(timestamps)

        ctexts = [e.get("canonical_text", "") for e in cl]
        etypes = [e.get("event_type", "")     for e in cl]

        has_ko    = any("KO"   in t or "KO"   in et for t, et in zip(ctexts, etypes))
        has_100   = any(t == "100_GOAL" for t in ctexts)
        has_50    = any(t == "50_GOAL"  for t in ctexts)
        has_death = any(et == "PLAYER_DEATH" for et in etypes)
        goal_val  = 100 if has_100 else 50 if has_50 else 0

        score_ev = [e for e in cl if e.get("canonical_text") in ("50_GOAL","100_GOAL")]
        ko_ev    = [e for e in cl if "KO" in e.get("canonical_text","") or "KO" in e.get("event_type","")]

        def _min_ts(ev_list): return min(_get_ts(e) for e in ev_list) if ev_list else None
        def _max_ts(ev_list): return max(_get_ts(e) for e in ev_list) if ev_list else None

        first_score = _min_ts(score_ev); last_score = _max_ts(score_ev)
        first_ko    = _min_ts(ko_ev);    last_ko    = _max_ts(ko_ev)

        if goal_val and has_ko:
            combo   = "KO_THEN_SCORE" if first_ko < first_score else "SCORE_THEN_KO"
            first_m = min(first_score, first_ko)
            last_m  = max(last_score,  last_ko)
            score   = (120 if goal_val == 100 else 95) - (20 if has_death else 0)
            impacts.append(dict(
                timestamp=round(c_start,1), combo_type=combo,
                first_score_ts=first_score, last_score_ts=last_score,
                first_ko_ts=first_ko, last_ko_ts=last_ko,
                first_meaning_ts=round(first_m,1), last_meaning_ts=round(last_m,1),
                payoff_ts=round(last_m,1), goal_value=goal_val,
                ko_signal=True, goal_signal=True, score_and_ko_combo=True,
                death_signal=has_death, player_impact_score=score,
                story_hint=f"KO then scores {goal_val}" if combo=="KO_THEN_SCORE"
                           else f"Scores {goal_val} then gets KO",
            ))
        elif goal_val:
            impacts.append(dict(
                timestamp=round(c_start,1),
                combo_type="MASSIVE_SCORE" if goal_val==100 else "MAJOR_SCORE",
                first_score_ts=first_score, last_score_ts=last_score,
                first_ko_ts=None, last_ko_ts=None,
                first_meaning_ts=round(first_score,1), last_meaning_ts=round(last_score,1),
                payoff_ts=round(last_score,1), goal_value=goal_val,
                ko_signal=False, goal_signal=True, score_and_ko_combo=False,
                death_signal=has_death,
                player_impact_score=90 if goal_val==100 else 70,
                story_hint=f"Scores {goal_val}",
            ))
        elif has_ko:
            score = 5 if has_death else 35
            impacts.append(dict(
                timestamp=round(c_start,1), combo_type="KO_ONLY",
                first_score_ts=None, last_score_ts=None,
                first_ko_ts=first_ko, last_ko_ts=last_ko,
                first_meaning_ts=round(first_ko,1), last_meaning_ts=round(last_ko,1),
                payoff_ts=round(last_ko,1), goal_value=0,
                ko_signal=True, goal_signal=False, score_and_ko_combo=False,
                death_signal=has_death, player_impact_score=score,
                story_hint="KO with death" if has_death else "Clean KO",
            ))

    return sorted(impacts, key=lambda x: x.get("player_impact_score",0), reverse=True)


def _enrich_candidates(candidates: List[Dict], impacts: List[Dict]) -> List[Dict]:
    enriched = []
    for orig in candidates:
        cand  = dict(orig)
        cs    = _safe_float(cand.get("start_time", cand.get("start", 0)))
        ce    = _safe_float(cand.get("end_time",   cand.get("end",   0)))
        ad    = _safe_float(cand.get("audio_density",  0))
        md    = _safe_float(cand.get("motion_density", 0))
        pv    = _safe_float(cand.get("peak_volume",    0))
        vis   = round(ad * 2.0 + md * 1.5 + pv / 1000.0, 2)
        cand["visual_support_score"] = vis
        cand["risk_flags"]           = []

        matching = [im for im in impacts
                    if _safe_float(im.get("first_meaning_ts", im.get("timestamp",0))) <= ce
                    and _safe_float(im.get("last_meaning_ts",  im.get("timestamp",0))) >= cs]

        if matching:
            best  = max(matching, key=lambda x: _safe_float(x.get("player_impact_score",0)))
            combo = best.get("combo_type", "GENERIC_ACTION")
            if combo in ("KO_THEN_SCORE","SCORE_THEN_KO","MASSIVE_SCORE","MAJOR_SCORE"):
                fm = _safe_float(best.get("first_meaning_ts", cs))
                lm = _safe_float(best.get("last_meaning_ts",  ce))
                py = _safe_float(best.get("payoff_ts",        ce))
                cand["start_time"] = max(0.0, fm - CONTEXT_PAD_SECONDS)
                cand["end_time"]   = py + PAYOFF_TAIL_SECONDS
            cand.update({
                "combo_type":          combo,
                "goal_value":          best.get("goal_value", 0),
                "player_impact_score": best.get("player_impact_score", 10),
                "story_hint":          best.get("story_hint",""),
                "goal_signal":         best.get("goal_signal", False),
                "ko_signal":           best.get("ko_signal",   False),
                "score_and_ko_combo":  best.get("score_and_ko_combo", False),
                "death_signal":        best.get("death_signal", False),
            })
            for k in ("first_score_ts","last_score_ts","first_ko_ts","last_ko_ts",
                      "first_meaning_ts","last_meaning_ts","payoff_ts"):
                cand[k] = best.get(k)
            ocr = list(set(cand.get("ocr_events", [])))
            if cand["goal_value"] == 100: ocr.append("100_GOAL")
            elif cand["goal_value"] == 50: ocr.append("50_GOAL")
            if cand["ko_signal"]:    ocr.append("KO")
            if cand["death_signal"]: ocr.append("PLAYER_DEATH")
            cand["ocr_events"] = sorted(set(ocr))
        else:
            ocr = cand.get("ocr_events", [])
            cand.update({
                "combo_type": "GENERIC_ACTION", "goal_value": 0,
                "player_impact_score": 10, "story_hint": "Standard gameplay action",
                "goal_signal": False, "ko_signal": any("KO" in str(x) for x in ocr),
                "score_and_ko_combo": False,
                "death_signal": any("PLAYER_DEATH" in str(x) or "DEFEATED" in str(x) for x in ocr),
            })

        if vis < 4.0:
            cand["risk_flags"].append("LOW_VISUAL_SUPPORT")
        if cand.get("death_signal") and not cand.get("goal_value"):
            cand["risk_flags"].append("DEATH_WITH_NO_PAYOFF")
        dur = cand["end_time"] - cand["start_time"]
        if dur < 8.0:  cand["risk_flags"].append("SHORT_CONTEXT")
        if dur > 35.0: cand["risk_flags"].append("LONG_DEAD_AIR_RISK")

        # sanitise times
        cand["start_time"] = max(0.0, _safe_float(cand.get("start_time"), cs))
        cand["end_time"]   = _safe_float(cand.get("end_time"), ce)
        if cand["end_time"] <= cand["start_time"]:
            cand["start_time"], cand["end_time"] = cs, ce
        cand["importance_score"] = _safe_float(cand.get("importance_score", 0))
        if not isinstance(cand.get("ocr_events"), list):
            cand["ocr_events"] = []

        enriched.append(cand)
    return enriched


def fuse_signals(out_dir: str = "data/inputs") -> str:
    """
    Read ocr_structured_log.json + audio_hype_log.json + motion_events_log.json
    from out_dir and produce candidate_windows.json + player_impact_events.json.
    Exact port of Colab Cell 5.
    """
    print("\n[Fusion] Building candidate windows...")

    def _load(name):
        p = os.path.join(out_dir, name)
        if not os.path.exists(p):
            print(f"  [Fusion] WARNING: {name} not found, skipping.")
            return []
        with open(p) as f:
            return json.load(f)

    ocr_events    = _load("ocr_structured_log.json")
    audio_events  = _load("audio_hype_log.json")
    motion_events = _load("motion_events_log.json")

    all_ev = []
    for e in ocr_events:    all_ev.append({"time": _get_ts(e), "type": "OCR",    "data": e})
    for e in audio_events:  all_ev.append({"time": _get_ts(e), "type": "AUDIO",  "data": e})
    for e in motion_events: all_ev.append({"time": _get_ts(e), "type": "MOTION", "data": e})
    all_ev.sort(key=lambda x: x["time"])

    # Cluster events within CLUSTER_GAP_SECONDS of each other
    clusters: List[List] = []
    if all_ev:
        cur_cl = [all_ev[0]]
        for ev in all_ev[1:]:
            if ev["time"] - cur_cl[-1]["time"] <= CLUSTER_GAP_SECONDS:
                cur_cl.append(ev)
            else:
                clusters.append(cur_cl)
                cur_cl = [ev]
        clusters.append(cur_cl)

    raw_candidates = []
    for idx, cl in enumerate(clusters):
        t_start = cl[0]["time"]
        t_end   = cl[-1]["time"]
        c_ocr   = [e["data"] for e in cl if e["type"] == "OCR"]
        c_audio = [e["data"] for e in cl if e["type"] == "AUDIO"]
        c_motion= [e["data"] for e in cl if e["type"] == "MOTION"]

        if not c_ocr and (len(c_audio) + len(c_motion)) < 2:
            continue

        audio_density  = len(c_audio)
        motion_density = len(c_motion)
        peak_vol = _safe_float(max(
            [_safe_float(e["raw_text"].replace("Volume Level: ","")) for e in c_audio]
            if c_audio else [0]
        ))
        ocr_labels = [e.get("canonical_text","UNKNOWN") for e in c_ocr]
        ocr_score  = sum(OCR_BONUS.get(e.get("canonical_text",""), 0) for e in c_ocr)
        mot_sum    = sum(_parse_motion_score(m["raw_text"]) for m in c_motion)

        raw_score  = (min(50.0, audio_density * 2.0) +
                      min(50.0, mot_sum * 0.15) +
                      peak_vol / 1000.0 +
                      ocr_score)

        has_obj    = "OBJECTIVE" in ocr_labels
        pre_buf    = 5.0 if has_obj else 2.0   # tight windows for 13s shorts

        raw_candidates.append({
            "window_id":      f"CANDIDATE_{idx+1}",
            "start_time":     max(0.0, t_start - pre_buf),
            "end_time":       t_end + 3.0,   # 3s tail after last event
            "importance_score": round(raw_score, 1),
            "ocr_events":     list(set(ocr_labels)),
            "audio_density":  audio_density,
            "motion_density": motion_density,
            "peak_volume":    peak_vol,
        })

    impacts   = _build_impact_events(ocr_events)
    enriched  = _enrich_candidates(raw_candidates, impacts)

    for w in enriched:
        w["importance_score"] += _safe_float(w.get("player_impact_score", 0))

    enriched.sort(key=lambda x: _safe_float(x.get("importance_score",0)), reverse=True)
    deduped   = _apply_nms(enriched)

    final     = []
    combo_cnt = Counter()
    for c in deduped:
        ct = c.get("combo_type", "GENERIC_ACTION")
        if ct in ("SCORE_THEN_KO","KO_THEN_SCORE") and combo_cnt[ct] >= 3 and len(final) > 10:
            continue
        final.append(c)
        combo_cnt[ct] += 1
        if len(final) >= 20:
            break

    imp_path   = os.path.join(out_dir, "player_impact_events.json")
    debug_path = os.path.join(out_dir, "candidate_windows_enriched_debug.json")
    out_path   = os.path.join(out_dir, "candidate_windows.json")

    with open(imp_path,   "w") as f: json.dump(impacts, f, indent=4)
    with open(debug_path, "w") as f: json.dump(enriched, f, indent=4)
    with open(out_path,   "w") as f: json.dump(final,   f, indent=4)

    print(f"[Fusion] Done.")
    print(f"  OCR events : {len(ocr_events)}")
    print(f"  Impact evts: {len(impacts)}")
    print(f"  Candidates : {len(final)} (after NMS)")
    for combo, cnt in combo_cnt.items():
        print(f"    {combo}: {cnt}")
    return out_path


# ---------------------------------------------------------------------------
# Top-level: run all phases on one video
# ---------------------------------------------------------------------------

def run_full_analysis(video_path: str, out_dir: str = "data/inputs") -> str:
    """
    Runs OCR -> Audio -> Motion -> Fusion on a single video file.
    Returns path to candidate_windows.json.
    All JSONs land in out_dir (default: data/inputs/).
    """
    print(f"\n{'='*60}")
    print(f"  LOCAL ANALYZER — Full analysis")
    print(f"  Video : {video_path}")
    print(f"  Output: {out_dir}")
    print(f"{'='*60}\n")

    extract_gameplay_events(video_path, out_dir)
    extract_audio_hype(video_path, out_dir)
    extract_motion_chaos(video_path, out_dir)
    return fuse_signals(out_dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.preprocess.local_analyzer <video_path> [out_dir]")
        sys.exit(1)
    vp  = sys.argv[1]
    od  = sys.argv[2] if len(sys.argv) > 2 else "data/inputs"
    run_full_analysis(vp, od)
