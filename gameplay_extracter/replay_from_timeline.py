"""
Reads the saved timeline JSON and cuts all validated matches directly.
No re-scan needed -- uses the coarse-scan data already on disk.
"""
import json, math, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(HERE, "output")
DEBUG_DIR  = os.path.join(HERE, "debug")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TIMELINE = os.path.join(DEBUG_DIR,
    "timeline_\U0001f534 LIVE RANKED GRIND! Pokémon UNITE Shorts _UpWlPgbdtSQ_.json")

VOD_PATH = os.path.join(os.path.dirname(HERE),
    "data", "raw_vods",
    "LIVE_RANKED_GRIND_Pokemon_UNITE_Shorts_UpWlPgbdtSQ.mp4")

# ---- params (must match original scan) ----
COARSE          = 4.0
EXIT_GAP_SEC    = 28.0
EXIT_GAP_SAMP   = max(2, int(math.ceil(EXIT_GAP_SEC / COARSE)))
ENTER_CONSEC    = 3
STRUCT_THRESH   = 0.70
MIN_MATCH_SEC   = 300.0
MAX_MATCH_SEC   = 1200.0
START_PRE_PAD   = 6.0
END_POST_PAD    = 90.0   # 90s covers HUD loss + Time's Up screen + result screen
OCR_CONSIST_MIN = 0.50
OCR_MIN_READS   = 5

def fmt_t(s):
    s = int(round(s))
    return f"{s//3600:02d}:{(s%3600)//60:02d}:{s%60:02d}"

def validate(readings):
    if len(readings) < OCR_MIN_READS:
        return False, f"only {len(readings)} readings"
    good = total = 0
    for (t1,r1),(t2,r2) in zip(readings, readings[1:]):
        dt = t2 - t1
        if dt <= 0 or dt > 120: continue
        total += 1
        if abs((r1-r2) - dt) <= max(2.0, 0.25*dt): good += 1
    consistency = good/total if total else 0.0
    vals  = np.array([r for _,r in readings])
    times = np.array([t for t,_ in readings])
    t_span = float(times[-1] - times[0])
    p5, p95 = float(np.percentile(vals,5)), float(np.percentile(vals,95))
    slope = (p95-p5)/t_span if t_span > 0 else 0.0
    slope_ok = 0.55 <= slope <= 1.5
    ok = consistency >= OCR_CONSIST_MIN and slope_ok
    reason = "OK" if ok else f"slope={slope:.2f} consist={consistency:.0%}"
    return ok, reason

def refine_boundary(cap, t_lo, t_hi, find_first, w=1280):
    import cv2
    last_hit = None
    t = t_lo
    while t <= t_hi:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0,t)*1000)
        ok, frame = cap.read()
        if ok and frame is not None:
            h, fw = frame.shape[:2]
            frame = cv2.resize(frame, (w, max(2, int(h*w/fw))))
            # simple white-digit-blob presence check on top band
            band = frame[:int(frame.shape[0]*0.55), :]
            gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
            v = band.max(axis=2)
            bright = ((v >= 190) & (gray >= 140)).sum()
            score = min(1.0, bright / 300.0)
            if score >= 0.35:
                if find_first: return t
                last_hit = t
        t += 1.0
    if find_first: return t_lo
    return last_hit if last_hit else t_lo

def cut(vod, start, end, out_path):
    dur = end - start
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-ss", f"{start:.2f}", "-i", vod,
           "-t", f"{dur:.2f}", "-c", "copy",
           "-avoid_negative_ts", "make_zero", out_path]
    r = subprocess.run(cmd)
    return r.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0

print(f"\nReading saved timeline: {os.path.basename(TIMELINE)}")
with open(TIMELINE) as f:
    data = json.load(f)

samples  = data["samples"]
duration = data["duration_sec"]
timer_roi = data.get("timer_roi")
print(f"VOD duration: {fmt_t(duration)}  ({len(samples)} scan frames)")
print(f"Timer ROI: {timer_roi}")

# --- re-run state machine ---
segments = []
in_match = consec_in = consec_out = 0
seg_start_idx = last_present_idx = 0
for idx, e in enumerate(samples):
    if e["present"]:
        consec_in += 1; consec_out = 0; last_present_idx = idx
        if not in_match and consec_in >= ENTER_CONSEC:
            in_match = True
            seg_start_idx = idx - (ENTER_CONSEC - 1)
    else:
        consec_out += 1; consec_in = 0
        if in_match and consec_out >= EXIT_GAP_SAMP:
            in_match = False
            segments.append({"si": seg_start_idx, "ei": last_present_idx})
if in_match:
    segments.append({"si": seg_start_idx, "ei": last_present_idx})

print(f"\nFound {len(segments)} candidate segments. Validating...\n")

accepted = []
for i, seg in enumerate(segments, 1):
    s_t = samples[seg["si"]]["t"]
    e_t = samples[seg["ei"]]["t"]
    raw_dur = e_t - s_t
    entries  = samples[seg["si"]:seg["ei"]+1]
    readings = [(e["t"], e["timer_remaining"]) for e in entries if "timer_remaining" in e]
    ok, reason = validate(readings)
    dur_ok = MIN_MATCH_SEC <= raw_dur <= MAX_MATCH_SEC
    verdict = "ACCEPT" if (ok and dur_ok) else "REJECT"
    if not dur_ok:
        reason = f"duration {raw_dur/60:.1f} min out of range"
    print(f"  Seg {i}: {fmt_t(s_t)} -> {fmt_t(e_t)} ({raw_dur/60:.1f} min)  "
          f"OCR={len(readings)}  {reason}  -> {verdict}")
    if ok and dur_ok:
        accepted.append({"s_t": s_t, "e_t": e_t, "raw_dur": raw_dur})

print(f"\n{len(accepted)} matches accepted. Opening VOD for boundary refinement...")
import cv2
cap = cv2.VideoCapture(VOD_PATH)

outputs = []
vod_safe = "LIVE_RANKED_GRIND_Pokemon_UNITE_Shorts_UpWlPgbdtSQ"
for i, m in enumerate(accepted, 1):
    s_t, e_t = m["s_t"], m["e_t"]
    hud_start = refine_boundary(cap, max(0, s_t - COARSE*(ENTER_CONSEC+2)),
                                s_t + COARSE, find_first=True)
    hud_end   = refine_boundary(cap, e_t - COARSE,
                                min(duration, e_t + EXIT_GAP_SEC), find_first=False)
    final_start = max(0.0, hud_start - START_PRE_PAD)
    final_end   = min(duration, hud_end + END_POST_PAD)
    out_name = f"{vod_safe}_match_{i:03d}_{int(final_start)}s_to_{int(final_end)}s.mp4"
    out_path = os.path.join(OUTPUT_DIR, out_name)
    print(f"\n  Match {i}: {fmt_t(final_start)} -> {fmt_t(final_end)} "
          f"({(final_end-final_start)/60:.1f} min)")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        print(f"    Already exists, skipping.")
        outputs.append(out_path)
        continue
    if cut(VOD_PATH, final_start, final_end, out_path):
        sz = os.path.getsize(out_path)/1024/1024
        print(f"    Saved: {out_name}  ({sz:.0f} MB)")
        outputs.append(out_path)
    else:
        print(f"    ffmpeg FAILED for match {i}")

cap.release()
print(f"\n{'='*60}")
print(f"Done! {len(outputs)} matches extracted to:")
for p in outputs:
    sz = os.path.getsize(p)/1024/1024
    print(f"  * {os.path.basename(p)}  ({sz:.0f} MB)")
