#!/usr/bin/env python3
"""
run_this_vod.py
===============
Zero-interaction E2E pipeline for the Pokemon Unite VOD.

Steps:
  1. Download YouTube VOD via yt-dlp
  2. Extract GO->Time's Up matches (gameplay_extracter)
  3. Run LOCAL analysis (OCR + audio + motion + fusion) on each match
  4. Shortlist best candidate windows
  5. Render final Shorts (meme + BGM, ~13s each)

Run with:
    .venv\Scripts\activate
    python run_this_vod.py

Output:  data/final_outputs/
"""

import json, os, subprocess, sys

VOD_URL     = "https://www.youtube.com/live/eqkPHDx1gRA"
RAW_DIR     = os.path.join("data", "raw_vods")
GE_OUT      = os.path.join("gameplay_extracter", "output")
GE_ANALYSIS = os.path.join("gameplay_extracter", "analysis")
INPUTS_DIR  = os.path.join("data", "inputs")
FINAL_DIR   = os.path.join("data", "final_outputs")
VIDEO_EXTS  = (".mp4", ".mkv", ".webm", ".mov")

for d in [RAW_DIR, GE_OUT, GE_ANALYSIS, INPUTS_DIR, FINAL_DIR]:
    os.makedirs(d, exist_ok=True)

# load .env
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def banner(step, title):
    print(f"\n{'='*62}\n  STEP {step}: {title}\n{'='*62}")


def list_vids(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(VIDEO_EXTS))


# ---- STEP 1: Download -------------------------------------------------------
banner(1, "DOWNLOAD VOD")

# Extract video ID from URL
vid_id = VOD_URL.split("/")[-1].split("?")[0]  # eqkPHDx1gRA
print(f"  Video ID: {vid_id}")

existing = list_vids(RAW_DIR)
vod_path = ""

# Check if already downloaded (same video ID in filename)
for f in existing:
    if vid_id in f:
        vod_path = os.path.join(RAW_DIR, f)
        print(f"  Already downloaded: {f}")
        break

if not vod_path:
    print(f"  Downloading: {VOD_URL}")
    # Include [%(id)s] so the video ID appears in the filename
    out_tmpl = os.path.join(RAW_DIR, "%(title)s [%(id)s].%(ext)s")
    r = subprocess.run([
        "yt-dlp", "-f", "bestvideo[height<=1080]+bestaudio/best",
        "--merge-output-format", "mp4",
        "-o", out_tmpl, VOD_URL
    ])
    if r.returncode != 0:
        print("  yt-dlp FAILED. Make sure yt-dlp is installed: pip install yt-dlp")
        sys.exit(1)
    # pick newest file that contains the video ID
    new_vids = [f for f in list_vids(RAW_DIR) if vid_id in f]
    if not new_vids:
        # fallback: newest file overall
        all_vids = sorted(list_vids(RAW_DIR),
                          key=lambda f: os.path.getmtime(os.path.join(RAW_DIR, f)))
        new_vids = all_vids[-1:] if all_vids else []
    if not new_vids:
        print("  Download succeeded but no file found.")
        sys.exit(1)
    vod_path = os.path.join(RAW_DIR, new_vids[-1])
    print(f"  Downloaded: {os.path.basename(vod_path)}")

print(f"  VOD: {vod_path}  ({os.path.getsize(vod_path)/1024**3:.2f} GB)")


# ---- STEP 2: Extract matches ------------------------------------------------
banner(2, "EXTRACT MATCHES  (GO -> Time's Up, lossless)")

# Only count matches that belong to THIS VOD (filename contains the video ID)
all_existing_matches = list_vids(GE_OUT)
vod_matches = [m for m in all_existing_matches if vid_id in m]

if vod_matches:
    matches = vod_matches
    print(f"  {len(matches)} match(es) already extracted for {vid_id} -- skipping re-scan.")
    print("  Delete gameplay_extracter/output/*eqkPHDx1gRA* to force re-extraction.")
else:
    r = subprocess.run([sys.executable, "-m",
                        "gameplay_extracter.extract_matches", vod_path])
    if r.returncode != 0:
        print("  Extract FAILED. Check output above.")
        sys.exit(1)
    all_matches = list_vids(GE_OUT)
    # Filter strictly to matches for this VOD (contains the video ID)
    vod_matches = [m for m in all_matches if vid_id in m]
    matches = vod_matches
    print(f"  Extracted {len(matches)} match(es).")

if not matches:
    print("  No matches found -- VOD may not contain detectable Unite gameplay.")
    sys.exit(1)

for m in matches:
    sz = os.path.getsize(os.path.join(GE_OUT, m)) / 1024**2
    print(f"    {m}  ({sz:.0f} MB)")


# ---- STEP 3: Local OCR + audio + motion + fusion analysis ------------------
banner(3, "LOCAL ANALYSIS  (OCR + audio + motion + fusion)")

from src.preprocess.local_analyzer import run_full_analysis

SIGNAL_LOGS = ["ocr_structured_log.json", "audio_hype_log.json",
               "motion_events_log.json", "player_impact_events.json"]

# every timestamp-bearing field that must be shifted match-relative -> VOD-absolute
CAND_TS_FIELDS = ("payoff_ts", "first_meaning_ts", "last_meaning_ts",
                  "first_score_ts", "last_score_ts", "first_ko_ts", "last_ko_ts",
                  "timestamp")
EVENT_TS_FIELDS = ("timestamp", "time", "t", "ts", "second",
                   "payoff_ts", "first_meaning_ts", "last_meaning_ts",
                   "first_score_ts", "last_score_ts", "first_ko_ts", "last_ko_ts")


def _match_vod_offset(match_filename: str) -> float:
    """Extract VOD start offset (seconds) from match filename.
    e.g. '...match_001_1155s_to_1779s.mp4' -> 1155.0
    Returns 0.0 if not parseable (safe fallback).
    """
    import re as _re
    m = _re.search(r'_(\d+)s_to_\d+s', match_filename)
    return float(m.group(1)) if m else 0.0


def _shift_fields(obj: dict, fields, offset: float) -> dict:
    """Add offset to every numeric field in `fields` that is present."""
    for k in fields:
        v = obj.get(k)
        if isinstance(v, (int, float)):
            obj[k] = v + offset
    return obj


all_candidates = []
# merged, VOD-absolute raw signal logs (so the Viral Quality Gate's per-second
# slow-walking / first-2-second / payoff analysis lines up across ALL matches)
merged_logs = {name: [] for name in SIGNAL_LOGS}

for match_file in matches:
    match_path = os.path.join(GE_OUT, match_file)
    stem       = os.path.splitext(match_file)[0]
    out_dir    = os.path.join(GE_ANALYSIS, stem)
    os.makedirs(out_dir, exist_ok=True)

    # Offset to convert match-relative timestamps -> VOD-absolute timestamps
    vod_offset = _match_vod_offset(match_file)
    print(f"\n  Match offset for {match_file}: +{vod_offset:.0f}s (VOD-absolute)")

    cand_json = os.path.join(out_dir, "candidate_windows.json")
    if os.path.exists(cand_json):
        print(f"  {match_file}: analysis already done, loading cached JSON.")
        with open(cand_json) as f:
            cands = json.load(f)
    else:
        print(f"  Analysing: {match_file}")
        cand_path = run_full_analysis(match_path, out_dir)
        cands = []
        if cand_path and os.path.exists(cand_path):
            with open(cand_path) as f:
                cands = json.load(f)

    # Shift window bounds AND every enrichment timestamp (payoff_ts, *_ts) so
    # the whole candidate stays internally consistent in VOD-absolute time.
    # Also make window_id unique across matches (each match independently names
    # its windows CANDIDATE_1..N, which would otherwise collide once merged and
    # cross-map Qwen verdicts / overwrite audit files).
    for c in cands:
        c["start_time"] = c.get("start_time", 0) + vod_offset
        c["end_time"]   = c.get("end_time",   0) + vod_offset
        _shift_fields(c, CAND_TS_FIELDS, vod_offset)
        c["window_id"] = f"m{int(vod_offset)}_{c.get('window_id', 'CAND')}"

    print(f"    -> {len(cands)} candidate windows")
    for c in sorted(cands, key=lambda x: x.get("importance_score", 0), reverse=True)[:3]:
        s, e = c.get("start_time", 0), c.get("end_time", 0)
        sc   = c.get("importance_score", 0)
        print(f"       t={int(s)//60:02d}:{int(s)%60:02d}  dur={e-s:.0f}s  "
              f"score={sc:.1f}  events={c.get('ocr_events', [])}")
    all_candidates.extend(cands)

    # Merge this match's raw signal logs (offset to VOD-absolute) so the gate
    # sees one continuous timeline instead of just the first match's events.
    for name in SIGNAL_LOGS:
        src_p = os.path.join(out_dir, name)
        if not os.path.exists(src_p):
            continue
        try:
            with open(src_p) as f:
                events = json.load(f)
        except Exception:
            continue
        if isinstance(events, list):
            for e in events:
                if isinstance(e, dict):
                    _shift_fields(e, EVENT_TS_FIELDS, vod_offset)
            merged_logs[name].extend(events)

if not all_candidates:
    print("\n  No candidates found in any match. Exiting.")
    sys.exit(1)

# Merge all candidates into data/inputs/candidate_windows.json
merged_path = os.path.join(INPUTS_DIR, "candidate_windows.json")
with open(merged_path, "w") as f:
    json.dump(all_candidates, f, indent=2)
print(f"\n  Total candidates: {len(all_candidates)} -> {merged_path}")

# Write the merged, VOD-absolute signal logs for the Viral Quality Gate
for name, events in merged_logs.items():
    with open(os.path.join(INPUTS_DIR, name), "w") as f:
        json.dump(events, f, indent=2)
    print(f"  Merged {len(events):>5} events -> data/inputs/{name}")


# ---- STEP 3.5: Qwen vision verification (best output) ----------------------
# OCR only sees text the game draws on screen. Qwen-VL actually WATCHES the
# frames, so it rescues genuinely good moments with no on-screen text (clean
# outplays, funny fails, clutch escapes) and rejects motion that is just
# walking/farming. Verdicts land in data/inputs/verified_candidate_windows_*.json,
# which the Viral Quality Gate then treats as authoritative.
# Skips cleanly (-> OCR/heuristics only) when no Qwen URL is set in .env, or
# when disabled with VSF_USE_QWEN=0.
banner("3.5", "QWEN VISION VERIFICATION  (watches frames, not just text)")

from src.preprocess.gameplay_verifier import GameplayVerifier

if os.getenv("VSF_USE_QWEN", "1") == "0":
    print("  VSF_USE_QWEN=0 -> skipping Qwen pass (OCR + heuristics only).")
elif not GameplayVerifier.is_configured():
    print("  No QWEN_BASE_URL / QWEN_PACING_URL in .env -> skipping Qwen pass.")
    print("  (Set the Qwen URL to let the model rescue text-less highlights.)")
else:
    # bound the cost: only the strongest candidates get a (slow) vision call;
    # the gate still judges the rest on OCR/heuristics.
    qwen_max = int(os.getenv("VSF_QWEN_MAX", "15"))
    to_verify = sorted(all_candidates,
                       key=lambda c: c.get("importance_score", 0),
                       reverse=True)[:qwen_max]
    print(f"  Verifying top {len(to_verify)} of {len(all_candidates)} candidates "
          f"with Qwen (VSF_QWEN_MAX={qwen_max})...")
    try:
        GameplayVerifier().verify_windows(to_verify, vod_path)
    except Exception as e:
        print(f"  ⚠️ Qwen pass failed ({type(e).__name__}: {e}). "
              f"Falling back to OCR + heuristics.")


# ---- STEP 4: Viral Quality Gate -> trim -> VOD cut -------------------------
banner(4, "VIRAL QUALITY GATE  (human-editor judgment -> trimmed VOD cut)")

from src.preprocess.viral_quality_gate import ViralQualityGate

SHORTLIST_DIR = os.path.join("data", "creative", "shortlisted_clips")
HINTS_PATH    = os.path.join(INPUTS_DIR, "shortlist_creative_hints.json")
os.makedirs(SHORTLIST_DIR, exist_ok=True)

# vibe keywords per story type, used by the renderer's local meme picker
STORY_MEME_VIBE = {
    "FUNNY_FAIL":     ["fail", "funny", "whiff", "oops"],
    "ENEMY_MISTAKE":  ["fail", "punished", "greedy", "funny"],
    "PANIC_SURVIVAL": ["panic", "close", "escape", "scared"],
    "LOW_HP_SURVIVAL":["clutch", "close", "survive", "tense"],
    "CLUTCH_ESCAPE":  ["clutch", "escape", "close", "hype"],
    "COMEBACK":       ["comeback", "hype", "reversal", "win"],
    "OBJECTIVE_STEAL":["steal", "clutch", "hype", "destroyed"],
    "CHAOTIC_FIGHT":  ["chaos", "fight", "hype", "battle"],
    "TEAMFIGHT":      ["fight", "hype", "battle", "win"],
    "MASSIVE_SCORE":  ["hype", "score", "win", "celebration"],
    "SCORE_AND_KO":   ["clutch", "hype", "win", "destroyed"],
    "KO_THEN_SCORE":  ["clutch", "hype", "win", "destroyed"],
    "OBJECTIVE_SECURE":["hype", "objective", "win", "secured"],
    "SOLO_OUTPLAY":   ["outplay", "hype", "destroyed", "1v1"],
    "BASE_DEFENSE":   ["defense", "clutch", "tense", "hold"],
}


def _cut_vod_clip(src, start, end, out_path):
    """Frame-accurate cut from VOD."""
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-ss", f"{start:.2f}", "-i", src,
           "-t", f"{end - start:.2f}",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-c:a", "aac", "-b:a", "160k",
           "-movflags", "+faststart", out_path]
    r = subprocess.run(cmd)
    return r.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0


# Load candidates written by Step 3 (VOD-absolute timestamps already applied)
cand_json = os.path.join(INPUTS_DIR, "candidate_windows.json")
with open(cand_json) as f:
    all_cands = json.load(f)

# Judge every candidate like a human Shorts editor. Approves only clips with a
# real payoff/story; rejects slow walking / wild farming / generic gameplay and
# writes a per-clip audit JSON to data/debug/viral_audit/ explaining every call.
gate   = ViralQualityGate(top_n=5)
gate.load_signals()
report = gate.evaluate_all(all_cands, source_vod=vod_path)
approved = report["_approved_full"]

if not approved:
    print("\n  Viral Quality Gate approved 0 clips — every candidate was slow "
          "walking / farming / generic gameplay with no clear payoff.")
    print(f"  See per-clip reasons in data/debug/viral_audit/ and "
          f"data/debug/viral_quality_report.json")
    sys.exit(1)

shortlisted = []
hints = {}
for i, a in enumerate(approved, 1):
    cand   = a["_cand"]
    trim   = a["recommended_trim"]
    start  = float(trim["start"])
    end    = float(trim["end"])
    payoff = float(trim["payoff_abs"])
    if end - start < 8.0:           # safety floor
        end = start + 8.0

    clip_name = "VOD_CANDIDATE_{:03d}_{}s_to_{}s.mp4".format(i, int(start), int(end))
    out_path  = os.path.join(SHORTLIST_DIR, clip_name)

    if os.path.exists(out_path) and os.path.getsize(out_path) > 50_000:
        print("  Already cut: " + clip_name)
    else:
        print("  Cutting {} [{}|{}|meme={}] ({:.0f}s-{:.0f}s payoff@{:.0f}s)".format(
            clip_name, a["story_type"], a["viral_readiness"],
            "Y" if a["meme_enabled"] else "n", start, end, payoff))
        if not _cut_vod_clip(vod_path, start, end, out_path):
            print("    -> ffmpeg FAILED, skipping")
            continue
        print("    -> {:.1f} MB".format(os.path.getsize(out_path) / 1024**2))
    shortlisted.append(out_path)

    # creative plan for the render stage (keyed by output filename)
    hints[clip_name] = {
        "payoff_offset_sec": round(max(0.5, payoff - start), 1),
        "mood_hint":         a["music_mood"],          # legacy field MusicDirector reads
        "music_mood":        a["music_mood"],
        "meme_enabled":      bool(a["meme_enabled"]),
        "meme_reason":       a["meme_reason"],
        "meme_vibe":         STORY_MEME_VIBE.get(a["story_type"], ["action"]),
        "story_type":        a["story_type"],
        "viral_readiness":   a["viral_readiness"],
        "voice_handling":    a["voice_handling"],
        "story_hint":        a["final_comment"],
        "combo_type":        cand.get("combo_type", "GENERIC_ACTION"),
        "qwen_classification": a.get("qwen_classification"),
    }

if not shortlisted:
    print("\n  No clips could be cut. Check VOD file and timestamps.")
    sys.exit(1)

with open(HINTS_PATH, "w") as f:
    json.dump(hints, f, indent=2)
print(f"\n  Creative hints (meme/music/voice per clip) -> {HINTS_PATH}")

print("\n  {} clip(s) shortlisted (gate-approved):".format(len(shortlisted)))
for s in shortlisted:
    sz = os.path.getsize(s) / 1024**2
    print("    {}  ({:.1f} MB)".format(os.path.basename(s), sz))


# ---- STEP 5: Creative render -----------------------------------------------
banner(5, "CREATIVE RENDER  (Qwen story + meme + BGM + title)")

from src.creative.creative_stage import run_creative_on_shortlisted

finals = run_creative_on_shortlisted(shortlisted)

print("\n" + "="*62)
print("  DONE!  {} final Short(s) ready:".format(len(finals)))
for f in finals:
    sz = os.path.getsize(f) / 1024**2
    print("    {}  ({:.1f} MB)".format(f, sz))