#!/usr/bin/env python3
"""
run_this_vod.py
===============
Zero-interaction E2E pipeline for the Pokémon Unite VOD.

Steps:
  1. Download YouTube VOD via yt-dlp
  2. Extract GO->Time's Up matches (gameplay_extracter)
  3. Run LOCAL analysis (OCR + audio + motion + fusion) on each match
  4. Shortlist best candidate windows
  5. Render final Shorts (meme + BGM, ~13s each)

Run with:
    .venv\\Scripts\\activate
    python run_this_vod.py

Output:  data/final_outputs/
"""

import json, os, shutil, subprocess, sys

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


# ── STEP 1: Download ────────────────────────────────────────────────────────
banner(1, "DOWNLOAD VOD")

existing = list_vids(RAW_DIR)
vod_path = ""

# Check if already downloaded (same video ID in filename)
vid_id = VOD_URL.split("/")[-1].split("?")[0]  # eqkPHDx1gRA
for f in existing:
    if vid_id in f:
        vod_path = os.path.join(RAW_DIR, f)
        print(f"  Already downloaded: {f}")
        break

if not vod_path:
    print(f"  Downloading: {VOD_URL}")
    out_tmpl = os.path.join(RAW_DIR, "%(title)s.%(ext)s")
    r = subprocess.run([
        "yt-dlp", "-f", "bestvideo[height<=1080]+bestaudio/best",
        "--merge-output-format", "mp4",
        "-o", out_tmpl, VOD_URL
    ])
    if r.returncode != 0:
        print("  yt-dlp FAILED. Make sure yt-dlp is installed: pip install yt-dlp")
        sys.exit(1)
    # pick newest file
    new_vids = sorted(list_vids(RAW_DIR),
                      key=lambda f: os.path.getmtime(os.path.join(RAW_DIR, f)))
    if not new_vids:
        print("  Download succeeded but no file found.")
        sys.exit(1)
    vod_path = os.path.join(RAW_DIR, new_vids[-1])
    print(f"  Downloaded: {os.path.basename(vod_path)}")

print(f"  VOD: {vod_path}  ({os.path.getsize(vod_path)/1024**3:.2f} GB)")


# ── STEP 2: Extract matches ─────────────────────────────────────────────────
banner(2, "EXTRACT MATCHES  (GO -> Time's Up, lossless)")

matches = list_vids(GE_OUT)
if matches:
    print(f"  {len(matches)} match(es) already extracted — skipping re-scan.")
    print("  Delete gameplay_extracter/output/*.mp4 to force re-extraction.")
else:
    r = subprocess.run([sys.executable, "-m",
                        "gameplay_extracter.extract_matches", vod_path])
    if r.returncode != 0:
        print("  Extract FAILED. Check output above.")
        sys.exit(1)
    matches = list_vids(GE_OUT)
    print(f"  Extracted {len(matches)} match(es).")

if not matches:
    print("  No matches found — VOD may not contain detectable Unite gameplay.")
    sys.exit(1)

for m in matches:
    sz = os.path.getsize(os.path.join(GE_OUT, m)) / 1024**2
    print(f"    {m}  ({sz:.0f} MB)")


# ── STEP 3: Local OCR + audio + motion + fusion analysis ────────────────────
banner(3, "LOCAL ANALYSIS  (OCR + audio + motion + fusion)")

from src.preprocess.local_analyzer import run_full_analysis

all_candidates = []
for match_file in matches:
    match_path = os.path.join(GE_OUT, match_file)
    stem       = os.path.splitext(match_file)[0]
    out_dir    = os.path.join(GE_ANALYSIS, stem)
    os.makedirs(out_dir, exist_ok=True)

    cand_json = os.path.join(out_dir, "candidate_windows.json")
    if os.path.exists(cand_json):
        print(f"\n  {match_file}: analysis already done, loading cached JSON.")
        with open(cand_json) as f:
            cands = json.load(f)
    else:
        print(f"\n  Analysing: {match_file}")
        cand_path = run_full_analysis(match_path, out_dir)
        cands = []
        if cand_path and os.path.exists(cand_path):
            with open(cand_path) as f:
                cands = json.load(f)

    print(f"    -> {len(cands)} candidate windows")
    for c in sorted(cands, key=lambda x: x.get("importance_score", 0), reverse=True)[:3]:
        s, e = c.get("start_time", 0), c.get("end_time", 0)
        sc   = c.get("importance_score", 0)
        print(f"       t={int(s)//60:02d}:{int(s)%60:02d}  dur={e-s:.0f}s  "
              f"score={sc:.1f}  events={c.get('ocr_events', [])}")
    all_candidates.extend(cands)

if not all_candidates:
    print("\n  No candidates found in any match. Exiting.")
    sys.exit(1)

# Merge all candidates into data/inputs/candidate_windows.json
merged_path = os.path.join(INPUTS_DIR, "candidate_windows.json")
with open(merged_path, "w") as f:
    json.dump(all_candidates, f, indent=2)
print(f"\n  Total candidates: {len(all_candidates)} -> {merged_path}")

# Copy other signal JSONs from the first match analysed for fusion scoring
for json_name in ["ocr_structured_log.json", "audio_hype_log.json",
                  "motion_events_log.json", "player_impact_events.json"]:
    for match_file in matches:
        stem    = os.path.splitext(match_file)[0]
        src_p   = os.path.join(GE_ANALYSIS, stem, json_name)
        dst_p   = os.path.join(INPUTS_DIR, json_name)
        if os.path.exists(src_p) and not os.path.exists(dst_p):
            shutil.copy2(src_p, dst_p)
            break


# ── STEP 4: Shortlist via fusion ────────────────────────────────────────────
banner(4, "SHORTLIST CANDIDATES  (fusion scoring + HUD gate)")

from src.preprocess.colab_ingest import load_colab_signals
from src.preprocess.shorts_candidate_generator import shortlist_from_fused_candidates

signals = load_colab_signals(verbose=False)
if not signals.has_candidates:
    print("  No candidate_windows.json detected by colab_ingest.")
    print("  Check data/inputs/candidate_windows.json exists.")
    sys.exit(1)

shortlisted = shortlist_from_fused_candidates(vod_path)
if not shortlisted:
    print("\n  No clips passed the quality gate.")
    print("  Inspect data/debug/ for rejection reasons.")
    sys.exit(1)

print(f"\n  {len(shortlisted)} clip(s) shortlisted:")
for s in shortlisted:
    sz = os.path.getsize(s) / 1024**2
    print(f"    {os.path.basename(s)}  ({sz:.1f} MB)")


# ── STEP 5: Creative render ──────────────────────────────────────────────────
banner(5, "CREATIVE RENDER  (meme + BGM + title text)")

from src.creative.creative_stage import run_creative_on_shortlisted

finals = run_creative_on_shortlisted(shortlisted)

print(f"\n{'='*62}")
print(f"  DONE!  {len(finals)} final Short(s) ready:")
for f in finals:
    sz = os.path.getsize(f) / 1024**2
    print(f"    {f}  ({sz:.1f} MB)")
print(f"{'='*62}")
