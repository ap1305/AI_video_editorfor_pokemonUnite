#!/usr/bin/env python3
"""
rerender_local.py
=================
Re-renders shortlisted VOD clips through the full creative pipeline.

- If QWEN_BASE_URL + QWEN_API_KEY are set in .env  ->  uses Qwen AI pipeline
  (story analysis, meme director, title generation, contact sheet ranking)
- Otherwise falls back to local heuristic render (audio RMS, basic mood)

Run:
    .venv\Scripts\activate
    python rerender_local.py
"""

import os, sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

SHORTLIST_DIR = os.path.join("data", "creative", "shortlisted_clips")
FINAL_DIR     = os.path.join("data", "final_outputs")
VIDEO_EXTS    = (".mp4", ".mkv", ".webm", ".mov")

clips = sorted(
    f for f in os.listdir(SHORTLIST_DIR)
    if f.lower().endswith(VIDEO_EXTS) and f.upper().startswith("VOD_")
)

if not clips:
    print("No VOD_CANDIDATE clips found in", SHORTLIST_DIR)
    sys.exit(1)

print(f"Found {len(clips)} clips to re-render:\n")
for c in clips:
    sz = os.path.getsize(os.path.join(SHORTLIST_DIR, c)) / 1024**2
    print(f"  {c}  ({sz:.1f} MB)")

# Show which mode we'll use
qwen_url = os.getenv("QWEN_BASE_URL", "")
qwen_key = os.getenv("QWEN_API_KEY", "")
if qwen_url and qwen_key:
    print(f"\n[OK] Qwen detected: {qwen_url}")
    print("   Mode: FULL AI pipeline (story analyst + meme director + title)")
else:
    print("\n[!] No QWEN_BASE_URL in .env -- using local heuristic render.")
    print("   For best results: set QWEN_BASE_URL in .env and re-run.")

print()

# Remove stale final outputs
for f in os.listdir(FINAL_DIR):
    if f.upper().startswith("VOD_") and f.lower().endswith(".mp4"):
        os.remove(os.path.join(FINAL_DIR, f))
        print(f"  Removed old: {f}")

print()

# run_creative_on_shortlisted picks Qwen or local automatically
clip_paths = [os.path.join(SHORTLIST_DIR, c) for c in clips]

from src.creative.creative_stage import run_creative_on_shortlisted
finals = run_creative_on_shortlisted(clip_paths)

print(f"\n{'='*60}")
print(f"  DONE!  {len(finals)} renders complete:")
for f in finals:
    sz = os.path.getsize(f) / 1024**2 if os.path.exists(f) else 0
    print(f"    {f}  ({sz:.1f} MB)")
print(f"{'='*60}")
