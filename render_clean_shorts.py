#!/usr/bin/env python3
"""
render_clean_shorts.py
======================
Re-renders shortlisted clips with a clean layout:
  - Crops out the streamer's OBS template (Pokeball/subscribe area)
  - Keeps only the game viewport
  - Blurred zoomed background fills full 1080x1920
  - Sharp game in upper portion
  - Punchy title at bottom
"""
import os, subprocess, sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))

CLIPS_DIR  = os.path.join("data", "creative", "shortlisted_clips")
FINAL_DIR  = os.path.join("data", "final_outputs")
os.makedirs(FINAL_DIR, exist_ok=True)

# Game viewport in 360x640 source: rows 60-395 (335px tall, full 360px wide)
CROP_X, CROP_Y, CROP_W, CROP_H = 0, 100, 360, 290

TITLES = {
    "VOD_CANDIDATE_001": "100 GOAL SECURED!!",
    "VOD_CANDIDATE_002": "ENEMY PUNISHED!!",
    "VOD_CANDIDATE_003": "NARROW VICTORY!!",
    "VOD_CANDIDATE_004": "OBJECTIVE CAPTURED!!",
}

clips = sorted(f for f in os.listdir(CLIPS_DIR)
               if f.startswith("VOD_CANDIDATE_00") and f.endswith(".mp4"))

if not clips:
    print("No VOD_CANDIDATE clips found in", CLIPS_DIR)
    sys.exit(1)

print(f"Rendering {len(clips)} clips with clean Short layout...\n")

for clip_file in clips:
    key   = clip_file[:17]
    title = TITLES.get(key, "POKEMON UNITE!")
    src   = os.path.join(CLIPS_DIR, clip_file)
    stem  = os.path.splitext(clip_file)[0]
    dst   = os.path.join(FINAL_DIR, f"{stem}_final.mp4")

    title_esc = title.replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")

    filt = (
        f"[0:v]crop={CROP_W}:{CROP_H}:{CROP_X}:{CROP_Y},split=2[gbg][gfg];"
        "[gbg]scale=1080:1920:force_original_aspect_ratio=increase,"
        "crop=1080:1920,boxblur=20:4,"
        "colorchannelmixer=rr=0.45:gg=0.45:bb=0.45[bg];"
        "[gfg]scale=1080:-2[fg];"
        "[bg][fg]overlay=0:0[wg];"
        f"[wg]drawtext=text='{title_esc}':"
        "fontsize=60:fontcolor=yellow:"
        "shadowcolor=black@0.95:shadowx=3:shadowy=3:"
        "x=(w-text_w)/2:y=h-130[out]"
    )

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", src,
        "-filter_complex", filt,
        "-map", "[out]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart", dst
    ]

    print(f"  {clip_file} -> {os.path.basename(dst)}")
    r = subprocess.run(cmd)
    if r.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 50000:
        sz = os.path.getsize(dst) / 1024**2
        print(f"    OK  {sz:.1f} MB  1080x1920")
    else:
        print(f"    FAILED")

print("\nDone! Check data\\final_outputs\\")
input("Press Enter to close...")
