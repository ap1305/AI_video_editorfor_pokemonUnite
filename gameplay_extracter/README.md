# gameplay_extracter

Standalone tool that extracts **only real Pokémon Unite matches** from a long
VOD — from the **GO** screen to **Time's Up** (or surrender end).

No quality compromise: every output is a **lossless stream-copy** (no re-encode).

---

## What it does

1. **Downloads** the video if you give it a YouTube URL (best quality via yt-dlp)
2. **Calibrates** the position of the in-game countdown timer on screen (36-frame scan)
3. **Scans** the full VOD 1 frame every 4 seconds — checking only the tiny timer ROI
4. **Detects** match start (GO) and end (Time's Up / surrender) via OCR countdown validation
5. **Exports** each validated match as a separate MP4 using FFmpeg stream-copy

---

## Quick start

```bat
cd path\to\viral_shorts_factory
.venv\Scripts\activate

:: YouTube URL
.venv\Scripts\python.exe gameplay_extracter\extract_matches.py https://www.youtube.com/watch?v=XXXXXXXXXXX

:: Local file
.venv\Scripts\python.exe gameplay_extracter\extract_matches.py "C:\Videos\my_vod.mp4"

:: Interactive (prompts you)
.venv\Scripts\python.exe gameplay_extracter\extract_matches.py
```

---

## Output

| Location | Content |
|---|---|
| `gameplay_extracter/output/` | One MP4 per match — lossless, full quality |
| `gameplay_extracter/debug/timeline_<vod>.json` | Full per-frame scan results |
| `gameplay_extracter/debug/rejected_<vod>.json` | Segments that failed validation and why |
| `gameplay_extracter/debug/<vod>_timer_roi_debug.jpg` | Screenshot with the calibrated timer box drawn |

---

## Dependencies

All dependencies are the same as the main pipeline — if you have the `.venv`
set up already everything is ready.

```bat
pip install opencv-python easyocr yt-dlp
:: ffmpeg must be on PATH
```

`easyocr` is strongly recommended for OCR accuracy. `pytesseract` works as a
fallback. If neither is installed, the tool falls back to structural-only
detection (usually still accurate for full-length matches).

---

## Environment variables (optional tuning)

| Variable | Default | Meaning |
|---|---|---|
| `GE_COARSE_STEP` | `4` | Seconds between coarse-scan samples |
| `GE_MIN_MATCH_SEC` | `300` | Minimum match length to accept (seconds) |
| `GE_MAX_MATCH_SEC` | `1200` | Maximum match length to accept (seconds) |
| `GE_EXIT_GAP_SEC` | `28` | HUD-absence gap that ends a match |
| `GE_NO_OCR` | `""` | Set to `1` to skip OCR, use structure-only detection |

Example — faster scan for testing:
```bat
set GE_COARSE_STEP=8
.venv\Scripts\python.exe gameplay_extracter\extract_matches.py my_vod.mp4
```

---

## How it detects matches

Unlike motion or audio peaks, the tool looks for the **in-game countdown
timer** — the only HUD element that is guaranteed to be present throughout
every real match and absent in lobbies, loading screens, and menus.

- The timer is found once per VOD by voting across 36 calibration frames
- Each scan frame evaluates only that tiny ROI — very fast even on 3-hour VODs
- OCR reads the MM:SS digits and checks they count **down** at ~1 second/second
- Any segment where the timer isn't counting down coherently is rejected

This is why it correctly ignores wild-Pokémon farming sections that happen
outside of real match boundaries — if there's no Unite HUD countdown, it's not
a match.
