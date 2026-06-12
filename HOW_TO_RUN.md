# HOW TO RUN — Pokémon Unite Shorts Pipeline (verified end-to-end)

Branch: `cowork_e2e_colab_qwen_shorts_pipeline`
Tested with: https://www.youtube.com/watch?v=UpWlPgbdtSQ
(3 final Shorts produced in `data/final_outputs/`)

## 0. One-time setup (Windows, with the repo's .venv)

```bat
cd C:\Users\ap130\OneDrive\Desktop\Desktop\Personal_Projects\viral_shorts_factory
.venv\Scripts\activate
pip install -r requirements.txt
ffmpeg -version    &:: must work; install ffmpeg + add to PATH if not
yt-dlp --version   &:: pip install yt-dlp if missing
```

You can always run the pipeline without activating, using:

```bat
.venv\Scripts\python.exe run_vod_pipeline.py
```

## 1. The standard flow (what was tested)

```bat
.venv\Scripts\python.exe run_vod_pipeline.py
```

Then in the menu:

1. **Option 1** — paste the YouTube URL. The VOD downloads to
   `data/raw_vods/` (skip if the file is already there; use option 2 then).
2. **Option 4** — read the Colab checklist. Upload the VOD to Drive, run
   the cells from `TORunOnColab.md` (OCR → audio → motion → impact →
   candidates → Qwen verify), download the JSON files.
3. **Option 5** — point it at your Downloads folder (or just press Enter
   if the JSONs are already in `data/inputs/`). It validates them and runs
   fusion scoring. You'll see the accepted/rejected windows with scores.
4. **Option 7** — select the VOD. Fused windows are HUD-verified and cut
   into `data/creative/shortlisted_clips/`. Say `y` to render right away,
   or
5. **Option 8** — render later: meme at the payoff moment + mood-matched
   background music → `data/final_outputs/`.
6. **Option 9** — list everything that was produced.

No Colab JSONs? Options 2/7 automatically fall back to the LOCAL path
(full match extraction first, then local motion/audio candidate
selection + the same HUD gates).

## 2. Where results land

| What | Where |
|---|---|
| Final Shorts | `data/final_outputs/*_final.mp4` |
| Approved cut clips | `data/creative/shortlisted_clips/` |
| Fusion accept/reject + reasons | `data/inputs/fused_candidates.json`, `data/debug/fusion_rejected.json` |
| HUD verifier verdicts | `data/debug/short_verifier_*.json` |
| Per-run log | `data/debug/pipeline_run_*.json` |

## 3. Optional speed knobs (env vars, all off by default)

Set these only on a slow machine — defaults give the best quality:

```bat
set VSF_FFMPEG_PRESET=ultrafast  &:: faster x264 (default veryfast)
set VSF_CUT_MODE=copy            &:: instant keyframe cuts instead of re-encode
set VSF_HUD_SAMPLES=3            &:: fewer HUD-check frames per window (default 8)
set VSF_RENDER_FPS=30            &:: cap final render fps (default = source)
set VSF_RENDER_SIZE=720x1280     &:: smaller canvas (default 1080x1920)
```

The timer-ROI calibration is cached per VOD in
`data/debug/timer_roi_cache.json`, so re-runs on the same file are much
faster automatically.

## 4. Quality notes from the live test

- Fusion accepted 6 of 20 Colab candidate windows; the local HUD gate then
  rejected 3 of those 6 as menu/scoreboard footage (reasons logged) —
  exactly the double safety net working.
- The test render in the sandbox used the speed knobs above; on your PC
  run WITHOUT them for full 1080×1920/60fps quality, and delete
  `data/final_outputs/*_final.mp4` first so they re-render.
- Memes/music improve as you add tagged assets:
  `assets/memes/approved/local_meme_catalog.json` (more tags = better vibe
  matching) and `assets/audio/bgm/<hype|funny|sad|tense|neutral>/`.

Full details: `docs/full_pipeline_steps.md`, `docs/pipeline_outputs.md`,
`TORunOnColab.md`.
