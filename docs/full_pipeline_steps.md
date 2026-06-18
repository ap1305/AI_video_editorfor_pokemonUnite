# Full Pipeline Steps — YouTube ➜ Pokémon Unite Shorts

End-to-end guide for the pipeline on branch `cowork_e2e_colab_qwen_shorts_pipeline`.

```text
YouTube/Twitch VOD or local video
  → data/raw_vods/                          (input acquisition)
  → Colab analysis (optional, recommended)  (Qwen + OCR + audio + motion)
  → JSON ingestion into data/inputs/
  → FUSION candidate selection              (motion + audio + OCR + player
    OR local match extraction                impact + Qwen verdicts)
  → data/creative/shortlisted_clips/        (only verified, approved cuts)
  → meme overlay + background music render
  → data/final_outputs/                     (polished vertical Shorts)
```

## 1. Branch setup

```bash
git clone https://github.com/ap1305/AI_video_editorfor_pokemonUnite.git
cd AI_video_editorfor_pokemonUnite
git checkout cowork_e2e_colab_qwen_shorts_pipeline
```

## 2. Dependency installation

System tools (must be on PATH):

```bash
ffmpeg -version     # required for all cutting/rendering
yt-dlp --version    # required for URL downloads (pip install yt-dlp)
```

Python packages:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on Linux/Mac)
pip install -r requirements.txt
```

Optional `.env` keys (only needed for the FULL API creative mode):

```text
QWEN_API_KEY=...        # enables StoryAnalyst/MemeDirector via Qwen API
QWEN_PACING_URL=...     # OpenAI-compatible base URL (default: DashScope)
```

Without API keys everything still works in free LOCAL mode.

## 3. YouTube URL workflow

```bash
python run_vod_pipeline.py
# → option 1, paste the URL
```

The VOD is downloaded into `data/raw_vods/` via yt-dlp, then the full
pipeline runs automatically (selection path chosen as described in step 7).

## 4. Local video workflow

Place files in `data/raw_vods/` yourself, or use option **3** to bulk-copy
every video from any folder (e.g. your OBS recordings). Then run option
**2** and select the VOD.

## 5. Colab workflow (heavy analysis + Qwen)

See `TORunOnColab.md` for the cell-by-cell guide. Summary:

1. Upload the VOD to Google Drive.
2. Run the Colab cells: OCR → audio hype → motion chaos → player impact →
   candidate windows → Qwen-VL verification.
3. Download the produced JSON files.

Menu option **4** prints this checklist plus the current local signal status.

## 6. JSON ingestion

Menu option **5**: point it at the folder containing the downloaded JSONs
(or just press Enter if you already placed them in `data/inputs/`). The
ingester validates each file, copies it to `data/inputs/`, prints a signal
availability report, and runs fusion scoring.

## 7. Match/gameplay extraction & candidate selection

Two paths, chosen automatically:

**FUSION PATH** (Colab JSONs present in `data/inputs/`):
`src/preprocess/fusion_scorer.py` scores every candidate window with

```text
fused_score = 0.22·motion + 0.20·audio + 0.18·ocr_bonus
            + 0.22·player_impact + 0.18·qwen_bonus      (scaled to 0–100)
```

Hard vetoes (no score can override):
- Qwen classified the window as `lobby_or_menu` / `loading` /
  `result_screen` / `dead_air`
- Qwen set `approved: false`
- window has **only** motion/audio peaks with no OCR/impact/Qwen
  corroboration (lobby animations and Discord noise die here)

Accepted windows are HUD-verified locally (the Unite timer must actually be
on screen) and cut frame-accurately into `data/creative/shortlisted_clips/`.

**LOCAL PATH** (no Colab JSONs):
`src/preprocess/match_extractor.py` first extracts complete matches
(GO → Time's Up) into `data/gameplay_segments/`, dropping all lobby/menu/
loading/waiting footage. `src/preprocess/shorts_candidate_generator.py`
then finds action windows inside those matches (motion+audio peaks +
endgame climax) and gates them (action gate, HUD gate, duration gate).

The whole VOD is never treated as one match, and no clip reaches
`shortlisted_clips/` unverified.

## 8. Qwen verification & creative planning

- **Selection stage**: Qwen verdicts (`classification`, `approved`,
  `reason`) come from Colab and act as score + veto in fusion. Qwen is never
  run on every frame — only on candidate windows.
- **Creative stage**: each fused candidate carries creative hints —
  `payoff_ts` (exact KO/score moment), `mood_hint`
  (hype/funny/sad/tense/neutral), `meme_vibe` keywords, and a `story_hint`.
  With `QWEN_API_KEY` set, the full StoryAnalyst → MemeDirector →
  ContactSheetRanker → CreativeValidator → CreativeRenderer chain runs
  instead, with automatic local fallback on any failure.

## 9. OCR usage

Full-frame OCR runs **only on Colab** (GPU easyocr). Locally, OCR-derived
information arrives pre-digested via `ocr_structured_log.json` and
`player_impact_events.json`. The local HUD gate samples a handful of frames
per window in a calibrated timer region — never full-frame OCR over hours
of video.

## 10. Motion/audio fusion usage

Motion finds teamfights/escapes/objective fights; audio finds KO stingers,
announcer hype and streamer reactions. Both are **supporting** signals:
a window is only approved when corroborated by OCR events, player impact,
or a positive Qwen verdict (see hard vetoes above).

## 11. Meme & background music rendering

Menu option **8** (or automatically in options 1/2):

- **Meme**: picked from `assets/memes/approved/local_meme_catalog.json` by
  tag-overlap with the clip's `meme_vibe` (never random; if only off-vibe
  memes exist for a hype/tense moment, the overlay is skipped rather than
  mismatched). Overlaid for ~2.5 s exactly at the payoff moment.
- **Music**: `MusicDirector` selects a track from
  `assets/audio/bgm/<mood>/` matching the clip mood
  (hype/funny/sad/tense/neutral), ducked under game audio.
- **Layout**: 9:16 1080×1920; landscape sources get a blurred background,
  vertical sources are padded. H.264 + AAC, faststart.

## 12. Final output location

Polished Shorts land in `data/final_outputs/`. Every output is validated
with ffprobe (video+audio streams, sane duration); the report goes to
`data/debug/final_output_validation.json`.

## 13. Troubleshooting

| Symptom | Fix |
|---|---|
| `yt-dlp` not found | `pip install yt-dlp` |
| `ffmpeg` not found | install ffmpeg and add to PATH |
| "No validated full matches" | check `data/debug/match_extractor_timeline_*.json` and the rejected log; the timer ROI debug JPGs in `data/debug/` show what was scanned |
| "No fused candidates" | confirm JSONs are in `data/inputs/` (menu option 4 shows status); check `data/debug/fusion_rejected.json` for per-window reasons |
| Fusion skips every window: "ends past VOD duration" | the Colab JSONs were generated from a different VOD than the one selected |
| No meme on the final Short | catalog had no vibe-matching asset (intentional) — add tagged memes to `assets/memes/approved/local_meme_catalog.json` |
| No background music | add tracks under `assets/audio/bgm/<mood>/` |
| Renders fail | see `data/debug/creative_stage_results.json` for the exact ffmpeg error |
