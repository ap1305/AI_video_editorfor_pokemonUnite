# Pipeline Outputs — Folders & Files Reference

Every folder and file the pipeline reads or writes.

## Folder map

```text
data/
├── raw_vods/                  source videos (downloaded or copied)
├── gameplay_segments/         extracted full matches (LOCAL path only)
├── inputs/                    Colab JSONs + intermediate pipeline JSONs
├── creative/
│   └── shortlisted_clips/     ONLY approved, HUD-verified short candidates
├── final_outputs/             final rendered Shorts/Reels (the deliverable)
└── debug/                     timelines, rejection logs, ROI screenshots
```

## data/raw_vods/

| File | Producer |
|---|---|
| `<title>_<youtube_id>.mp4` | menu option 1 (yt-dlp download) |
| any `.mp4/.mkv/.webm/.mov` | menu option 3 (bulk copy) or manual placement |

## data/gameplay_segments/  (LOCAL selection path)

| File | Meaning |
|---|---|
| `<vod>_match_NN_<start>s_to_<end>s.mp4` | one complete validated match (GO → Time's Up), lobby/menu/loading removed |

## data/inputs/

**From Colab** (see `TORunOnColab.md`):

| File | Content |
|---|---|
| `candidate_windows.json` | scored action windows: `window_id`, `start_time`, `end_time`, `importance_score`, `motion_density`, `audio_density` |
| `candidate_windows_enriched_debug.json` | windows + impact enrichment (`combo_type`, `player_impact_score`, `payoff_ts`, `story_hint`, `ocr_events`) |
| `verified_candidate_windows*.json` | windows + Qwen verdicts: `classification`, `approved`, `reason` |
| `player_impact_events.json` | KO/score/objective combos: `timestamp`, `combo_type`, `payoff_ts`, `player_impact_score`, `story_hint`, `death_signal` |
| `motion_events_log.json` | `VISUAL_CHAOS_SPIKE` events (top-10% motion seconds) |
| `audio_hype_log.json` | `AUDIO_HYPE_SPIKE` events (top-10% loudest seconds) |
| `ocr_structured_log.json` | structured OCR events: KO, 50/100 GOAL, objectives, deaths |

**Produced locally:**

| File | Producer | Content |
|---|---|---|
| `fused_candidates.json` | fusion scorer | accepted windows with `fused_score`, full `signal_breakdown`, `payoff_ts`, `mood_hint`, `meme_vibe`, `story_hint` |
| `shortlist_creative_hints.json` | fusion cutter | per-clip creative hints (payoff offset inside the clip, mood, vibe) consumed by the render stage |
| `short_candidates_<match>.json` | local candidate generator | scored windows per extracted match (LOCAL path) |

## data/creative/shortlisted_clips/

| File | Meaning |
|---|---|
| `<window_id>_<start>s_to_<end>s.mp4` | an APPROVED short candidate — passed fusion (or local action gate) **and** the HUD gameplay gate. Nothing rough or unverified ever lands here. |

## data/final_outputs/

| File | Meaning |
|---|---|
| `<clip_id>_final.mp4` | final polished Short: 9:16 1080×1920, meme overlay at the payoff, mood-matched BGM ducked under game audio, H.264+AAC |

## data/debug/

| File | Producer | Content |
|---|---|---|
| `pipeline_run_<timestamp>.json` | runner | per-stage status of one full run |
| `fusion_rejected.json` | fusion scorer | every rejected window with its explicit reason and signal breakdown |
| `short_verifier_<name>.json` | verifier/cutter | approved + rejected windows with reasons (action/HUD/duration gates) |
| `match_extractor_timeline_<vod>.json` | match extractor | full presence/timer timeline of the VOD scan |
| `match_extractor_rejected_<vod>.json` | match extractor | segments rejected as not-real-matches and why |
| `*_timer_roi_debug.jpg`, `*_viewport_debug.jpg` | match extractor | screenshots of the calibrated timer/viewport regions |
| `creative_stage_results.json` | creative stage | per-clip render result or exact error |
| `final_output_validation.json` | creative stage | ffprobe validation of every final Short |

## Related (not in data/)

| Path | Content |
|---|---|
| `assets/memes/approved/local_meme_catalog.json` | meme catalog with `tags` used for vibe matching |
| `assets/audio/bgm/<mood>/` | background music pools: `hype/ funny/ sad/ tense/ neutral/` |
| `data/creative/render_plans/<clip_id>_local_plan.json` | story + music + meme plan used for each render |
