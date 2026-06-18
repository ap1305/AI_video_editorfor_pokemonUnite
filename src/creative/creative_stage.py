"""
Creative Stage (Stages 6, 7 & 8 of the pipeline).

Takes APPROVED clips from data/creative/shortlisted_clips/ and produces the
final rendered Shorts in data/final_outputs/.

Two modes, picked automatically:

  FULL mode  (QWEN_API_KEY set in .env)
      Delegates to the existing creative pipeline
      (run_creative_pipeline.run_single_clip): StoryAnalyst -> MusicDirector
      -> MemeDirector -> MemeFetcher -> ContactSheetRanker ->
      CreativeValidator -> CreativeRenderer. The finished render is then
      copied into data/final_outputs/.

  LOCAL mode (no API keys - free, offline)
      A heuristic but honest version of the same idea:
        - payoff detection : loudest audio second of the clip (KO stinger /
                             objective steal / announcer) = the moment
        - music            : reuses the existing local MusicDirector
                             (assets/audio/bgm/<mood>/), mood inferred from
                             the clip's audio energy profile
        - meme             : picked from assets/memes/approved/
                             local_meme_catalog.json if the asset exists
                             locally; overlaid for ~2.5s right at the payoff
        - render           : 9:16 1080x1920 (vertical sources are padded,
                             landscape sources get a blurred background),
                             BGM ducked under game audio, H.264 + AAC

Stage 8 then validates every final output with ffprobe (video stream,
audio stream, sane duration) and writes a validation report to data/debug/.
Nothing fails silently: every clip gets a success or an explained failure.
"""

import os
import re
import json
import subprocess
import numpy as np
from typing import Dict, List, Optional

FINAL_DIR = os.path.join("data", "final_outputs")
DEBUG_DIR = os.path.join("data", "debug")
SHORTLIST_DIR = os.path.join("data", "creative", "shortlisted_clips")
MEME_CATALOG = os.path.join("assets", "memes", "approved", "local_meme_catalog.json")

VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov")


# ---------------------------------------------------------------------------
# probing helpers
# ---------------------------------------------------------------------------

def _probe(path: str) -> Dict:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration:stream=codec_type,width,height",
             "-of", "json", path],
            capture_output=True, text=True, timeout=30)
        data = json.loads(out.stdout)
        info = {"duration": float(data.get("format", {}).get("duration", 0.0)),
                "has_video": False, "has_audio": False, "width": 0, "height": 0}
        for s in data.get("streams", []):
            if s.get("codec_type") == "video" and not info["has_video"]:
                info.update(has_video=True,
                            width=int(s.get("width", 0)), height=int(s.get("height", 0)))
            if s.get("codec_type") == "audio":
                info["has_audio"] = True
        return info
    except Exception:
        return {"duration": 0.0, "has_video": False, "has_audio": False,
                "width": 0, "height": 0}


def _audio_stream_count(path: str) -> int:
    """Number of audio streams (>=2 usually means a separate voice/mic track)."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a",
             "-show_entries", "stream=index", "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=30)
        return len([l for l in out.stdout.splitlines() if l.strip()])
    except Exception:
        return 1


def _audio_rms_per_sec(path: str, duration: int) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vn",
           "-f", "s16le", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, timeout=300).stdout
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    except Exception:
        return np.zeros(max(1, duration))
    sr, need = 16000, max(1, duration) * 16000
    data = np.pad(data, (0, max(0, need - len(data))))[:need]
    return np.sqrt(np.mean(data.reshape(max(1, duration), sr) ** 2, axis=1))


# ---------------------------------------------------------------------------
# Fusion creative hints (written by shortlist_from_fused_candidates)
# ---------------------------------------------------------------------------

HINTS_PATH = os.path.join("data", "inputs", "shortlist_creative_hints.json")

# mood -> outcome phrasing that MusicDirector._get_mood maps back to the mood
_MOOD_OUTCOME = {
    "hype": "player kos enemy in an exciting clutch fight and scores",
    "tense": "tense final fight at the objective, close combat",
    "funny": "funny fail - the play backfires in a panic mistake",
    "sad": "player is knocked out, defeated by the enemy team",
    "neutral": "steady high-action combat",
}


def _load_creative_hint(clip_path: str) -> Optional[Dict]:
    """Per-clip fusion hint (payoff timing, mood, meme vibe, story)."""
    if not os.path.exists(HINTS_PATH):
        return None
    try:
        with open(HINTS_PATH) as f:
            hints = json.load(f)
        return hints.get(os.path.basename(clip_path))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# LOCAL creative pass
# ---------------------------------------------------------------------------

def _build_local_story(clip_id: str, clip_path: str, info: Dict,
                       hint: Optional[Dict] = None) -> Dict:
    """
    Story contract for the creative modules.

    With a fusion hint (Colab path): payoff timestamp, mood and story come
    from the fused motion/audio/OCR/impact/Qwen signals - the meme lands on
    the actual KO/score moment and the music matches the scene's vibe.

    Without a hint (pure local path): payoff = loudest second; mood from
    the clip's audio energy profile.
    """
    duration = max(1, int(info["duration"]))

    if hint:
        payoff = min(float(info["duration"]) - 1.0,
                     max(0.5, float(hint.get("payoff_offset_sec", duration * 0.6))))
        mood = str(hint.get("mood_hint", "neutral")).lower()
        outcome = _MOOD_OUTCOME.get(mood, _MOOD_OUTCOME["neutral"])
        scene = hint.get("story_hint") or "Pokemon Unite gameplay highlight"
        return {
            "schema_version": "1.0",
            "clip_id": clip_id,
            "timeline_basis": "PACED_CLIP",
            "clip_duration": float(info["duration"]),
            "scene_description": f"{scene} (fusion: {hint.get('combo_type', 'n/a')}, "
                                 f"score {hint.get('fused_score', '?')})",
            "viewer_expectation": "an action moment",
            "actual_outcome": outcome,
            "comedy_mechanism": "fail_backfire" if mood == "funny" else "none",
            "payoff_timestamp": float(payoff),
            "reaction_window": {"start": float(payoff),
                                "end": float(min(info["duration"], payoff + 2.5))},
            "protected_windows": [],
            "confidence": 0.9,
            "mood_hint": mood,
            "meme_vibe": hint.get("meme_vibe", []),
        }

    rms = _audio_rms_per_sec(clip_path, duration)
    if len(rms) > 4:
        inner = rms[1:-1]
        payoff = 1 + int(np.argmax(inner))
        z = (inner.max() - inner.mean()) / (inner.std() + 1e-6)
    else:
        payoff, z = duration // 2, 0.0

    if z >= 2.0:
        outcome = "player kos enemy in an exciting clutch fight"   # -> hype
    elif z >= 1.2:
        outcome = "tense final fight at the objective"             # -> tense
    else:
        outcome = "steady high-action combat"                      # -> neutral

    return {
        "schema_version": "1.0",
        "clip_id": clip_id,
        "timeline_basis": "PACED_CLIP",
        "clip_duration": float(info["duration"]),
        "scene_description": "Pokemon Unite gameplay highlight (local heuristic analysis).",
        "viewer_expectation": "an action moment",
        "actual_outcome": outcome,
        "comedy_mechanism": "none",
        "payoff_timestamp": float(payoff),
        "reaction_window": {"start": float(payoff),
                            "end": float(min(info["duration"], payoff + 2.5))},
        "protected_windows": [],
        "confidence": 0.7,
    }


def _pick_local_meme(story: Dict) -> Optional[str]:
    """
    Pick a locally available meme asset from the approved catalog.

    Memes are NOT random: catalog entries are ranked by how well their tags
    match the clip's vibe keywords (from fusion: 'clutch', 'fail', 'hype',
    'panic', ...) plus the story mood. The best-matching playable asset wins.
    """
    if not os.path.exists(MEME_CATALOG):
        return None
    try:
        with open(MEME_CATALOG) as f:
            catalog = json.load(f)
    except Exception:
        return None
    if not isinstance(catalog, list):
        return None

    vibe = [str(v).lower() for v in story.get("meme_vibe", [])]
    mood = str(story.get("mood_hint", "")).lower()
    wanted = set(vibe + ([mood] if mood else []))

    scored = []
    for entry in catalog:
        p = entry.get("file_path", "")
        if not (p and os.path.exists(p) and _probe(p)["has_video"]):
            continue
        tags = {str(t).lower() for t in entry.get("tags", [])}
        overlap = len(tags & wanted)
        scored.append((overlap, entry.get("asset_id", ""), p))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    best_overlap, asset_id, path = scored[0]
    print(f"   🎭 [Meme] Picked '{asset_id}' (tag overlap {best_overlap} "
          f"with vibe {sorted(wanted) or ['any']})")
    return path


def _local_render(clip_id: str, clip_path: str) -> Dict:
    """
    Render one viral-quality Short locally with ffmpeg.

    Layout (9:16 canvas 1080x1920):
      +---------------------------------+
      | [PUNCHY TITLE TEXT - top bar]   |  ~12% height
      +---------------------------------+
      |                                 |
      |       GAMEPLAY (16:9 src        |  ~45% height
      |       blurred bg or padded)     |
      |                                 |
      +---------------------------------+
      | [MEME bottom-right corner]      |  ~43% height
      +---------------------------------+

    Meme triggers at exact payoff moment (KO / score / clutch).
    BGM at 0.45 gain, game audio ducked to 0.65 for punchy feel.
    Safety-trims to 45s centred on payoff if input clip is longer.
    """
    from src.creative.music_director import MusicDirector

    info = _probe(clip_path)
    if not info["has_video"] or info["duration"] <= 1:
        return {"success": False, "error": "input clip unreadable"}

    hint = _load_creative_hint(clip_path)
    if hint:
        print(f"   [Creative] Fusion hints -> mood={hint.get('mood_hint')}, "
              f"payoff@{hint.get('payoff_offset_sec')}s, vibe={hint.get('meme_vibe')}")
    story = _build_local_story(clip_id, clip_path, info, hint=hint)
    payoff = story["payoff_timestamp"]

    # --- safety trim: target ~13s centred on payoff (viral Shorts length) --
    SHORTS_MAX_DUR = 13.0
    raw_dur = info["duration"]
    if raw_dur > SHORTS_MAX_DUR:
        pre        = min(payoff, SHORTS_MAX_DUR * 0.40)   # 40% pre-payoff
        trim_start = max(0.0, payoff - pre)
        trim_end   = min(raw_dur, trim_start + SHORTS_MAX_DUR)
        trim_start = max(0.0, trim_end - SHORTS_MAX_DUR)  # re-anchor if clipped
        clip_dur   = trim_end - trim_start
        payoff_in  = payoff - trim_start
    else:
        trim_start = 0.0
        clip_dur   = raw_dur
        payoff_in  = payoff

    # meme window: start 0.3s before payoff, run 4.5s total
    meme_start = max(0.0,     payoff_in - 0.3)
    meme_end   = min(clip_dur, meme_start + 4.5)

    # --- music & meme --------------------------------------------------
    try:
        music_plan = MusicDirector().generate_plan(story)
    except Exception as e:
        music_plan = {"enabled": False, "music_path": None,
                      "skip_reason": f"MusicDirector crashed: {e}"}
    music_path = music_plan.get("music_path") if music_plan.get("enabled") else None

    # Meme is NOT decorative: the Viral Quality Gate only enables it when there
    # is a real emotional trigger (funny fail, panic escape, clutch, steal,
    # teamfight chaos...). Without a hint we keep the old "always try" behaviour.
    meme_allowed = bool(hint.get("meme_enabled", True)) if hint else True
    meme_reason  = hint.get("meme_reason", "") if hint else ""
    meme_path    = _pick_local_meme(story) if meme_allowed else None
    if not meme_allowed:
        print(f"   🎭 [Meme] Suppressed — {meme_reason or 'no emotional trigger'}")

    os.makedirs(FINAL_DIR, exist_ok=True)
    out_path = os.path.join(FINAL_DIR, f"{clip_id}_final.mp4")

    # --- canvas & layout -----------------------------------------------
    W, H = 1080, 1920
    size_env = os.getenv("VSF_RENDER_SIZE", "")
    if re.match(r"^\d{3,4}x\d{3,4}$", size_env):
        W, H = (int(v) for v in size_env.split("x"))

    # Estimate gameplay zone based on source aspect ratio
    src_w, src_h = info.get("width", 1920), info.get("height", 1080)
    vertical_src = src_h >= src_w
    if vertical_src:
        # source fills width, padded top/bottom
        scale_f = W / max(src_w, 1)
        fg_h    = int(src_h * scale_f)
        gp_top  = max(0, (H - fg_h) // 2)
        gp_bot  = min(H, gp_top + fg_h)
    else:
        # landscape source: blurred bg full canvas, fg centred
        scale_f = W / max(src_w, 1)
        fg_h    = int(src_h * scale_f)
        gp_top  = max(0, (H - fg_h) // 2)
        gp_bot  = min(H, gp_top + fg_h)

    lower_bar_h = max(80, H - gp_bot)   # px available below gameplay
    title_area  = max(40, gp_top)        # px available above gameplay

    # --- punchy title text (ASCII-safe, no emoji) ----------------------
    MOOD_TITLE = {
        "hype":    "INSANE PLAY!!",
        "tense":   "SO CLOSE!!",
        "funny":   "WAIT WHAT??",
        "sad":     "OH NO...",
        "neutral": "POKEMON UNITE!",
    }
    mood        = str(story.get("mood_hint", "neutral")).lower()
    title_raw   = MOOD_TITLE.get(mood, "POKEMON UNITE!")
    # ffmpeg drawtext escaping: backslash, single-quote, colon
    title_safe  = (title_raw.replace("\\", "\\\\")
                            .replace("'",  "\\'")
                            .replace(":",  "\\:"))
    title_fs    = max(52, min(100, W // 11))
    title_y     = max(8,  (title_area - title_fs) // 2)
    title_dur   = min(clip_dur, 5.0)

    # --- ffmpeg inputs -------------------------------------------------
    seek_args = ["-ss", f"{trim_start:.2f}"] if trim_start > 0.1 else []
    inputs    = seek_args + ["-i", clip_path]

    # --- filter_complex ------------------------------------------------
    if vertical_src:
        base = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,"
                f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black[base]")
    else:
        base = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,"
                f"crop={W}:{H},boxblur=24:4[bg];"
                f"[0:v]scale={W}:-2[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2[base]")

    filters = [base]
    vmap    = "[base]"

    # title text burned into top bar
    title_f = (
        f"{vmap}drawtext="
        f"text='{title_safe}':"
        f"fontsize={title_fs}:"
        f"fontcolor=white:"
        f"shadowcolor=black@0.95:shadowx=4:shadowy=4:"
        f"x=(w-text_w)/2:y={title_y}:"
        f"enable='between(t,0,{title_dur:.1f})'[titled]"
    )
    filters.append(title_f)
    vmap = "[titled]"

    next_in = 1

    # meme: bottom-right corner, 42% canvas width, fires at payoff
    if meme_path:
        meme_w   = int(W * 0.42)          # 454px wide
        meme_pad = int(lower_bar_h * 0.9) # fit inside lower bar
        corner_x = f"W-w-{int(W * 0.02)}"          # 2% margin from right
        corner_y = f"H-h-{int(lower_bar_h * 0.05)}" # 5% margin from bottom

        inputs += ["-i", meme_path]
        filters.append(
            # scale meme, remove green screen, pad with transparency, time-shift
            f"[{next_in}:v]"
            f"scale={meme_w}:{meme_pad}:force_original_aspect_ratio=decrease,"
            f"colorkey=0x00FF00:0.35:0.15,"
            f"pad={meme_w}:{meme_pad}:(ow-iw)/2:(oh-ih)/2:color=black@0.0,"
            f"setpts=PTS-STARTPTS+{meme_start:.2f}/TB[meme_s];"
            # overlay with alpha compositing (format=auto handles rgba->yuv420p)
            f"{vmap}[meme_s]overlay={corner_x}:{corner_y}:format=auto:"
            f"enable='between(t,{meme_start:.2f},{meme_end:.2f})'[withmeme]"
        )
        vmap    = "[withmeme]"
        next_in += 1

    # --- audio: GAME audio stays the star; BGM is a bed UNDER it ----------
    #
    # Hard rule (spec): music must NOT overpower KO/score/Unite-move/announcer
    # SFX. We achieve that with sidechain ducking — the BGM is compressed by the
    # game audio itself, so every KO sting / goal jingle / announcer line punches
    # the music down automatically, then it swells back in the quiet beats.
    #
    # Player/Discord voice handling (mode from the gate's per-clip hint):
    #   keep_original                 game audio untouched, BGM low bed
    #   reduce_voice                  game audio kept; voice can't be cleanly
    #                                 isolated in a single mixed track, so we
    #                                 lean on the BGM bed + ducking (logged
    #                                 'partial')
    #   remove_voice_if_separate_track  if a 2nd audio stream (mic/Discord) is
    #                                 present, map ONLY the game stream and drop
    #                                 the voice track entirely (logged 'clean')
    #   bgm_over_game_low             the ONE mode where BGM leads and game sits
    #                                 low (use sparingly)
    voice_mode  = (hint.get("voice_handling") if hint else None) or \
                  os.getenv("VSF_AUDIO_MODE", "reduce_voice")
    n_audio     = _audio_stream_count(clip_path)
    has_voice_track = n_audio >= 2

    # choose the game source stream + describe what we did to the voice
    if voice_mode == "remove_voice_if_separate_track" and has_voice_track:
        game_in, voice_result = "[0:a:0]", "clean (dropped separate voice track)"
    elif voice_mode == "remove_voice_if_separate_track":
        game_in, voice_result = "[0:a]", "partial (voice mixed with game audio — kept)"
    elif voice_mode == "reduce_voice":
        game_in = "[0:a:0]" if has_voice_track else "[0:a]"
        voice_result = ("clean (used game stream, dropped mic track)" if has_voice_track
                        else "partial (single mixed track — voice reduced via BGM bed)")
    elif voice_mode == "keep_original":
        game_in, voice_result = "[0:a]", "kept original mix"
    else:  # bgm_over_game_low
        game_in, voice_result = "[0:a]", "game audio lowered under BGM"

    if voice_mode == "bgm_over_game_low":
        game_gain, bgm_gain = 0.45, 0.55
    else:
        game_gain, bgm_gain = 1.0, 0.32   # game stays dominant, BGM is a bed

    if music_path:
        inputs += ["-stream_loop", "-1", "-i", music_path]
        # pin both sidechain inputs to one format (sidechaincompress refuses to
        # negotiate mismatched rates/layouts on some ffmpeg builds)
        afmt = "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo"
        filters.append(
            f"{game_in}volume={game_gain},{afmt}[ga];"
            f"[ga]asplit=2[gamix][gakey];"
            f"[{next_in}:a]volume={bgm_gain},{afmt}[bgmv];"
            # duck BGM whenever the game audio is loud (KO/score/announcer)
            f"[bgmv][gakey]sidechaincompress=threshold=0.04:ratio=8:"
            f"attack=15:release=350[bgmduck];"
            # amix self-normalizes /N on this ffmpeg (no normalize= option), so
            # restore the relative levels with volume=2.0; alimiter guards clips.
            f"[gamix][bgmduck]amix=inputs=2:duration=first:dropout_transition=2,"
            f"volume=2.0,alimiter=limit=0.95[aout]"
        )
        amap = "[aout]"
    else:
        # no music: still honour voice handling (drop separate mic track if asked)
        amap = game_in.strip("[]") if game_in != "[0:a]" else "0:a?"

    print(f"   🔊 [Audio] mode={voice_mode}  voice={voice_result}  "
          f"game={game_gain}  bgm={bgm_gain if music_path else 'none'}")

    render_fps = os.getenv("VSF_RENDER_FPS", "")
    fps_args   = ["-r", render_fps] if render_fps.isdigit() else []

    cmd = (
        ["ffmpeg", "-y", "-v", "error"] + inputs +
        ["-filter_complex", ";".join(filters),
         "-map", vmap, "-map", amap] + fps_args +
        ["-t",      f"{clip_dur:.2f}",
         "-c:v",    "libx264",
         "-preset", os.getenv("VSF_FFMPEG_PRESET", "veryfast"),
         "-crf",    "20",
         "-pix_fmt","yuv420p",
         "-c:a",    "aac", "-b:a", "192k",
         "-movflags", "+faststart",
         out_path]
    )

    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        err = r.stderr[-800:] if r.stderr else "no stderr"
        return {"success": False, "error": f"ffmpeg render failed: {err}"}

    plan_path = os.path.join("data", "creative", "render_plans",
                             f"{clip_id}_local_plan.json")
    os.makedirs(os.path.dirname(plan_path), exist_ok=True)
    with open(plan_path, "w") as pf:
        json.dump({"mode": "local", "story": story, "music": music_plan,
                   "meme_asset": meme_path, "meme_enabled": meme_allowed,
                   "meme_reason": meme_reason, "output": out_path,
                   "trim_start": trim_start, "clip_dur": clip_dur,
                   "payoff_in": payoff_in, "meme_window": [meme_start, meme_end],
                   "audio": {"voice_mode": voice_mode, "voice_result": voice_result,
                             "game_gain": game_gain,
                             "bgm_gain": bgm_gain if music_path else None,
                             "separate_voice_track": has_voice_track}},
                  pf, indent=2)

    return {"success": True, "final_output": out_path, "mode": "local",
            "music": bool(music_path), "meme": bool(meme_path),
            "voice_mode": voice_mode, "voice_result": voice_result,
            "trim_start": trim_start, "clip_dur": clip_dur}

# ---------------------------------------------------------------------------
# FULL (API) creative pass
# ---------------------------------------------------------------------------

def _upscale_to_1080p(src: str, dst: str) -> bool:
    """Upscale src to 1080x1920 (9:16) with lanczos — pad if needed."""
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", src,
        "-vf", "scale=1080:1920:force_original_aspect_ratio=decrease,"
               "pad=1080:1920:(ow-iw)/2:(oh-ih)/2:color=black",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        "-movflags", "+faststart", dst
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 50000


def _api_render(clip_id: str, clip_path: str) -> Dict:
    """Delegate to the existing Qwen-powered creative pipeline, then upscale
    the finished render to 1080x1920 in data/final_outputs/."""
    import shutil
    from run_creative_pipeline import run_single_clip
    result = run_single_clip(clip_id=clip_id, paced_video_path=clip_path)
    if not isinstance(result, dict) or not result.get("success"):
        return {"success": False,
                "error": "existing creative pipeline did not return success"}
    src = result.get("final_output")
    if not src or not os.path.exists(src):
        return {"success": False, "error": "creative pipeline reported no output file"}
    os.makedirs(FINAL_DIR, exist_ok=True)
    dst = os.path.join(FINAL_DIR, f"{clip_id}_final.mp4")
    # Check if already 1080x1920; upscale if not
    info = _probe(src)
    if info["width"] == 1080 and info["height"] == 1920:
        shutil.copy2(src, dst)
    else:
        print(f"   [Upscale] {info['width']}x{info['height']} -> 1080x1920")
        if not _upscale_to_1080p(src, dst):
            # fallback: plain copy
            shutil.copy2(src, dst)
    return {"success": True, "final_output": dst, "mode": "api"}


# ---------------------------------------------------------------------------
# Stage 8: final output validation
# ---------------------------------------------------------------------------

def validate_final_outputs(paths: List[str]) -> Dict:
    report = {"validated": [], "failed": []}
    for p in paths:
        info = _probe(p)
        entry = {"file": p, **info}
        ok = (info["has_video"] and info["has_audio"]
              and 3.0 <= info["duration"] <= 120.0
              and os.path.getsize(p) > 50_000)
        if ok:
            report["validated"].append(entry)
        else:
            entry["reason"] = "missing stream / bad duration / suspicious size"
            report["failed"].append(entry)
    os.makedirs(DEBUG_DIR, exist_ok=True)
    rep_path = os.path.join(DEBUG_DIR, "final_output_validation.json")
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"   🧾 [Stage 8] Validation report: {rep_path} "
          f"({len(report['validated'])} ok, {len(report['failed'])} failed)")
    return report


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def run_creative_on_shortlisted(clip_paths: Optional[List[str]] = None) -> List[str]:
    """
    Stages 6+7+8: meme/music planning, final rendering and output validation
    for every approved clip in data/creative/shortlisted_clips/.
    Returns the list of final output paths.
    """
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass

    if clip_paths is None:
        clip_paths = [os.path.join(SHORTLIST_DIR, f)
                      for f in sorted(os.listdir(SHORTLIST_DIR))
                      if f.lower().endswith(VIDEO_EXTS)] \
            if os.path.isdir(SHORTLIST_DIR) else []
    if not clip_paths:
        print(f"❌ [Creative] No approved clips in {SHORTLIST_DIR}/. "
              f"Run Shorts generation first (Stages 4+5).")
        return []

    use_api = bool(os.getenv("QWEN_API_KEY"))
    mode = "FULL (Qwen API)" if use_api else "LOCAL (free, offline)"
    print(f"\n🎨 [Stage 6+7] Creative stage on {len(clip_paths)} clip(s) - mode: {mode}")
    if not use_api:
        print("   ℹ️ Set QWEN_API_KEY in .env to enable the AI Story/Meme director pipeline.")

    finals: List[str] = []
    results: List[Dict] = []
    for clip_path in clip_paths:
        clip_id = os.path.splitext(os.path.basename(clip_path))[0]
        clip_id = "".join(c.lower() if c.isalnum() else "_" for c in clip_id).strip("_")
        print(f"\n   🎬 Rendering: {os.path.basename(clip_path)}")
        try:
            res = _api_render(clip_id, clip_path) if use_api else _local_render(clip_id, clip_path)
        except Exception as e:
            res = {"success": False, "error": f"creative stage crashed: {e}"}
        if use_api and not res.get("success"):
            print(f"   ⚠️ API pipeline failed ({res.get('error')}). Falling back to LOCAL render.")
            try:
                res = _local_render(clip_id, clip_path)
            except Exception as e:
                res = {"success": False, "error": f"local fallback crashed: {e}"}
        res["input_clip"] = clip_path
        results.append(res)
        if res.get("success"):
            finals.append(res["final_output"])
            print(f"   ✅ Final Short: {res['final_output']}")
        else:
            print(f"   ❌ FAILED: {res.get('error')}")

    os.makedirs(DEBUG_DIR, exist_ok=True)
    with open(os.path.join(DEBUG_DIR, "creative_stage_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n🛡️ [Stage 8] Validating {len(finals)} final output(s)...")
    validate_final_outputs(finals)
    print(f"\n🎉 [Creative] {len(finals)} final Short(s) in {FINAL_DIR}/")
    return finals
