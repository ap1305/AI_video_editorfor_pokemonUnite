"""
Colab Signal Ingestion (Stage: Colab JSON -> local pipeline).

The heavy analysis (full-frame OCR, audio hype scan, motion chaos scan,
player-impact clustering, Qwen-VL candidate verification) runs on Google
Colab (see TORunOnColab.md). Colab exports JSON signal files which this
module copies into data/inputs/, validates, and normalizes into one
`ColabSignals` bundle that the fusion scorer consumes.

Known signal files (all optional - the pipeline degrades gracefully):

    candidate_windows.json                  scored action windows (VOD time)
    candidate_windows_enriched_debug.json   windows + impact enrichment
    verified_candidate_windows*.json        windows + Qwen verdicts
    player_impact_events.json               KO/score/objective combos
    motion_events_log.json                  VISUAL_CHAOS_SPIKE events
    audio_hype_log.json                     AUDIO_HYPE_SPIKE events
    ocr_structured_log.json                 structured OCR events (KO, GOAL,
                                            objectives, Time's Up, ...)

All timestamps in these files are in SOURCE-VOD seconds.
"""

import glob
import json
import os
import shutil
from typing import Dict, List, Optional

INPUTS_DIR = os.path.join("data", "inputs")
DEBUG_DIR = os.path.join("data", "debug")

# canonical filenames (exact) and glob patterns (per-VOD variants)
SIGNAL_FILES = {
    "candidates": ["candidate_windows.json"],
    "candidates_enriched": ["candidate_windows_enriched_debug.json",
                            "candidate_windows_enriched.json"],
    "qwen_verified": ["verified_candidate_windows*.json"],
    "impact_events": ["player_impact_events.json"],
    "motion_events": ["motion_events_log.json"],
    "audio_events": ["audio_hype_log.json"],
    "ocr_events": ["ocr_structured_log.json"],
}

ALL_PATTERNS = [p for pats in SIGNAL_FILES.values() for p in pats] + [
    "candidate_windows_raw*.json",
]


def _ts(event: Dict) -> Optional[float]:
    """Robust timestamp extraction across slightly different Colab schemas."""
    for key in ("timestamp", "time", "t", "ts", "second"):
        if key in event:
            try:
                return float(event[key])
            except (TypeError, ValueError):
                continue
    return None


def _safe_load(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"   ⚠️ [Ingest] Could not parse {path}: {e}")
        return None


def _find_one(inputs_dir: str, patterns: List[str]) -> Optional[str]:
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(inputs_dir, pat)))
        if hits:
            return hits[0]
    return None


def _find_all(inputs_dir: str, patterns: List[str]) -> List[str]:
    hits: List[str] = []
    for pat in patterns:
        hits.extend(sorted(glob.glob(os.path.join(inputs_dir, pat))))
    return hits


class ColabSignals:
    """Normalized bundle of every Colab-produced signal."""

    def __init__(self):
        self.candidates: List[Dict] = []        # normalized windows
        self.motion_events: List[Dict] = []
        self.audio_events: List[Dict] = []
        self.ocr_events: List[Dict] = []
        self.impact_events: List[Dict] = []
        self.qwen_verdicts: Dict[str, Dict] = {}  # window_id -> verdict
        self.sources: Dict[str, str] = {}         # signal -> file used

    # ------------------------------------------------------------- props

    @property
    def has_candidates(self) -> bool:
        return bool(self.candidates)

    def summary(self) -> Dict:
        return {
            "candidates": len(self.candidates),
            "motion_events": len(self.motion_events),
            "audio_events": len(self.audio_events),
            "ocr_events": len(self.ocr_events),
            "impact_events": len(self.impact_events),
            "qwen_verdicts": len(self.qwen_verdicts),
            "sources": self.sources,
        }

    # --------------------------------------------------------- normalize

    @staticmethod
    def _norm_window(w: Dict) -> Optional[Dict]:
        try:
            start = float(w.get("start_time", w.get("start")))
            end = float(w.get("end_time", w.get("end")))
        except (TypeError, ValueError):
            return None
        if end <= start:
            return None
        out = dict(w)
        out["start_time"] = start
        out["end_time"] = end
        out.setdefault("window_id", f"WIN_{int(start)}_{int(end)}")
        for k in ("importance_score", "motion_density", "audio_density",
                  "player_impact_score"):
            if k in out:
                try:
                    out[k] = float(out[k])
                except (TypeError, ValueError):
                    out[k] = 0.0
        return out


def ingest_from_folder(src_folder: str, inputs_dir: str = INPUTS_DIR) -> List[str]:
    """
    Copy Colab-exported JSON files from a download folder (e.g. your
    browser Downloads or a synced Drive folder) into data/inputs/.
    Returns the list of copied destination paths.
    """
    src_folder = os.path.expanduser(src_folder.strip().strip('"').strip("'"))
    if not os.path.isdir(src_folder):
        print(f"❌ [Ingest] Not a valid folder: {src_folder}")
        return []
    os.makedirs(inputs_dir, exist_ok=True)

    copied: List[str] = []
    for pat in ALL_PATTERNS:
        for src in sorted(glob.glob(os.path.join(src_folder, pat))):
            if _safe_load(src) is None:
                print(f"   ⏭️ Skipped (invalid JSON): {os.path.basename(src)}")
                continue
            dst = os.path.join(inputs_dir, os.path.basename(src))
            shutil.copy2(src, dst)
            copied.append(dst)
            print(f"   📥 Ingested: {os.path.basename(src)} -> {inputs_dir}/")
    if not copied:
        print(f"   ⚠️ No known Colab JSON files found in {src_folder}.")
        print(f"      Expected names like: {', '.join(ALL_PATTERNS[:5])} ...")
    return copied


def load_colab_signals(inputs_dir: str = INPUTS_DIR, verbose: bool = True) -> ColabSignals:
    """Load + normalize every available Colab signal file from data/inputs/."""
    sig = ColabSignals()
    if not os.path.isdir(inputs_dir):
        return sig

    # --- candidate windows: prefer enriched > plain ---
    cand_path = (_find_one(inputs_dir, SIGNAL_FILES["candidates_enriched"])
                 or _find_one(inputs_dir, SIGNAL_FILES["candidates"]))
    if cand_path:
        data = _safe_load(cand_path)
        if isinstance(data, list):
            sig.candidates = [w for w in (ColabSignals._norm_window(c)
                                          for c in data if isinstance(c, dict)) if w]
            sig.sources["candidates"] = cand_path

    # --- Qwen verdicts (verified candidate windows) ---
    for vp in _find_all(inputs_dir, SIGNAL_FILES["qwen_verified"]):
        data = _safe_load(vp)
        if not isinstance(data, list):
            continue
        sig.sources.setdefault("qwen_verified", vp)
        for v in data:
            if not isinstance(v, dict):
                continue
            wid = str(v.get("window_id", ""))
            verdict = {
                "classification": str(v.get("classification", "")).strip().lower(),
                "approved": v.get("approved"),
                "reason": v.get("reason", ""),
                "start_time": v.get("start_time"),
                "end_time": v.get("end_time"),
                # rich per-clip fields the live Qwen verifier provides (the gate
                # treats these as authoritative when present)
                "story_type": (str(v["story_type"]).strip().upper()
                               if v.get("story_type") else None),
                "contains_slow_walking": v.get("contains_slow_walking"),
                "contains_wild_pokemon_farming": v.get("contains_wild_pokemon_farming"),
                "contains_player_vs_player_fight": v.get("contains_player_vs_player_fight"),
                "contains_clear_payoff": v.get("contains_clear_payoff"),
                "payoff_timestamp": v.get("payoff_timestamp"),
                "meme_opportunity": v.get("meme_opportunity"),
                "music_mood": (str(v["music_mood"]).strip().lower()
                               if v.get("music_mood") else None),
            }
            if wid:
                sig.qwen_verdicts[wid] = verdict
        # verified files are also valid candidate windows if we had none
        if not sig.candidates:
            sig.candidates = [w for w in (ColabSignals._norm_window(c)
                                          for c in data if isinstance(c, dict)) if w]
            sig.sources["candidates"] = vp

    # --- event logs ---
    for key, attr in (("impact_events", "impact_events"),
                      ("motion_events", "motion_events"),
                      ("audio_events", "audio_events"),
                      ("ocr_events", "ocr_events")):
        p = _find_one(inputs_dir, SIGNAL_FILES[key])
        if not p:
            continue
        data = _safe_load(p)
        if isinstance(data, list):
            events = [e for e in data if isinstance(e, dict) and _ts(e) is not None]
            setattr(sig, attr, events)
            sig.sources[key] = p

    if verbose:
        s = sig.summary()
        print("📊 [Ingest] Colab signal availability:")
        for k in ("candidates", "qwen_verdicts", "impact_events",
                  "motion_events", "audio_events", "ocr_events"):
            mark = "✅" if s[k] else "—"
            src = os.path.basename(sig.sources.get(
                k if k != "qwen_verdicts" else "qwen_verified", "")) or "not found"
            print(f"   {mark} {k:<15} {s[k]:>5}  ({src})")
    return sig


def signal_status(inputs_dir: str = INPUTS_DIR) -> Dict:
    """Lightweight presence check used by the CLI menu."""
    sig = load_colab_signals(inputs_dir, verbose=False)
    return sig.summary()


def event_time(event: Dict) -> Optional[float]:
    """Public alias used by the fusion scorer."""
    return _ts(event)
