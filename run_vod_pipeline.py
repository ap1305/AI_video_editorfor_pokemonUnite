"""
CRUSHER11 VOD STUDIO - End-to-End Pokemon Unite Shorts Pipeline.

    YouTube/Twitch VOD or local video
      -> data/raw_vods/                     (input acquisition)
      -> Colab analysis (optional, heavy)   (Qwen + OCR + audio + motion on
         JSON exports -> data/inputs/        Colab, see TORunOnColab.md)
      -> FUSION candidate selection         (motion + audio + OCR + player
         OR local match extraction           impact + Qwen verdicts; lobby/
                                             menu/loading hard-rejected)
      -> data/creative/shortlisted_clips/   (only HUD-verified, approved cuts)
      -> meme + music + final render        (meme timed to the payoff,
         data/final_outputs/                 mood-matched background music)
      -> debug/rejection logs               (data/debug/)

Two selection paths, picked automatically:
  FUSION PATH - Colab JSONs present in data/inputs/: multi-signal fusion
                scoring picks windows straight from the VOD timeline.
  LOCAL PATH  - no Colab JSONs: full match extraction (GO -> Time's Up)
                then local motion/audio candidate generation + HUD gates.

Menu:
    1.  Download YouTube/Twitch VOD and run full pipeline
    2.  Run full pipeline on local VOD from data/raw_vods
    3.  Copy videos from an input folder into data/raw_vods
    4.  Prepare/run Colab JSON analysis workflow (instructions + checklist)
    5.  Ingest Colab JSON outputs (+ run fusion scoring)
    6.  Extract gameplay/matches only
    7.  Generate shortlisted clips (fusion if available, else local)
    8.  Render final clips (meme overlay + background music)
    9.  List outputs and debug files
    10. Exit
"""

import os
import re
import json
import shutil
import subprocess
from datetime import datetime

from src.preprocess.match_extractor import MatchExtractor
from src.preprocess.shorts_candidate_generator import (
    generate_shorts_from_matches,
    shortlist_from_fused_candidates,
)
from src.preprocess.colab_ingest import (
    ingest_from_folder,
    load_colab_signals,
)
from src.preprocess.fusion_scorer import FusionScorer
from src.creative.creative_stage import run_creative_on_shortlisted

RAW_DIR = os.path.join("data", "raw_vods")
GAMEPLAY_DIR = os.path.join("data", "gameplay_segments")
SHORTLIST_DIR = os.path.join("data", "creative", "shortlisted_clips")
FINAL_DIR = os.path.join("data", "final_outputs")
DEBUG_DIR = os.path.join("data", "debug")
INPUTS_DIR = os.path.join("data", "inputs")

VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov")

COLAB_JSON_NAMES = [
    "candidate_windows.json",
    "candidate_windows_enriched_debug.json",
    "verified_candidate_windows*.json",
    "player_impact_events.json",
    "motion_events_log.json",
    "audio_hype_log.json",
    "ocr_structured_log.json",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def ensure_dirs():
    for d in (RAW_DIR, GAMEPLAY_DIR, SHORTLIST_DIR, FINAL_DIR, DEBUG_DIR, INPUTS_DIR):
        os.makedirs(d, exist_ok=True)


def list_videos(folder: str) -> list:
    if not os.path.isdir(folder):
        return []
    return [f for f in sorted(os.listdir(folder))
            if f.lower().endswith(VIDEO_EXTS) and os.path.isfile(os.path.join(folder, f))]


def pick_vod() -> str:
    files = list_videos(RAW_DIR)
    if not files:
        print(f"❌ No videos found in {RAW_DIR}/")
        print("   Use option 1 (download) or option 3 (copy from folder) first.")
        return ""
    print(f"\n📂 Videos in {RAW_DIR}/:")
    for idx, f in enumerate(files, 1):
        size_gb = os.path.getsize(os.path.join(RAW_DIR, f)) / (1024 ** 3)
        print(f"  {idx}. {f}  ({size_gb:.2f} GB)")
    raw = input(f"\nSelect video [1-{len(files)}]: ").strip()
    if not raw.isdigit() or not (1 <= int(raw) <= len(files)):
        print("❌ Invalid selection.")
        return ""
    return os.path.join(RAW_DIR, files[int(raw) - 1])


def safe_filename(name: str) -> str:
    name = re.sub(r"[^\w\-. ]", "_", name).strip()
    return re.sub(r"\s+", "_", name)[:120] or "vod"


def stage_banner(num, title):
    print("\n" + "─" * 60)
    print(f"🚦 STAGE {num}: {title}")
    print("─" * 60)


class RunLog:
    """Per-run pipeline log so failures are never silent."""

    def __init__(self):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(DEBUG_DIR, f"pipeline_run_{ts}.json")
        self.data = {"started": ts, "stages": []}

    def record(self, stage, status, **info):
        self.data["stages"].append({"stage": stage, "status": status, **info})
        os.makedirs(DEBUG_DIR, exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self.data, f, indent=2)


# ---------------------------------------------------------------------------
# stage wrappers
# ---------------------------------------------------------------------------

def stage_download(url: str) -> str:
    """Download a VOD into data/raw_vods/. Returns local path or ''."""
    before = set(list_videos(RAW_DIR))
    print("\n⬇️ [Downloader] Fetching VOD with yt-dlp (this can take a while)...")
    out_template = os.path.join(RAW_DIR, "%(title).80s_%(id)s.%(ext)s")
    cmd = ["yt-dlp",
           "-f", "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
           "--merge-output-format", "mp4",
           "--restrict-filenames",
           "-o", out_template, url]
    try:
        result = subprocess.run(cmd)
    except FileNotFoundError:
        print("❌ yt-dlp is not installed. Install it with: pip install yt-dlp")
        return ""
    if result.returncode != 0:
        print("❌ Download failed. Check the URL and try again.")
        return ""
    new_files = sorted(set(list_videos(RAW_DIR)) - before)
    if not new_files:
        print("⚠️ Download finished but no new video appeared in data/raw_vods/.")
        return ""
    target = os.path.join(RAW_DIR, new_files[-1])
    print(f"✅ Downloaded: {target}")
    return target


def run_fusion_scoring() -> bool:
    """Load Colab signals from data/inputs/ and run multi-signal fusion."""
    signals = load_colab_signals()
    if not signals.has_candidates:
        print("\n⚠️ [Fusion] No candidate windows found in data/inputs/.")
        print("   Run the Colab notebook (option 4) and ingest its JSONs (option 5).")
        return False
    FusionScorer().score_candidates(
        signals, source_vod=signals.candidates[0].get("source_vod", ""))
    return True


def shortlist_clips(vod_path: str = "") -> list:
    """
    Candidate selection.
      FUSION PATH if Colab signals exist (and a source VOD is known),
      LOCAL PATH (extracted matches + motion/audio) otherwise.
    """
    signals = load_colab_signals(verbose=False)
    if signals.has_candidates:
        print("\n🧪 Colab signals detected -> FUSION selection path "
              "(motion + audio + OCR + player impact + Qwen).")
        if not run_fusion_scoring():
            return []
        if not vod_path:
            vod_path = pick_vod()
        if not vod_path:
            return []
        return shortlist_from_fused_candidates(vod_path)

    print("\nℹ️ No Colab signals in data/inputs/ -> LOCAL selection path "
          "(match extraction + local motion/audio + HUD gates).")
    matches = [os.path.join(GAMEPLAY_DIR, f) for f in list_videos(GAMEPLAY_DIR)]
    if not matches:
        if not vod_path:
            vod_path = pick_vod()
        if not vod_path:
            return []
        stage_banner("2+3", "FULL MATCH EXTRACTION + VALIDATION")
        matches = MatchExtractor().extract_matches(vod_path)
        if not matches:
            print("\n🛑 No validated full matches were extracted.")
            print("   Inspect data/debug/match_extractor_timeline_*.json to see why.")
            return []
    return generate_shorts_from_matches(matches)


def run_full_pipeline(vod_path: str):
    """All stages on one VOD, with quality gates between stages."""
    log = RunLog()
    log.record("1_input_acquisition", "ok", vod=vod_path)

    stage_banner("4+5", "CANDIDATE SELECTION (fusion or local)")
    shortlisted = shortlist_clips(vod_path)
    if not shortlisted:
        log.record("4_candidate_selection", "failed",
                   reason="no candidates passed the quality gates")
        print("\n🛑 Pipeline stopped: no short candidates were approved.")
        print("   Inspect data/debug/fusion_rejected.json and "
              "data/debug/short_verifier_*.json for rejection reasons.")
        return
    log.record("4_candidate_selection", "ok", shortlisted=shortlisted)

    stage_banner("6+7+8", "MEME/MUSIC + FINAL RENDER + OUTPUT VALIDATION")
    finals = run_creative_on_shortlisted(shortlisted)
    log.record("6_creative_render", "ok" if finals else "failed", finals=finals)

    print("\n" + "=" * 60)
    print("🏁 PIPELINE COMPLETE")
    print(f"   Shortlisted clips : {len(shortlisted)} -> {SHORTLIST_DIR}/")
    print(f"   Final Shorts      : {len(finals)} -> {FINAL_DIR}/")
    print(f"   Run log           : {log.path}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# menu actions
# ---------------------------------------------------------------------------

def action_download_and_run():
    url = input("\n🔗 Enter YouTube/Twitch URL: ").strip()
    if not url:
        print("❌ No URL given.")
        return
    stage_banner(1, "INPUT ACQUISITION (download)")
    vod = stage_download(url)
    if vod:
        run_full_pipeline(vod)


def action_run_on_local():
    vod = pick_vod()
    if vod:
        run_full_pipeline(vod)


def action_copy_from_folder():
    folder = input("\n📁 Enter input folder path: ").strip().strip('"').strip("'")
    folder = os.path.expanduser(folder)
    if not os.path.isdir(folder):
        print(f"❌ Not a valid folder: {folder}")
        return
    copied, skipped = 0, 0
    for f in sorted(os.listdir(folder)):
        src = os.path.join(folder, f)
        if not os.path.isfile(src):
            continue
        if not f.lower().endswith(VIDEO_EXTS):
            print(f"   ⏭️ Skipped (unsupported type): {f}")
            skipped += 1
            continue
        dst = os.path.join(RAW_DIR, safe_filename(f))
        if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src):
            print(f"   ⏭️ Skipped (already in raw_vods): {f}")
            skipped += 1
            continue
        print(f"   📥 Copying: {f} ...")
        shutil.copy2(src, dst)
        copied += 1
    print(f"\n✅ Copied {copied} file(s), skipped {skipped}. Destination: {RAW_DIR}/")


def action_colab_workflow():
    """Explain + checklist for the Colab analysis run."""
    print("\n" + "─" * 60)
    print("🧠 COLAB ANALYSIS WORKFLOW (heavy lifting runs on Colab GPU)")
    print("─" * 60)
    print("""
1. Upload your VOD from data/raw_vods/ to Google Drive
   (suggested: MyDrive/VS_Factory/inputs/).

2. Open the Colab notebook and follow TORunOnColab.md cell by cell:
     - Cell 1-2 : mount Drive, install easyocr/opencv
     - OCR pass        -> ocr_structured_log.json
     - Audio hype pass -> audio_hype_log.json
     - Motion pass     -> motion_events_log.json
     - Impact builder  -> player_impact_events.json
     - Candidate gen   -> candidate_windows.json (+ enriched debug)
     - Qwen-VL verify  -> verified_candidate_windows*.json
   Qwen is ONLY run on the selected candidate windows/frames,
   never on every frame of the full VOD.

3. Download the JSON files from Colab/Drive to your computer.

4. Back here, use menu option 5 to ingest them into data/inputs/
   and run fusion scoring.

Expected JSON files:""")
    for n in COLAB_JSON_NAMES:
        print(f"     - {n}")
    print("\n📖 Full details: TORunOnColab.md")

    print("\n📊 Current local signal status (data/inputs/):")
    load_colab_signals()


def action_ingest_colab_json():
    print("\n📥 INGEST COLAB JSON OUTPUTS")
    print("   Press Enter to just (re)scan data/inputs/, or give a folder")
    folder = input("   Folder with downloaded Colab JSONs (optional): ").strip()
    if folder:
        ingest_from_folder(folder)
    run_fusion_scoring()


def action_extract_only():
    vod = pick_vod()
    if vod:
        stage_banner("2+3", "FULL MATCH EXTRACTION + VALIDATION")
        MatchExtractor().extract_matches(vod)


def action_shortlist():
    stage_banner("4+5", "CANDIDATE SELECTION (fusion or local)")
    shortlisted = shortlist_clips()
    if not shortlisted:
        return
    answer = input("\n🎨 Render final Shorts (meme + music) for the approved "
                   "clips now? [y/N]: ").strip().lower()
    if answer == "y":
        stage_banner("6+7+8", "MEME/MUSIC + FINAL RENDER + OUTPUT VALIDATION")
        run_creative_on_shortlisted(shortlisted)


def action_render_finals():
    stage_banner("6+7+8", "MEME/MUSIC + FINAL RENDER + OUTPUT VALIDATION")
    run_creative_on_shortlisted()


def action_list_everything():
    sections = [
        ("Raw VODs", RAW_DIR),
        ("Extracted full matches", GAMEPLAY_DIR),
        ("Shortlisted clips (approved)", SHORTLIST_DIR),
        ("Final Shorts", FINAL_DIR),
    ]
    for title, folder in sections:
        files = list_videos(folder)
        print(f"\n📂 {title} - {folder}/ ({len(files)} file(s))")
        for f in files:
            size_mb = os.path.getsize(os.path.join(folder, f)) / (1024 ** 2)
            print(f"   - {f}  ({size_mb:.1f} MB)")

    jsons = sorted(f for f in os.listdir(INPUTS_DIR)
                   if f.endswith(".json")) if os.path.isdir(INPUTS_DIR) else []
    print(f"\n🧠 Colab/pipeline JSONs - {INPUTS_DIR}/ ({len(jsons)} file(s))")
    for f in jsons:
        print(f"   - {f}")

    dbg = sorted(f for f in os.listdir(DEBUG_DIR)
                 if f.endswith((".json", ".jpg"))) if os.path.isdir(DEBUG_DIR) else []
    print(f"\n🧾 Debug files - {DEBUG_DIR}/ ({len(dbg)} file(s))")
    for f in dbg[:30]:
        print(f"   - {f}")
    if len(dbg) > 30:
        print(f"   ... and {len(dbg) - 30} more")


# ---------------------------------------------------------------------------
# main loop
# ---------------------------------------------------------------------------

def run_menu():
    ensure_dirs()
    while True:
        print("\n" + "=" * 60)
        print("🎬 CRUSHER11 VOD STUDIO - POKEMON UNITE SHORTS PIPELINE")
        print("=" * 60)
        print(" 1. Download YouTube/Twitch VOD and run full pipeline")
        print(" 2. Run full pipeline on local VOD from data/raw_vods")
        print(" 3. Copy videos from an input folder into data/raw_vods")
        print(" 4. Prepare/run Colab JSON analysis workflow")
        print(" 5. Ingest Colab JSON outputs (+ fusion scoring)")
        print(" 6. Extract gameplay/matches only")
        print(" 7. Generate shortlisted clips (fusion or local)")
        print(" 8. Render final clips (meme + background music)")
        print(" 9. List outputs and debug files")
        print("10. Exit")
        print("=" * 60)

        choice = input("\nEnter choice [1-10]: ").strip()
        try:
            if choice == "1":
                action_download_and_run()
            elif choice == "2":
                action_run_on_local()
            elif choice == "3":
                action_copy_from_folder()
            elif choice == "4":
                action_colab_workflow()
            elif choice == "5":
                action_ingest_colab_json()
            elif choice == "6":
                action_extract_only()
            elif choice == "7":
                action_shortlist()
            elif choice == "8":
                action_render_finals()
            elif choice == "9":
                action_list_everything()
            elif choice in ("10", "0", "q", "exit"):
                print("🛑 Exiting.")
                break
            else:
                print("❌ Invalid choice. Enter a number between 1 and 10.")
        except KeyboardInterrupt:
            print("\n⚠️ Interrupted. Back to menu.")


if __name__ == "__main__":
    run_menu()
