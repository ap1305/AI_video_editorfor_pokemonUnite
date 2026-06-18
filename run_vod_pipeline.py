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
    6.  Extract gameplay/matches only (legacy match_extractor)
    7.  Generate shortlisted clips (fusion if available, else local)
    8.  Render final clips (meme overlay + background music)
    9.  List outputs and debug files
   10.  [NEW] Extract matches via gameplay_extracter (GO->Time's Up, lossless)
   11.  [NEW] Run LOCAL analysis (OCR+audio+motion+fusion) on extracted matches
   12.  [NEW] Full E2E LOCAL: extract -> analyze -> shortlist -> render (no Colab)
    0.  Exit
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
from src.preprocess.local_analyzer import run_full_analysis

RAW_DIR = os.path.join("data", "raw_vods")
GAMEPLAY_DIR = os.path.join("data", "gameplay_segments")
GE_OUTPUT_DIR = os.path.join("gameplay_extracter", "output")
GE_ANALYSIS_DIR = os.path.join("gameplay_extracter", "analysis")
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
    for d in [RAW_DIR, GAMEPLAY_DIR, GE_OUTPUT_DIR, GE_ANALYSIS_DIR,
              SHORTLIST_DIR, FINAL_DIR, DEBUG_DIR, INPUTS_DIR]:
        os.makedirs(d, exist_ok=True)


def list_videos(folder: str):
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(VIDEO_EXTS))


def pick_vod(folder: str = RAW_DIR, prompt: str = "Pick a VOD") -> str:
    videos = list_videos(folder)
    if not videos:
        print(f"\nNo video files found in {folder}/")
        return ""
    print(f"\n{prompt}")
    for i, v in enumerate(videos, 1):
        size_mb = os.path.getsize(os.path.join(folder, v)) / (1024 ** 2)
        print(f"  {i}. {v}  ({size_mb:.1f} MB)")
    choice = input(f"Enter number [1-{len(videos)}]: ").strip()
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(videos):
            return os.path.join(folder, videos[idx])
    except ValueError:
        pass
    print("Invalid choice.")
    return ""


def safe_filename(name: str) -> str:
    return re.sub(r"[^\w.\-]", "_", name)


def stage_banner(stage, title: str):
    print(f"\n{'=' * 60}")
    print(f"  STAGE {stage}: {title}")
    print(f"{'=' * 60}")


class RunLog:
    def __init__(self):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(DEBUG_DIR, f"run_log_{ts}.json")
        self.entries = []

    def record(self, stage: str, status: str, **kw):
        entry = {"stage": stage, "status": status, "ts": datetime.now().isoformat()}
        entry.update(kw)
        self.entries.append(entry)
        with open(self.path, "w") as f:
            json.dump(self.entries, f, indent=2)


# ---------------------------------------------------------------------------
# stage wrappers (original pipeline)
# ---------------------------------------------------------------------------

def stage_download(url: str) -> str:
    out_tmpl = os.path.join(RAW_DIR, "%(title)s.%(ext)s")
    cmd = [
        "yt-dlp", "-f", "bestvideo+bestaudio/best",
        "--merge-output-format", "mp4",
        "-o", out_tmpl, url,
    ]
    print(f"\nRunning: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("\nyt-dlp failed. Is yt-dlp installed?")
        return ""
    videos = sorted(list_videos(RAW_DIR), key=lambda f: os.path.getmtime(os.path.join(RAW_DIR, f)))
    if videos:
        return os.path.join(RAW_DIR, videos[-1])
    return ""


def run_fusion_scoring() -> bool:
    signals = load_colab_signals()
    if not signals.has_candidates:
        print("\nNo candidate_windows.json found in data/inputs/. Nothing to score.")
        return False
    scorer = FusionScorer()
    n = scorer.run()
    print(f"\nFusion scoring complete -> {n} candidates written to data/inputs/.")
    return True


def shortlist_clips(vod_path: str = "") -> list:
    """
    If Colab JSONs are present -> fusion path.
    Otherwise -> LOCAL PATH (match extraction + local motion/audio).
    """
    signals = load_colab_signals(verbose=False)
    if signals.has_candidates:
        print("\nColab signals detected -> FUSION selection path "
              "(motion + audio + OCR + player impact + Qwen).")
        if not run_fusion_scoring():
            return []
        if not vod_path:
            vod_path = pick_vod()
        if not vod_path:
            return []
        return shortlist_from_fused_candidates(vod_path)

    print("\nNo Colab signals in data/inputs/ -> LOCAL selection path "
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
            print("\nNo validated full matches were extracted.")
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
        print("\nPipeline stopped: no short candidates were approved.")
        print("   Inspect data/debug/fusion_rejected.json and "
              "data/debug/short_verifier_*.json for rejection reasons.")
        return
    log.record("4_candidate_selection", "ok", shortlisted=shortlisted)

    stage_banner("6+7+8", "MEME/MUSIC + FINAL RENDER + OUTPUT VALIDATION")
    finals = run_creative_on_shortlisted(shortlisted)
    log.record("6_creative_render", "ok" if finals else "failed", finals=finals)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print(f"   Shortlisted clips : {len(shortlisted)} -> {SHORTLIST_DIR}/")
    print(f"   Final Shorts      : {len(finals)} -> {FINAL_DIR}/")
    print(f"   Run log           : {log.path}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# NEW: gameplay_extracter integration
# ---------------------------------------------------------------------------

def action_extract_gameplay_matches():
    """
    Run gameplay_extracter/extract_matches.py on a YouTube URL or local VOD.
    Outputs lossless GO->Time's Up match segments to gameplay_extracter/output/.
    Uses P5/P95 slope validation + 90s end-pad (catches result screen).
    """
    print("\n" + "-" * 60)
    print("  GAMEPLAY EXTRACTER  (GO -> Time's Up, lossless stream-copy)")
    print("-" * 60)
    print("  a) YouTube / Twitch URL")
    print("  b) Local VOD from data/raw_vods/")
    src = input("  Choose [a/b]: ").strip().lower()

    if src == "a":
        url = input("  YouTube/Twitch URL: ").strip()
        if not url:
            print("No URL given.")
            return
        cmd = [
            "python", "-m", "gameplay_extracter.extract_matches", url,
        ]
    elif src == "b":
        vod = pick_vod(RAW_DIR, "Pick VOD to extract matches from")
        if not vod:
            return
        cmd = [
            "python", "-m", "gameplay_extracter.extract_matches", vod,
        ]
    else:
        # allow direct path entry
        path = src.strip('"').strip("'")
        if not os.path.isfile(path):
            print(f"Not a valid file: {path}")
            return
        cmd = [
            "python", "-m", "gameplay_extracter.extract_matches", path,
        ]

    stage_banner("GE", "GAMEPLAY EXTRACTION (GO -> Time's Up)")
    print(f"  Running: {' '.join(cmd)}\n")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("\nextract_matches.py exited with errors. Check output above.")
        return

    matches = list_videos(GE_OUTPUT_DIR)
    print(f"\nDone! {len(matches)} match(es) in gameplay_extracter/output/:")
    for m in matches:
        sz = os.path.getsize(os.path.join(GE_OUTPUT_DIR, m)) / (1024 ** 2)
        print(f"   {m}  ({sz:.0f} MB)")


def action_run_local_analysis():
    """
    Run OCR + audio + motion + fusion on each extracted match in
    gameplay_extracter/output/. Results written to gameplay_extracter/analysis/<match_stem>/.
    Requires: easyocr, opencv-python, scipy, numpy (same as Colab notebook).
    """
    matches = list_videos(GE_OUTPUT_DIR)
    if not matches:
        print(f"\nNo video files in {GE_OUTPUT_DIR}/. Run option 10 first.")
        return

    print(f"\nFound {len(matches)} match(es) to analyse:")
    for i, m in enumerate(matches, 1):
        print(f"  {i}. {m}")

    choice = input("\nAnalyse all? [y] or enter number for single file [1-N]: ").strip().lower()
    if choice == "y" or choice == "":
        targets = matches
    else:
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(matches):
                targets = [matches[idx]]
            else:
                print("Invalid choice.")
                return
        except ValueError:
            print("Invalid choice.")
            return

    gpu_flag = os.environ.get("LOCAL_ANALYZER_GPU", "1")
    device_str = "GPU" if gpu_flag != "0" else "CPU"
    print(f"\nUsing device: {device_str}  (set LOCAL_ANALYZER_GPU=0 to force CPU)")

    for match_file in targets:
        match_path = os.path.join(GE_OUTPUT_DIR, match_file)
        stem = os.path.splitext(match_file)[0]
        out_dir = os.path.join(GE_ANALYSIS_DIR, stem)
        os.makedirs(out_dir, exist_ok=True)

        stage_banner("LA", f"LOCAL ANALYSIS: {match_file}")
        try:
            cand_path = run_full_analysis(match_path, out_dir)  # returns path str
            print(f"\n  Analysis complete -> {out_dir}/")
            candidates = []
            if cand_path and os.path.exists(cand_path):
                with open(cand_path) as jf:
                    candidates = json.load(jf)
            print(f"  Candidate windows found: {len(candidates)}")
            if candidates:
                print(f"  Top 3 by importance:")
                for c in sorted(candidates, key=lambda x: x.get("importance_score", 0), reverse=True)[:3]:
                    s = c.get("start_time", 0)
                    e = c.get("end_time", 0)
                    sc = c.get("importance_score", 0)
                    m_s, s_s = int(s)//60, int(s)%60
                    print(f"    t={m_s:02d}:{s_s:02d}  dur={e-s:.0f}s  score={sc:.1f}  "
                          f"events={c.get('ocr_events', [])}")
        except Exception as exc:
            print(f"\n  ERROR during analysis: {exc}")
            import traceback
            traceback.print_exc()


def action_full_e2e_local():
    """
    Full local pipeline (no Colab required):
      1. Pick/download VOD
      2. Extract GO->Time's Up matches (gameplay_extracter)
      3. Run OCR+audio+motion+fusion locally on each match
      4. Auto-ingest candidate_windows.json into data/inputs/
      5. Run shortlist + creative render
    """
    print("\n" + "=" * 60)
    print("  FULL E2E LOCAL PIPELINE  (no Colab required)")
    print("=" * 60)
    print("  a) Download from YouTube / Twitch URL")
    print("  b) Use VOD already in data/raw_vods/")
    src = input("  Choose [a/b]: ").strip().lower()

    vod_path = ""
    if src == "a":
        url = input("  YouTube/Twitch URL: ").strip()
        if not url:
            print("No URL given.")
            return
        stage_banner(1, "INPUT ACQUISITION (download)")
        vod_path = stage_download(url)
        if not vod_path:
            print("Download failed.")
            return
    elif src == "b":
        vod_path = pick_vod(RAW_DIR, "Pick VOD for E2E pipeline")
        if not vod_path:
            return
    else:
        print("Invalid choice.")
        return

    log = RunLog()
    log.record("1_input_acquisition", "ok", vod=vod_path)

    # --- Step 2: Extract matches ---
    stage_banner(2, "GAMEPLAY EXTRACTION (GO -> Time's Up)")
    cmd = ["python", "-m", "gameplay_extracter.extract_matches", vod_path]
    print(f"  Running: {' '.join(cmd)}\n")
    r = subprocess.run(cmd)
    if r.returncode != 0:
        print("\nExtraction failed. Stopping.")
        log.record("2_extraction", "failed")
        return

    matches = list_videos(GE_OUTPUT_DIR)
    if not matches:
        print("\nNo matches extracted. Stopping.")
        log.record("2_extraction", "failed", reason="no matches found")
        return
    log.record("2_extraction", "ok", matches=matches)
    print(f"\n  {len(matches)} match(es) extracted.")

    # --- Step 3: Local analysis on each match ---
    stage_banner(3, "LOCAL ANALYSIS (OCR + audio + motion + fusion)")
    all_candidates = []
    for match_file in matches:
        match_path = os.path.join(GE_OUTPUT_DIR, match_file)
        stem = os.path.splitext(match_file)[0]
        out_dir = os.path.join(GE_ANALYSIS_DIR, stem)
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n  Analysing: {match_file}")
        try:
            cand_json_path = run_full_analysis(match_path, out_dir)
            cands = []
            if cand_json_path and os.path.exists(cand_json_path):
                with open(cand_json_path) as jf:
                    cands = json.load(jf)
            if isinstance(cands, list):
                all_candidates.extend(cands)
            print(f"    -> {len(cands)} candidate windows")
        except Exception as exc:
            print(f"    ERROR: {exc}")
            import traceback
            traceback.print_exc()

    if not all_candidates:
        print("\nNo candidate windows found across all matches. Stopping.")
        log.record("3_local_analysis", "failed", reason="no candidates")
        return
    log.record("3_local_analysis", "ok", total_candidates=len(all_candidates))
    print(f"\n  Total candidates: {len(all_candidates)}")

    # --- Step 4: Write merged candidate_windows.json to data/inputs/ ---
    merged_path = os.path.join(INPUTS_DIR, "candidate_windows.json")
    with open(merged_path, "w") as f:
        json.dump(all_candidates, f, indent=2)
    print(f"\n  Merged candidates written to {merged_path}")

    # Also copy other signal JSONs if they exist (from last match analysed)
    last_stem = os.path.splitext(matches[-1])[0]
    last_out = os.path.join(GE_ANALYSIS_DIR, last_stem)
    for json_name in ["ocr_structured_log.json", "audio_hype_log.json",
                      "motion_events_log.json", "player_impact_events.json"]:
        src_path = os.path.join(last_out, json_name)
        dst_path = os.path.join(INPUTS_DIR, json_name)
        if os.path.exists(src_path):
            shutil.copy2(src_path, dst_path)

    # --- Step 5: Shortlist + render ---
    stage_banner("4+5", "CANDIDATE SELECTION (fusion)")
    shortlisted = shortlist_clips(vod_path)
    if not shortlisted:
        log.record("4_candidate_selection", "failed",
                   reason="no candidates passed quality gates")
        print("\nPipeline stopped: no short candidates were approved.")
        return
    log.record("4_candidate_selection", "ok", shortlisted=shortlisted)

    stage_banner("6+7+8", "MEME/MUSIC + FINAL RENDER + OUTPUT VALIDATION")
    finals = run_creative_on_shortlisted(shortlisted)
    log.record("6_creative_render", "ok" if finals else "failed", finals=finals)

    print("\n" + "=" * 60)
    print("FULL E2E LOCAL PIPELINE COMPLETE")
    print(f"   Shortlisted clips : {len(shortlisted)} -> {SHORTLIST_DIR}/")
    print(f"   Final Shorts      : {len(finals)} -> {FINAL_DIR}/")
    print(f"   Run log           : {log.path}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# original menu actions
# ---------------------------------------------------------------------------

def action_download_and_run():
    url = input("\nEnter YouTube/Twitch URL: ").strip()
    if not url:
        print("No URL given.")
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
    folder = input("\nEnter input folder path: ").strip().strip('"').strip("'")
    folder = os.path.expanduser(folder)
    if not os.path.isdir(folder):
        print(f"Not a valid folder: {folder}")
        return
    copied, skipped = 0, 0
    for f in sorted(os.listdir(folder)):
        src = os.path.join(folder, f)
        if not os.path.isfile(src):
            continue
        if not f.lower().endswith(VIDEO_EXTS):
            print(f"   Skipped (unsupported type): {f}")
            skipped += 1
            continue
        dst = os.path.join(RAW_DIR, safe_filename(f))
        if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src):
            print(f"   Skipped (already in raw_vods): {f}")
            skipped += 1
            continue
        print(f"   Copying: {f} ...")
        shutil.copy2(src, dst)
        copied += 1
    print(f"\nCopied {copied} file(s), skipped {skipped}. Destination: {RAW_DIR}/")


def action_colab_workflow():
    """Explain + checklist for the Colab analysis run."""
    print("\n" + "-" * 60)
    print("  COLAB ANALYSIS WORKFLOW (heavy lifting runs on Colab GPU)")
    print("-" * 60)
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
    print("\nFull details: TORunOnColab.md")
    print("\nNOTE: Option 12 runs the same analysis LOCALLY (no Colab needed).")
    print("      Use that if you have a decent GPU on this machine.\n")

    print("Current local signal status (data/inputs/):")
    load_colab_signals()


def action_ingest_colab_json():
    print("\nINGEST COLAB JSON OUTPUTS")
    print("   Press Enter to just (re)scan data/inputs/, or give a folder")
    folder = input("   Folder with downloaded Colab JSONs (optional): ").strip()
    if folder:
        ingest_from_folder(folder)
    run_fusion_scoring()


def action_extract_only():
    vod = pick_vod()
    if vod:
        stage_banner("2+3", "FULL MATCH EXTRACTION + VALIDATION (legacy)")
        MatchExtractor().extract_matches(vod)


def action_shortlist():
    stage_banner("4+5", "CANDIDATE SELECTION (fusion or local)")
    shortlisted = shortlist_clips()
    if not shortlisted:
        return
    answer = input("\nRender final Shorts (meme + music) for approved clips now? [y/N]: ").strip().lower()
    if answer == "y":
        stage_banner("6+7+8", "MEME/MUSIC + FINAL RENDER + OUTPUT VALIDATION")
        run_creative_on_shortlisted(shortlisted)


def action_render_finals():
    stage_banner("6+7+8", "MEME/MUSIC + FINAL RENDER + OUTPUT VALIDATION")
    run_creative_on_shortlisted()


def action_list_everything():
    sections = [
        ("Raw VODs", RAW_DIR),
        ("Extracted full matches (legacy)", GAMEPLAY_DIR),
        ("Extracted matches (gameplay_extracter)", GE_OUTPUT_DIR),
        ("Shortlisted clips (approved)", SHORTLIST_DIR),
        ("Final Shorts", FINAL_DIR),
    ]
    for title, folder in sections:
        files = list_videos(folder)
        print(f"\n  {title} - {folder}/ ({len(files)} file(s))")
        for f in files:
            size_mb = os.path.getsize(os.path.join(folder, f)) / (1024 ** 2)
            print(f"    - {f}  ({size_mb:.1f} MB)")

    jsons = sorted(f for f in os.listdir(INPUTS_DIR)
                   if f.endswith(".json")) if os.path.isdir(INPUTS_DIR) else []
    print(f"\n  Colab/pipeline JSONs - {INPUTS_DIR}/ ({len(jsons)} file(s))")
    for f in jsons:
        print(f"    - {f}")

    analysis_dirs = []
    if os.path.isdir(GE_ANALYSIS_DIR):
        analysis_dirs = sorted(os.listdir(GE_ANALYSIS_DIR))
    print(f"\n  Local analysis results - {GE_ANALYSIS_DIR}/ ({len(analysis_dirs)} match(es))")
    for d in analysis_dirs:
        d_path = os.path.join(GE_ANALYSIS_DIR, d)
        if os.path.isdir(d_path):
            jsons_in = sorted(f for f in os.listdir(d_path) if f.endswith(".json"))
            print(f"    {d}/  ({len(jsons_in)} JSON files)")

    dbg = sorted(f for f in os.listdir(DEBUG_DIR)
                 if f.endswith((".json", ".jpg"))) if os.path.isdir(DEBUG_DIR) else []
    print(f"\n  Debug files - {DEBUG_DIR}/ ({len(dbg)} file(s))")
    for f in dbg[:30]:
        print(f"    - {f}")
    if len(dbg) > 30:
        print(f"    ... and {len(dbg) - 30} more")


# ---------------------------------------------------------------------------
# main loop
# ---------------------------------------------------------------------------

def run_menu():
    ensure_dirs()
    while True:
        print("\n" + "=" * 60)
        print("  CRUSHER11 VOD STUDIO - POKEMON UNITE SHORTS PIPELINE")
        print("=" * 60)
        print("  1.  Download YouTube/Twitch VOD + run full pipeline")
        print("  2.  Run full pipeline on local VOD from data/raw_vods/")
        print("  3.  Copy videos from a folder into data/raw_vods/")
        print("  4.  Prepare/run Colab JSON analysis workflow")
        print("  5.  Ingest Colab JSON outputs (+ fusion scoring)")
        print("  6.  Extract gameplay/matches only (legacy match_extractor)")
        print("  7.  Generate shortlisted clips (fusion or local)")
        print("  8.  Render final clips (meme + background music)")
        print("  9.  List outputs and debug files")
        print(" ---")
        print(" 10.  [NEW] Extract matches via gameplay_extracter (GO->Time's Up)")
        print(" 11.  [NEW] Run LOCAL analysis (OCR+audio+motion+fusion) on matches")
        print(" 12.  [NEW] Full E2E LOCAL: extract -> analyze -> shortlist -> render")
        print("  0.  Exit")
        print("=" * 60)

        choice = input("\nEnter choice [0-12]: ").strip()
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
            elif choice == "10":
                action_extract_gameplay_matches()
            elif choice == "11":
                action_run_local_analysis()
            elif choice == "12":
                action_full_e2e_local()
            elif choice in ("0", "q", "exit"):
                print("Exiting.")
                break
            else:
                print("Invalid choice. Enter a number between 0 and 12.")
        except KeyboardInterrupt:
            print("\nInterrupted. Back to menu.")


if __name__ == "__main__":
    run_menu()
