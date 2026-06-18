"""
Gameplay Verifier — the live Qwen2.5-VL judgment pass.

For every candidate window it samples frames around the action peak and asks
Qwen-VL the questions a human Shorts editor would ask (is this a real PvP
fight or just walking/farming? is there a clear payoff? what story does it
tell? does it earn a meme? what music fits?). The verdicts are written to
data/inputs/verified_candidate_windows_<vod>.json — the exact file the
ViralQualityGate consumes — so Qwen becomes the authoritative signal that
rescues genuinely good moments OCR can't see (clean outplays, funny fails,
clutch escapes with no on-screen text).

Routes through the existing Qwen client (src/utils/llm_client), so it works
against either a local Ollama `qwen-director` (ngrok URL) or DashScope, via
QWEN_BASE_URL / QWEN_PACING_URL + QWEN_API_KEY in .env.

Two entry points:
    verify_windows(candidates, vod_path)   programmatic (used by run_this_vod)
    verify_candidates(raw_json_path)        file-based (Colab-style candidates)
"""

import os
import cv2
import json
import base64
from dotenv import load_dotenv

from src.utils.llm_client import execute_with_colab_fallback

load_dotenv()

# Classification vocabulary, normalized to what ViralQualityGate expects.
# (Qwen sometimes phrases these differently; _norm_classification fixes that.)
_CLASS_ALIASES = {
    "loading_or_matchmaking": "loading", "matchmaking": "loading",
    "loading_screen": "loading",
    "results_screen": "result_screen", "result_or_results": "result_screen",
    "results": "result_screen", "post_game": "result_screen",
    "lobby": "lobby_or_menu", "menu": "lobby_or_menu", "lobby_menu": "lobby_or_menu",
    "boring": "boring_gameplay", "downtime": "boring_gameplay",
    "walking": "boring_gameplay", "farming": "boring_gameplay",
    "high_action": "high_action_gameplay", "action": "high_action_gameplay",
    "teamfight_climax": "teamfight", "team_fight": "teamfight",
    "scoring": "scoring_moment", "score": "scoring_moment", "goal": "scoring_moment",
    "objective": "objective_fight", "objective_steal": "objective_fight",
    "panic": "panic_escape", "escape": "panic_escape", "clutch_escape": "panic_escape",
    "funny": "funny_fail", "fail": "funny_fail", "meme": "funny_fail",
}
# Classes that mean "this is interesting enough to keep".
_APPROVE_CLASSES = {
    "high_action_gameplay", "teamfight", "scoring_moment", "objective_fight",
    "panic_escape", "funny_fail", "clutch",
}
_HARD_REJECT_CLASSES = {"lobby_or_menu", "loading", "result_screen", "dead_air"}


def _norm_classification(raw: str) -> str:
    c = str(raw or "").strip().lower().replace(" ", "_").replace("-", "_")
    return _CLASS_ALIASES.get(c, c)


class GameplayVerifier:
    def __init__(self):
        self.inputs_dir = "data/inputs"
        os.makedirs(self.inputs_dir, exist_ok=True)
        self.api_url = os.getenv("QWEN_BASE_URL") or os.getenv("QWEN_PACING_URL")
        self.api_key = os.getenv("QWEN_API_KEY", "ollama")

    @staticmethod
    def is_configured() -> bool:
        """True only if a Qwen endpoint URL is available in the environment."""
        return bool(os.getenv("QWEN_BASE_URL") or os.getenv("QWEN_PACING_URL"))

    # ------------------------------------------------------------- frames

    def _extract_frames_b64(self, vod_path: str, start_t: float, end_t: float,
                            peak_t: float) -> list:
        cap = cv2.VideoCapture(vod_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        timestamps = [
            max(start_t, peak_t - 8.0),
            max(start_t, peak_t - 4.0),
            peak_t,
            min(end_t, peak_t + 4.0),
            min(end_t, peak_t + 8.0),
        ]
        b64_frames = []
        for t in timestamps:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
            ret, frame = cap.read()
            if ret:
                h, w, _ = frame.shape
                roi = frame[int(h * 0.12):int(h * 0.57), 0:w]   # gameplay band, no HUD edges
                final_h = int(roi.shape[0] * (426 / w))
                resized = cv2.resize(roi, (426, max(1, final_h)))
                _, buf = cv2.imencode('.jpg', resized, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
                b64_frames.append(base64.b64encode(buf).decode('utf-8'))
        cap.release()
        return b64_frames

    # --------------------------------------------------------------- LLM

    def _call_vision_api(self, b64_frames: list) -> dict:
        prompt = """You are a RUTHLESS Pokémon Unite Shorts editor judging 5 sequential
frames sampled across one gameplay window. Track the CENTER player. DEFAULT TO
REJECTION — actively look for reasons this is boring.

Decide whether this window is a viral Short-worthy moment. A clip is worthy ONLY if
it contains a real payoff: an enemy KO, multi-KO, a score (50/100), an objective
secure/steal (Rayquaza/Zapdos/Regi), a clutch low-HP escape, a teamfight, a base
defense, a comeback, a funny fail, or a punished enemy mistake.

REJECT (boring) if it is mostly: slow walking, normal rotation, walking base->lane,
farming WILD Pokémon (Rotom/Audino/Bouffalant) with no enemy contesting, lane-mob
clearing, standing still, waiting, menus, loading, the match countdown, or a results
screen. Motion alone is NOT a reason to approve. Wild farming counts ONLY if it
immediately leads to an enemy fight / KO / score / steal / escape.

Pick ONE classification from EXACTLY this list:
  clutch, teamfight, scoring_moment, objective_fight, panic_escape, funny_fail,
  high_action_gameplay, boring_gameplay, lobby_or_menu, loading, result_screen, dead_air

Pick ONE story_type from EXACTLY this list (or NO_PAYOFF if rejected):
  MASSIVE_SCORE, SCORE_AND_KO, KO_THEN_SCORE, TEAMFIGHT, OBJECTIVE_SECURE,
  OBJECTIVE_STEAL, CLUTCH_ESCAPE, LOW_HP_SURVIVAL, SOLO_OUTPLAY, COMEBACK,
  CHAOTIC_FIGHT, FUNNY_FAIL, PANIC_SURVIVAL, ENEMY_MISTAKE, BASE_DEFENSE, NO_PAYOFF

Return ONLY raw valid JSON (NO markdown), with fields in THIS order:
{
  "max_enemies_visible": <int>,
  "enemy_kos_observed": <int>,
  "is_match_countdown_or_results": <bool>,
  "contains_slow_walking": <bool>,
  "contains_wild_pokemon_farming": <bool>,
  "contains_player_vs_player_fight": <bool>,
  "contains_clear_payoff": <bool>,
  "classification": "<one from list>",
  "story_type": "<one from list>",
  "payoff_frame_index": <int 0-4, the frame where the payoff happens, -1 if none>,
  "meme_opportunity": <bool>,
  "music_mood": "<hype|tense|funny|sad|neutral>",
  "approved": <bool>,
  "score": <int 0-100>,
  "reason": "<max 20 words, grounded only in what is visible>"
}"""
        content = [{"type": "text", "text": prompt}]
        for b64 in b64_frames:
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        messages = [{"role": "user", "content": content}]

        raw = execute_with_colab_fallback(self.api_key, self.api_url, messages)

        cleaned = raw.strip()
        md_ticks = chr(96) * 3
        if cleaned.startswith(md_ticks + "json"):
            cleaned = cleaned[7:]
        elif cleaned.startswith(md_ticks):
            cleaned = cleaned[3:]
        if cleaned.endswith(md_ticks):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        s, e = cleaned.find('{'), cleaned.rfind('}')
        if s != -1 and e != -1:
            cleaned = cleaned[s:e + 1]
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            print(f"      ❌ [Verifier] Qwen returned invalid JSON: {raw[:200]}")
            return {"classification": "error", "approved": False,
                    "reason": "invalid JSON response"}

    # ----------------------------------------------------------- verdicts

    def _build_verdict(self, clip: dict, result: dict, peak_t: float,
                       start_t: float, end_t: float) -> dict:
        cls = _norm_classification(result.get("classification", "unknown"))
        story = str(result.get("story_type", "")).strip().upper() or None

        approved = result.get("approved")
        if approved is None:                         # derive if model omitted it
            approved = cls in _APPROVE_CLASSES
        if cls in _HARD_REJECT_CLASSES or result.get("is_match_countdown_or_results"):
            approved = False

        # payoff: map frame index (0..4 over the 5 sampled offsets) to a time
        offsets = [max(start_t, peak_t - 8.0), max(start_t, peak_t - 4.0), peak_t,
                   min(end_t, peak_t + 4.0), min(end_t, peak_t + 8.0)]
        pidx = result.get("payoff_frame_index", -1)
        payoff = None
        try:
            pidx = int(pidx)
            if 0 <= pidx < len(offsets):
                payoff = round(float(offsets[pidx]), 1)
        except (TypeError, ValueError):
            pass
        if payoff is None and result.get("contains_clear_payoff"):
            payoff = round(float(peak_t), 1)

        verdict = dict(clip)
        verdict.update({
            "classification": cls,
            "approved": bool(approved),
            "reason": str(result.get("reason", "")),
            "status": "verified",
            "story_type": story,
            "contains_slow_walking": bool(result.get("contains_slow_walking", False)),
            "contains_wild_pokemon_farming": bool(result.get("contains_wild_pokemon_farming", False)),
            "contains_player_vs_player_fight": bool(result.get("contains_player_vs_player_fight", False)),
            "contains_clear_payoff": bool(result.get("contains_clear_payoff", False)),
            "payoff_timestamp": payoff,
            "meme_opportunity": bool(result.get("meme_opportunity", False)),
            "music_mood": str(result.get("music_mood", "")).strip().lower() or None,
            "qwen_score": result.get("score"),
            "enemy_kos_observed": result.get("enemy_kos_observed"),
        })
        return verdict

    def _verify_list(self, candidates: list, vod_path: str) -> list:
        print(f"\n👁️ [Verifier] Qwen vision pass on {len(candidates)} window(s) "
              f"via {self.api_url}")
        verdicts, approved_n = [], 0
        for idx, clip in enumerate(candidates, 1):
            start_t = float(clip.get("start_time", 0))
            end_t = float(clip.get("end_time", 0))
            peak_t = float(clip.get("peak_time",
                                    clip.get("payoff_ts", (start_t + end_t) / 2.0)))
            if not (start_t <= peak_t <= end_t):
                peak_t = (start_t + end_t) / 2.0
            wid = clip.get("window_id", f"WIN_{idx}")
            print(f"   ► {wid} ({idx}/{len(candidates)})  peak@{peak_t:.0f}s")

            frames = self._extract_frames_b64(vod_path, start_t, end_t, peak_t)
            if len(frames) < 3:
                print("      ⚠️ frame extraction failed — leaving to heuristics.")
                continue
            result = self._call_vision_api(frames)
            verdict = self._build_verdict(clip, result, peak_t, start_t, end_t)
            verdicts.append(verdict)
            approved_n += int(verdict["approved"])
            print(f"      {verdict['classification']} / "
                  f"{verdict['story_type'] or '-'} -> approved={verdict['approved']} "
                  f"({verdict['reason'][:60]})")

        if verdicts:
            vod_name = os.path.splitext(os.path.basename(vod_path))[0]
            out = os.path.join(self.inputs_dir,
                               f"verified_candidate_windows_{vod_name}.json")
            with open(out, "w", encoding="utf-8") as f:
                json.dump(verdicts, f, indent=2)
            print(f"✅ [Verifier] {approved_n}/{len(verdicts)} approved -> {out}")
        return verdicts

    # ------------------------------------------------------------- public

    def verify_windows(self, candidates: list, vod_path: str) -> list:
        """Programmatic entry: inject source_vod/peak_time, verify, write JSON."""
        prepared = []
        for c in candidates:
            cc = dict(c)
            cc.setdefault("source_vod", vod_path)
            if "peak_time" not in cc:
                cc["peak_time"] = cc.get("payoff_ts",
                                         (float(cc.get("start_time", 0)) +
                                          float(cc.get("end_time", 0))) / 2.0)
            prepared.append(cc)
        return self._verify_list(prepared, vod_path)

    def verify_candidates(self, raw_json_path: str):
        """File-based entry (Colab-style candidates already carrying source_vod)."""
        with open(raw_json_path, "r", encoding="utf-8") as f:
            candidates = json.load(f)
        if not candidates:
            print("   ⚠️ [Verifier] no candidates in file.")
            return []
        vod_path = candidates[0].get("source_vod", "")
        return self._verify_list(candidates, vod_path)
