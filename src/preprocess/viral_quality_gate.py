"""
Viral Quality Gate (Stage 5.5) — judge candidates like a human Shorts editor.

The earlier stages (local_analyzer / fusion_scorer) are good at finding
*Pokemon Unite gameplay*. They are NOT good at refusing gameplay that is
technically real but boring for viewers: slow walking, normal rotation,
walking base->lane, farming wild Pokemon, lane-mob clearing, dead setup.

This module is the missing "would a human actually watch this?" layer. For
every candidate window it answers, from the available signals:

    * Why would someone watch this?
    * Is there a clear payoff (KO / score / steal / escape / objective fight)?
    * Is the player FIGHTING enemies or only walking / farming?
    * Are the first 1-2 seconds engaging, or dead setup that must be trimmed?
    * What is the ONE story this clip tells?
    * Does it earn a meme? what music mood fits? how should voice be handled?

It then writes a per-clip AUDIT JSON explaining every accept / reject, and a
ranked list of APPROVED candidates each carrying a concrete creative plan
(recommended trim, payoff timestamp, meme decision, music mood, voice mode)
for the cutter + renderer.

Signals consumed (all optional; the gate degrades gracefully):
    candidate windows  (enriched: combo_type, ko/goal/death signals,
                        player_impact_score, payoff_ts, ocr_events ...)
    ocr_structured_log  (KO / GOAL / 100 / 50 / OBJECTIVE / PLAYER_DEATH)
    audio_hype_log      (per-second loudness spikes -> hype timeline)
    motion_events_log   (per-second chaos spikes   -> action timeline)
    Qwen verdicts       (classification + approved + reason) — the only signal
                        that can truly tell "teamfight" from "lobby animation";
                        when present it OVERRIDES the heuristics.

NOTHING here cuts video. It only decides + explains, so a wrong heuristic can
never leak boring footage past the later HUD gate.
"""

import json
import os
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Story taxonomy (matches the product spec exactly)
# ---------------------------------------------------------------------------

APPROVE_STORIES = {
    "MASSIVE_SCORE", "SCORE_AND_KO", "KO_THEN_SCORE", "TEAMFIGHT",
    "OBJECTIVE_SECURE", "OBJECTIVE_STEAL", "CLUTCH_ESCAPE", "LOW_HP_SURVIVAL",
    "SOLO_OUTPLAY", "COMEBACK", "CHAOTIC_FIGHT", "FUNNY_FAIL",
    "PANIC_SURVIVAL", "ENEMY_MISTAKE", "BASE_DEFENSE",
}
REJECT_STORIES = {
    "NORMAL_FARMING", "NORMAL_ROTATION", "WALKING_TO_LANE",
    "CLEARING_WILD_POKEMON", "GENERIC_GAMEPLAY", "NO_PAYOFF",
}

# Exact rejection labels (spec).
REJ_SLOW_WALK        = "slow_walking_only"
REJ_WILD_FARM        = "wild_pokemon_farming_only"
REJ_ROTATION         = "normal_rotation_only"
REJ_NO_IMPACT        = "no_player_impact"
REJ_NO_PAYOFF        = "no_clear_payoff"
REJ_FIGHT_LATE       = "fight_starts_too_late"
REJ_DEAD_SETUP       = "too_much_dead_setup"
REJ_BORING           = "boring_gameplay"
REJ_WEAK_FIRST2      = "weak_first_two_seconds"
REJ_NO_MEME          = "no_meme_opportunity"
REJ_AUDIO_NO_VISUAL  = "audio_hype_but_no_visual_payoff"
REJ_GENERIC          = "generic_gameplay"

# Memes are only justified by a real emotional trigger.
MEME_STORIES = {
    "FUNNY_FAIL", "ENEMY_MISTAKE", "PANIC_SURVIVAL", "LOW_HP_SURVIVAL",
    "CLUTCH_ESCAPE", "COMEBACK", "OBJECTIVE_STEAL", "CHAOTIC_FIGHT",
}
# Music mood per story (spec mapping; game audio always stays audible).
STORY_MUSIC_MOOD = {
    "CLUTCH_ESCAPE": "tense", "LOW_HP_SURVIVAL": "tense", "PANIC_SURVIVAL": "tense",
    "BASE_DEFENSE": "tense",
    "TEAMFIGHT": "hype", "MASSIVE_SCORE": "hype", "SCORE_AND_KO": "hype",
    "KO_THEN_SCORE": "hype", "OBJECTIVE_SECURE": "hype", "OBJECTIVE_STEAL": "hype",
    "SOLO_OUTPLAY": "hype", "COMEBACK": "hype", "CHAOTIC_FIGHT": "hype",
    "FUNNY_FAIL": "funny", "ENEMY_MISTAKE": "funny",
}

# Qwen classification -> story type (Qwen wins when present).
QWEN_STORY = {
    "clutch": "CLUTCH_ESCAPE",
    "panic_escape": "PANIC_SURVIVAL",
    "funny_fail": "FUNNY_FAIL",
    "teamfight": "TEAMFIGHT",
    "scoring_moment": "MASSIVE_SCORE",
    "objective_fight": "OBJECTIVE_SECURE",
    "high_action_gameplay": "CHAOTIC_FIGHT",
}
QWEN_HARD_REJECT = {"lobby_or_menu", "loading", "result_screen", "dead_air"}
QWEN_SOFT_REJECT = {"boring_gameplay"}

# Tunables (env-overridable for experimentation).
SLOW_WALK_MAX_SEC   = float(os.getenv("VSF_SLOW_WALK_MAX", "4.0"))   # dead lead-in we tolerate before trimming/rejecting
FIRST2_WINDOW_SEC   = 2.0
PRE_PAYOFF_SEC      = float(os.getenv("VSF_PRE_PAYOFF", "4.5"))      # context kept before the payoff
TARGET_CLIP_SEC     = float(os.getenv("VSF_TARGET_CLIP", "13.0"))
MIN_CLIP_SEC        = 8.0


def _f(v, d=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


def _ts(e: Dict) -> Optional[float]:
    for k in ("timestamp", "time", "t", "ts", "second"):
        if k in e:
            try:
                return float(e[k])
            except (TypeError, ValueError):
                continue
    return None


class ViralQualityGate:
    """Human-editor judgment over candidate windows. Decides + explains only."""

    def __init__(
        self,
        inputs_dir: str = os.path.join("data", "inputs"),
        debug_dir: str = os.path.join("data", "debug"),
        top_n: int = 5,
        min_readiness: str = "MEDIUM",   # accept HIGH+MEDIUM, reject LOW
        voice_mode_default: str = os.getenv("VSF_AUDIO_MODE", "reduce_voice"),
    ):
        self.inputs_dir = inputs_dir
        self.debug_dir = debug_dir
        self.audit_dir = os.path.join(debug_dir, "viral_audit")
        self.top_n = top_n
        self.min_readiness = min_readiness.upper()
        self.voice_mode_default = voice_mode_default
        os.makedirs(self.inputs_dir, exist_ok=True)
        os.makedirs(self.audit_dir, exist_ok=True)

        self._motion: List[Dict] = []
        self._audio: List[Dict] = []
        self._ocr: List[Dict] = []
        self._qwen: Dict[str, Dict] = {}

    # ------------------------------------------------------------- loading

    def _load_json(self, name: str) -> list:
        p = os.path.join(self.inputs_dir, name)
        if not os.path.exists(p):
            return []
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def load_signals(self) -> None:
        """Load the raw per-second signal logs + any Qwen verdicts."""
        self._motion = self._load_json("motion_events_log.json")
        self._audio = self._load_json("audio_hype_log.json")
        self._ocr = self._load_json("ocr_structured_log.json")
        # Qwen verdicts (Colab path). Reuse colab_ingest normalization if present.
        try:
            from src.preprocess.colab_ingest import load_colab_signals
            sig = load_colab_signals(self.inputs_dir, verbose=False)
            self._qwen = sig.qwen_verdicts or {}
        except Exception:
            self._qwen = {}

    # ------------------------------------------------------- signal slices

    @staticmethod
    def _events_in(events: List[Dict], s: float, e: float) -> List[Dict]:
        out = []
        for ev in events:
            t = _ts(ev)
            if t is not None and s <= t <= e:
                out.append(ev)
        return out

    def _qwen_for(self, cand: Dict) -> Optional[Dict]:
        """Exact window_id match, else best time-overlap (Colab renames windows)."""
        wid = str(cand.get("window_id", ""))
        if wid in self._qwen:
            return self._qwen[wid]
        cs, ce = _f(cand.get("start_time")), _f(cand.get("end_time"))
        best, best_ov = None, 0.0
        for v in self._qwen.values():
            vs, ve = _f(v.get("start_time"), -1), _f(v.get("end_time"), -1)
            if vs < 0 or ve <= vs:
                continue
            ov = min(ce, ve) - max(cs, vs)
            shortest = max(1e-6, min(ce - cs, ve - vs))
            if ov / shortest > best_ov:
                best_ov, best = ov / shortest, v
        return best if best_ov >= 0.5 else None

    # --------------------------------------------------------- core verdict

    def _payoff_ts(self, cand: Dict, qwen: Optional[Dict] = None) -> Optional[float]:
        """Absolute timestamp of the payoff (KO/score/objective), if any."""
        cs, ce = _f(cand.get("start_time")), _f(cand.get("end_time"))
        # 0) live Qwen payoff (authoritative when present and in-window)
        if qwen and qwen.get("payoff_timestamp") is not None:
            qp = _f(qwen.get("payoff_timestamp"), -1)
            if cs <= qp <= ce:
                return qp
        # 1) impact-enriched payoff
        p = cand.get("payoff_ts")
        if p is not None and cs <= _f(p) <= ce:
            return _f(p)
        # 2) strongest OCR event in window (score > objective > KO)
        rank = {"MASSIVE_SCORE": 5, "MAJOR_SCORE": 4, "MAJOR_OBJECTIVE": 4,
                "MULTI_KO": 3, "MINOR_OBJECTIVE": 3, "SCORING": 2, "SINGLE_KO": 1}
        best_t, best_r = None, -1
        for ev in self._events_in(self._ocr, cs, ce):
            et = str(ev.get("event_type", "")).upper()
            if et == "PLAYER_DEATH":
                continue
            r = rank.get(et, 0)
            if r > best_r:
                best_r, best_t = r, _ts(ev)
        if best_t is not None:
            return best_t
        # 3) loudest audio spike
        spikes = self._events_in(self._audio, cs, ce)
        if spikes:
            loud = max(spikes, key=lambda e: _f(e.get("volume", 0)))
            return _ts(loud)
        return None

    def _slow_walk_seconds(self, cand: Dict, payoff: Optional[float]) -> float:
        """Estimate dead lead-in: time from window start until first real action."""
        cs = _f(cand.get("start_time"))
        firsts = []
        for ev in self._events_in(self._ocr, cs, _f(cand.get("end_time"))):
            if str(ev.get("event_type", "")).upper() != "PLAYER_DEATH":
                firsts.append(_ts(ev))
        m = self._events_in(self._motion, cs, _f(cand.get("end_time")))
        if m:
            firsts.append(min(_ts(x) for x in m))
        if payoff is not None:
            firsts.append(payoff)
        firsts = [t for t in firsts if t is not None]
        if not firsts:
            return round(_f(cand.get("end_time")) - cs, 1)   # whole window is dead
        return round(max(0.0, min(firsts) - cs), 1)

    def _first2_engaging(self, cand: Dict) -> bool:
        """Is there motion or an event in the first ~2s of the (untrimmed) window?"""
        cs = _f(cand.get("start_time"))
        s, e = cs, cs + FIRST2_WINDOW_SEC
        if self._events_in(self._motion, s, e):
            return True
        if self._events_in(self._audio, s, e):
            return True
        if self._events_in(self._ocr, s, e):
            return True
        return False

    def _classify_story(self, cand: Dict, qwen: Optional[Dict]
                        ) -> Tuple[str, str, Optional[str]]:
        """
        Returns (story_type, confidence_source, hard_reject_label_or_None).

        Qwen, when present, overrides the OCR/impact heuristics — it is the only
        signal that can tell a real fight from a lobby animation.
        """
        ocr = {str(x).upper() for x in (cand.get("ocr_events") or [])}
        combo = str(cand.get("combo_type", "")).upper()
        ko = bool(cand.get("ko_signal")) or any("KO" in x for x in ocr)
        goal = bool(cand.get("goal_signal")) or _f(cand.get("goal_value")) > 0
        death = bool(cand.get("death_signal")) or "PLAYER_DEATH" in ocr
        objective = "OBJECTIVE" in ocr or "MAJOR_OBJECTIVE" in ocr
        impact = _f(cand.get("player_impact_score"))
        motion_d = _f(cand.get("motion_density"))
        audio_d = _f(cand.get("audio_density"))

        # --- Qwen-driven (authoritative) ---------------------------------
        qcls = (qwen or {}).get("classification", "") if qwen else ""
        qstory = (qwen or {}).get("story_type") if qwen else None
        if qwen is not None:
            # hard scene rejects (menu / loading / results / dead air) always win
            if qcls in QWEN_HARD_REJECT:
                return "GENERIC_GAMEPLAY", "qwen", REJ_GENERIC
            if qwen.get("approved") is False:
                rej = REJ_BORING
                if qstory in ("NORMAL_FARMING", "CLEARING_WILD_POKEMON"):
                    rej = REJ_WILD_FARM
                elif qstory in ("NORMAL_ROTATION", "WALKING_TO_LANE"):
                    rej = REJ_SLOW_WALK
                elif qwen.get("contains_slow_walking") and not (ko or goal or objective):
                    rej = REJ_SLOW_WALK
                return (qstory or "GENERIC_GAMEPLAY"), "qwen", rej
            # Qwen approved: trust its story_type, but let hard OCR facts refine it
            if qstory in APPROVE_STORIES:
                if goal and ko:
                    return (("KO_THEN_SCORE" if combo == "KO_THEN_SCORE"
                             else "SCORE_AND_KO"), "qwen+ocr", None)
                if goal and qstory not in ("MASSIVE_SCORE", "SCORE_AND_KO", "KO_THEN_SCORE"):
                    return "MASSIVE_SCORE", "qwen+ocr", None
                return qstory, "qwen", None
            if qstory in REJECT_STORIES:
                rej = (REJ_WILD_FARM if qstory in ("NORMAL_FARMING", "CLEARING_WILD_POKEMON")
                       else REJ_GENERIC)
                return qstory, "qwen", rej
            if qcls in QWEN_SOFT_REJECT:
                # Qwen says boring; only rescue it if OCR proves a real payoff.
                if not (ko or goal or objective):
                    return "GENERIC_GAMEPLAY", "qwen", REJ_BORING
            if qcls in QWEN_STORY:
                story = QWEN_STORY[qcls]
                # refine with hard OCR facts
                if goal and ko:
                    story = "KO_THEN_SCORE" if combo == "KO_THEN_SCORE" else "SCORE_AND_KO"
                elif goal and story not in ("MASSIVE_SCORE",):
                    story = "MASSIVE_SCORE"
                return story, "qwen", None

        # --- OCR / impact heuristics (no usable Qwen) --------------------
        if goal and ko:
            return (("KO_THEN_SCORE" if combo == "KO_THEN_SCORE" else "SCORE_AND_KO"),
                    "ocr", None)
        if goal:
            return "MASSIVE_SCORE", "ocr", None
        if objective:
            # secured vs stolen is lost in canonical text; default secure
            return "OBJECTIVE_SECURE", "ocr", None
        if ko and death:
            # KO traded for a death = panic/funny, not a clean win
            return "PANIC_SURVIVAL", "ocr", None
        if ko and motion_d >= 3 and audio_d >= 2:
            return "TEAMFIGHT", "ocr", None
        if ko:
            return "SOLO_OUTPLAY", "ocr", None

        # No KO / score / objective at all -> this is the boring bucket.
        if death:
            return "NO_PAYOFF", "heuristic", REJ_NO_IMPACT
        if audio_d >= 2 and motion_d < 1:
            return "GENERIC_GAMEPLAY", "heuristic", REJ_AUDIO_NO_VISUAL
        if motion_d >= 2:
            # steady motion, no enemy-impact events -> farming / lane clear
            return "CLEARING_WILD_POKEMON", "heuristic", REJ_WILD_FARM
        return "GENERIC_GAMEPLAY", "heuristic", REJ_BORING

    @staticmethod
    def _readiness(story: str, cand: Dict, qwen: Optional[Dict]) -> str:
        impact = _f(cand.get("player_impact_score"))
        goal = _f(cand.get("goal_value")) > 0 or bool(cand.get("goal_signal"))
        qcls = (qwen or {}).get("classification", "")
        if goal or bool(cand.get("score_and_ko_combo")) or impact >= 70 \
                or qcls in ("clutch", "scoring_moment", "objective_fight"):
            return "HIGH"
        if story in APPROVE_STORIES and (bool(cand.get("ko_signal")) or impact >= 30
                                         or qcls in QWEN_STORY):
            return "MEDIUM"
        return "LOW"

    def _meme_decision(self, story: str, cand: Dict, qwen: Optional[Dict]
                       ) -> Tuple[bool, str]:
        death = bool(cand.get("death_signal"))
        qcls = (qwen or {}).get("classification", "")
        # Qwen explicitly judged meme potential for THIS scene — trust it.
        if qwen is not None and qwen.get("meme_opportunity") is not None:
            if qwen.get("meme_opportunity"):
                return True, f"Qwen flagged a meme moment ({story.lower()})"
            return False, "Qwen found no meme-worthy emotional beat — suppressed"
        if story in ("FUNNY_FAIL", "ENEMY_MISTAKE") or qcls == "funny_fail":
            return True, f"comedic trigger ({story.lower()}) — fail/mistake earns a reaction"
        if story in ("PANIC_SURVIVAL", "LOW_HP_SURVIVAL") or qcls == "panic_escape":
            return True, "panic / low-HP survival — tension payoff earns a reaction"
        if story == "CLUTCH_ESCAPE" or qcls == "clutch":
            return True, "clutch escape — unexpected reversal earns a reaction"
        if story in ("OBJECTIVE_STEAL", "COMEBACK"):
            return True, f"{story.lower()} — sudden swing earns a reaction"
        if story == "CHAOTIC_FIGHT" or qcls == "teamfight":
            return True, "teamfight chaos — earns a reaction"
        if death and bool(cand.get("ko_signal")):
            return True, "traded a KO for a death — funny backfire"
        return False, ("no emotional trigger (ordinary score/attack) — meme would be "
                       "random; suppressed")

    def _voice_handling(self, story: str) -> str:
        """
        Default voice plan. The renderer refines this at mix time once it can
        probe the clip: if a separate voice track exists it can fully remove it
        (remove_voice_if_separate_track); otherwise it reduces the mixed voice.
        Tense stories keep more game audio so the announcer/SFX land.
        """
        if self.voice_mode_default in (
                "keep_original", "reduce_voice",
                "remove_voice_if_separate_track", "bgm_over_game_low"):
            return self.voice_mode_default
        return "reduce_voice"

    def _recommend_trim(self, cand: Dict, payoff: Optional[float],
                        slow_walk: float) -> Tuple[float, float, float]:
        """
        First-2-seconds rule: start the clip near the action, not in dead setup.
        Returns (start, end, payoff_abs). Targets ~TARGET_CLIP_SEC with the
        payoff ~PRE_PAYOFF_SEC in (so it lands ~35-40% through the Short).
        """
        cs, ce = _f(cand.get("start_time")), _f(cand.get("end_time"))
        pay = payoff if payoff is not None else cs + 0.6 * (ce - cs)

        start = max(cs, pay - PRE_PAYOFF_SEC)
        # never open on more than a beat of dead walking
        if slow_walk > SLOW_WALK_MAX_SEC and payoff is not None:
            start = max(start, cs + slow_walk - 1.0)
        start = max(0.0, min(start, max(cs, pay - 1.0)))

        end = min(ce, start + TARGET_CLIP_SEC)
        if end - start < MIN_CLIP_SEC:
            end = min(ce, start + MIN_CLIP_SEC)
            start = max(0.0, end - TARGET_CLIP_SEC, cs - 0.0)
            start = max(cs - 0.0, min(start, pay - 0.5))
            start = max(0.0, start)
        return round(start, 2), round(end, 2), round(pay, 2)

    # ------------------------------------------------------------- evaluate

    def evaluate_candidate(self, cand: Dict) -> Dict:
        """Full human-editor verdict + audit for ONE candidate window."""
        clip_id = str(cand.get("window_id") or
                      f"cand_{int(_f(cand.get('start_time')))}")
        cs, ce = _f(cand.get("start_time")), _f(cand.get("end_time"))
        qwen = self._qwen_for(cand)

        payoff = self._payoff_ts(cand, qwen)
        slow_walk = self._slow_walk_seconds(cand, payoff)
        first2_ok = self._first2_engaging(cand)
        story, src, hard_rej = self._classify_story(cand, qwen)

        ko = bool(cand.get("ko_signal")) or any(
            "KO" in str(x).upper() for x in (cand.get("ocr_events") or []))
        goal = bool(cand.get("goal_signal")) or _f(cand.get("goal_value")) > 0
        objective = any("OBJECTIVE" in str(x).upper()
                        for x in (cand.get("ocr_events") or []))

        # Qwen's per-clip vision flags are authoritative when present; OCR facts
        # (text the game drew on screen) can only ADD a payoff, never remove one.
        def _qflag(key, fallback):
            v = (qwen or {}).get(key)
            return bool(v) if v is not None else bool(fallback)

        contains_payoff = _qflag("contains_clear_payoff",
                                 ko or goal or objective) or bool(ko or goal or objective)
        contains_pvp = _qflag("contains_player_vs_player_fight", ko) or bool(ko)
        qwen_slow = (qwen or {}).get("contains_slow_walking")
        qwen_wild = (qwen or {}).get("contains_wild_pokemon_farming")
        wild_farm = (bool(qwen_wild) if qwen_wild is not None
                     else story in ("CLEARING_WILD_POKEMON", "NORMAL_FARMING"))
        wild_farm_sec = round(ce - cs, 1) if wild_farm else 0.0

        readiness = self._readiness(story, cand, qwen)

        # ---- decision ----------------------------------------------------
        approved = True
        reason = None
        if hard_rej:
            approved, reason = False, hard_rej
        elif not contains_payoff:
            approved, reason = False, REJ_NO_PAYOFF
        elif story not in APPROVE_STORIES:
            approved, reason = False, REJ_GENERIC
        elif readiness == "LOW" and self.min_readiness != "LOW":
            approved, reason = False, REJ_BORING
        elif slow_walk > (ce - cs) * 0.6 and slow_walk > SLOW_WALK_MAX_SEC and payoff is None:
            approved, reason = False, REJ_DEAD_SETUP
        # weak first 2s is a TRIM signal, not a reject, IF there is a real payoff
        # to anchor a trimmed start; only reject when we cannot anchor.
        elif not first2_ok and payoff is None:
            approved, reason = False, REJ_WEAK_FIRST2

        rec_start, rec_end, payoff_abs = self._recommend_trim(cand, payoff, slow_walk)
        meme_on, meme_reason = self._meme_decision(story, cand, qwen)
        # music mood: Qwen's read of the scene wins; else the story->mood map
        qmood = (qwen or {}).get("music_mood")
        music_mood = qmood if qmood in ("hype", "tense", "funny", "sad", "neutral") \
            else STORY_MUSIC_MOOD.get(story, "neutral")
        voice = self._voice_handling(story)
        contains_slow_walking = (bool(qwen_slow) if qwen_slow is not None
                                 else slow_walk > SLOW_WALK_MAX_SEC)

        # main problem (for rejects) / final comment
        if approved:
            main_problem = "none"
            final_comment = self._approved_comment(story, cand, payoff_abs)
        else:
            main_problem = reason
            final_comment = self._reject_comment(reason, story, slow_walk, wild_farm)

        audit = {
            "clip_id": clip_id,
            "approved": approved,
            "viral_readiness": readiness,
            "story_type": story,
            "story_source": src,
            "contains_slow_walking": contains_slow_walking,
            "contains_wild_pokemon_farming": wild_farm,
            "contains_player_vs_player_fight": bool(contains_pvp),
            "contains_clear_payoff": bool(contains_payoff),
            "slow_walking_seconds": slow_walk,
            "wild_farming_seconds": wild_farm_sec,
            "payoff_timestamp": payoff_abs if payoff is not None else None,
            "first_two_seconds_engaging": first2_ok,
            "primary_problem": main_problem,
            "rejection_reason": reason,
            "meme_enabled": meme_on if approved else False,
            "meme_reason": meme_reason,
            "music_mood": music_mood,
            "voice_handling": voice,
            "qwen_classification": (qwen or {}).get("classification"),
            "window": {"start": cs, "end": ce},
            "recommended_trim": {"start": rec_start, "end": rec_end,
                                 "payoff_abs": payoff_abs},
            "player_impact_score": _f(cand.get("player_impact_score")),
            "final_comment": final_comment,
        }
        return audit

    @staticmethod
    def _approved_comment(story: str, cand: Dict, payoff_abs: float) -> str:
        nice = story.replace("_", " ").lower()
        return (f"Clear {nice} with a real payoff at ~{payoff_abs:.1f}s "
                f"(impact {int(_f(cand.get('player_impact_score')))}). "
                f"Strong retention moment.")

    @staticmethod
    def _reject_comment(reason: str, story: str, slow_walk: float,
                        wild: bool) -> str:
        if reason == REJ_NO_PAYOFF:
            return ("No KO, score, steal, escape, comeback, objective fight or "
                    "funny fail — technically gameplay but nothing pays off.")
        if reason in (REJ_WILD_FARM,):
            return ("Mostly wild Pokemon farming / lane clearing with no enemy "
                    "fight or payoff right after.")
        if reason == REJ_SLOW_WALK or reason == REJ_DEAD_SETUP:
            return (f"~{slow_walk:.0f}s of slow walking / dead setup before "
                    f"anything happens; no immediate fight to justify it.")
        if reason == REJ_BORING:
            return "Real gameplay but low viral readiness — boring for viewers."
        if reason == REJ_AUDIO_NO_VISUAL:
            return ("Audio got loud (commentary/Discord) but no visual combat "
                    "payoff — likely not an actual fight.")
        if reason == REJ_WEAK_FIRST2:
            return "Weak opening and no payoff to anchor a trimmed start."
        if reason == REJ_NO_IMPACT:
            return "Player death with no compensating KO/score — no positive impact."
        return f"Rejected as {story.replace('_', ' ').lower()} ({reason})."

    # --------------------------------------------------------------- batch

    def evaluate_all(self, candidates: List[Dict], source_vod: str = "") -> Dict:
        """
        Judge every candidate, write per-clip audit JSONs + a combined report,
        and return the ranked APPROVED list (each with a creative plan).
        """
        if not self._ocr and not self._audio and not self._motion and not self._qwen:
            self.load_signals()

        audits: List[Dict] = []
        for cand in candidates:
            audit = self.evaluate_candidate(cand)
            audit["_cand"] = cand   # keep source window for the cutter
            audits.append(audit)
            self._write_audit(audit)

        approved = [a for a in audits if a["approved"]]
        rejected = [a for a in audits if not a["approved"]]

        # rank approved: readiness, then impact, then payoff strength
        rank = {"HIGH": 2, "MEDIUM": 1, "LOW": 0}
        approved.sort(key=lambda a: (rank.get(a["viral_readiness"], 0),
                                     a["player_impact_score"]), reverse=True)

        # de-overlap (keep the stronger of two overlapping windows)
        kept: List[Dict] = []
        for a in approved:
            w = a["window"]
            clash = any(min(w["end"], k["window"]["end"]) -
                        max(w["start"], k["window"]["start"]) >
                        0.4 * min(w["end"] - w["start"],
                                  k["window"]["end"] - k["window"]["start"])
                        for k in kept)
            if not clash:
                kept.append(a)
            if len(kept) >= self.top_n:
                break
        kept.sort(key=lambda a: a["window"]["start"])

        report = {
            "source_vod": source_vod,
            "total": len(audits),
            "approved": len(kept),
            "rejected": len(rejected),
            "min_readiness": self.min_readiness,
            "approved_clips": [self._strip(a) for a in kept],
            "rejected_clips": [self._strip(a) for a in rejected],
        }
        rep_path = os.path.join(self.debug_dir, "viral_quality_report.json")
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        self._print_summary(kept, rejected, rep_path)
        report["_approved_full"] = kept   # internal: carries _cand for the cutter
        return report

    @staticmethod
    def _strip(a: Dict) -> Dict:
        return {k: v for k, v in a.items() if k != "_cand"}

    def _write_audit(self, audit: Dict) -> None:
        cid = "".join(c if c.isalnum() or c in "._-" else "_"
                      for c in str(audit["clip_id"]))
        p = os.path.join(self.audit_dir, f"{cid}.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self._strip(audit), f, indent=2)

    def _print_summary(self, kept: List[Dict], rejected: List[Dict],
                       rep_path: str) -> None:
        print(f"\n🎯 [Viral Gate] {len(kept)} approved / {len(rejected)} rejected")
        for a in kept:
            print(f"   ✅ {a['clip_id']:<22} {a['story_type']:<16} "
                  f"{a['viral_readiness']:<6} meme={'Y' if a['meme_enabled'] else 'n'} "
                  f"music={a['music_mood']:<7} payoff@"
                  f"{a['payoff_timestamp'] if a['payoff_timestamp'] is not None else '-'}")
        for a in rejected[:12]:
            print(f"   ❌ {a['clip_id']:<22} {a['story_type']:<16} "
                  f"-> {a['rejection_reason']}")
        if len(rejected) > 12:
            print(f"   … +{len(rejected) - 12} more rejected")
        print(f"   📝 Audit JSONs -> {self.audit_dir}/  |  report -> {rep_path}")


def evaluate_candidates(candidates: List[Dict], source_vod: str = "",
                        top_n: int = 5) -> Dict:
    """Convenience entry point used by the run scripts."""
    gate = ViralQualityGate(top_n=top_n)
    gate.load_signals()
    return gate.evaluate_all(candidates, source_vod=source_vod)
