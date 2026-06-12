"""
Fusion Scorer - multi-signal candidate selection.

No single signal is ever trusted alone:

    motion   - finds combat/teamfights, but lobby animations also move
    audio    - finds hype/KO stingers, but Discord/music also gets loud
    OCR      - finds KO / GOAL / objective text, but is sparse
    impact   - player-impact combos (KO+score etc.) from clustered OCR
    Qwen     - visual scene understanding; the only signal that can tell
               "real teamfight" from "animated lobby screen"

Every candidate window gets a fused score:

    fused_score = w_motion * motion
                + w_audio  * audio
                + w_ocr    * ocr_bonus
                + w_impact * impact_bonus
                + w_qwen   * qwen_bonus

plus HARD VETOES that no score can override:
    - Qwen classified the window as lobby/menu/loading/result_screen/dead_air
    - Qwen explicitly set approved=false

Accepted candidates are written to data/inputs/fused_candidates.json,
rejections (with explicit reasons) to data/debug/fusion_rejected.json.

Each accepted candidate also carries creative hints for the next stage:
    payoff_ts   - the exact moment of the payoff (meme timing)
    mood_hint   - hype / funny / sad / tense / neutral   (music selection)
    meme_vibe   - vibe keywords for meme matching
    story_hint  - one-line description (from impact events / Qwen reason)
"""

import json
import os
from typing import Dict, List, Optional, Tuple

from src.preprocess.colab_ingest import ColabSignals, event_time

INPUTS_DIR = os.path.join("data", "inputs")
DEBUG_DIR = os.path.join("data", "debug")

# Qwen scene classes -> handling
QWEN_REJECT_CLASSES = {
    "lobby_or_menu", "loading", "result_screen", "dead_air",
}
QWEN_PENALTY_CLASSES = {
    "boring_gameplay": -0.6,
}
QWEN_BONUS_CLASSES = {
    "high_action_gameplay": 1.0,
    "clutch": 1.0,
    "teamfight": 0.95,
    "scoring_moment": 0.9,
    "objective_fight": 0.9,
    "panic_escape": 0.8,
    "funny_fail": 0.8,
}

# OCR event_type -> weight (mirrors the Colab classifier weights)
OCR_EVENT_WEIGHTS = {
    "MASSIVE_SCORE": 50, "MAJOR_SCORE": 30, "MULTI_KO": 10,
    "MAJOR_OBJECTIVE": 10, "MINOR_OBJECTIVE": 5, "SCORING": 4,
    "SINGLE_KO": 2, "ACTION_DETECTED": 1, "PLAYER_DEATH": -10,
}

# combo_type -> (mood_hint, meme_vibe)
COMBO_CREATIVE_HINTS = {
    "KO_THEN_SCORE": ("hype", ["clutch", "hype", "win", "destroyed"]),
    "SCORE_THEN_KO": ("hype", ["clutch", "hype", "win"]),
    "MASSIVE_SCORE": ("hype", ["hype", "score", "win", "celebration"]),
    "MAJOR_SCORE": ("hype", ["hype", "score", "win"]),
    "KO_ONLY": ("tense", ["fight", "ko", "battle"]),
    "GENERIC_ACTION": ("neutral", ["action", "gameplay"]),
}


class FusionScorer:
    """Score, rank and gate candidate windows using ALL available signals."""

    def __init__(
        self,
        w_motion: float = 0.22,
        w_audio: float = 0.20,
        w_ocr: float = 0.18,
        w_impact: float = 0.22,
        w_qwen: float = 0.18,
        accept_threshold: float = 35.0,   # fused score 0..100
        top_n: int = 6,
        min_window_sec: float = 12.0,
        max_window_sec: float = 60.0,
    ):
        self.w = {"motion": w_motion, "audio": w_audio, "ocr": w_ocr,
                  "impact": w_impact, "qwen": w_qwen}
        self.accept_threshold = accept_threshold
        self.top_n = top_n
        self.min_window = min_window_sec
        self.max_window = max_window_sec
        os.makedirs(INPUTS_DIR, exist_ok=True)
        os.makedirs(DEBUG_DIR, exist_ok=True)

    # ------------------------------------------------------------ helpers

    @staticmethod
    def _events_in(events: List[Dict], start: float, end: float) -> List[Dict]:
        out = []
        for e in events:
            t = event_time(e)
            if t is not None and start <= t <= end:
                out.append(e)
        return out

    @staticmethod
    def _overlapping_impacts(impacts: List[Dict], start: float, end: float) -> List[Dict]:
        out = []
        for imp in impacts:
            a = imp.get("first_meaning_ts", imp.get("timestamp"))
            b = imp.get("last_meaning_ts", imp.get("timestamp"))
            try:
                a, b = float(a), float(b)
            except (TypeError, ValueError):
                continue
            if a <= end and b >= start:
                out.append(imp)
        return out

    # ----------------------------------------------------- per-signal 0..1

    def _motion_score(self, cand: Dict, signals: ColabSignals) -> float:
        density = min(1.0, float(cand.get("motion_density", 0.0)) / 100.0)
        spikes = self._events_in(signals.motion_events,
                                 cand["start_time"], cand["end_time"])
        window_len = max(1.0, cand["end_time"] - cand["start_time"])
        spike_rate = min(1.0, len(spikes) / (window_len * 0.5))  # ~1 spike / 2s = max
        return 0.7 * density + 0.3 * spike_rate

    def _audio_score(self, cand: Dict, signals: ColabSignals) -> float:
        density = min(1.0, float(cand.get("audio_density", 0.0)) / 100.0)
        spikes = self._events_in(signals.audio_events,
                                 cand["start_time"], cand["end_time"])
        window_len = max(1.0, cand["end_time"] - cand["start_time"])
        spike_rate = min(1.0, len(spikes) / (window_len * 0.4))
        return 0.7 * density + 0.3 * spike_rate

    def _ocr_score(self, cand: Dict, signals: ColabSignals) -> Tuple[float, List[str]]:
        hits = self._events_in(signals.ocr_events,
                               cand["start_time"], cand["end_time"])
        total, labels = 0.0, []
        for e in hits:
            etype = str(e.get("event_type", "")).upper()
            weight = OCR_EVENT_WEIGHTS.get(
                etype, float(e.get("priority_weight", 1)) if etype else 0)
            total += weight
            label = e.get("canonical_text") or etype
            if label:
                labels.append(str(label))
        # also count enrichment-injected ocr_events list on the window itself
        for label in cand.get("ocr_events", []) or []:
            if str(label) not in labels:
                labels.append(str(label))
                total += OCR_EVENT_WEIGHTS.get(
                    {"100_GOAL": "MASSIVE_SCORE", "50_GOAL": "MAJOR_SCORE",
                     "KO": "SINGLE_KO", "PLAYER_DEATH": "PLAYER_DEATH"
                     }.get(str(label).upper(), "ACTION_DETECTED"), 1)
        return max(0.0, min(1.0, total / 60.0)), labels

    def _impact_score(self, cand: Dict, signals: ColabSignals) -> Tuple[float, Optional[Dict]]:
        candidates = self._overlapping_impacts(signals.impact_events,
                                               cand["start_time"], cand["end_time"])
        own = float(cand.get("player_impact_score", 0.0))
        best = None
        best_score = own
        for imp in candidates:
            s = float(imp.get("player_impact_score", 0.0))
            if s >= best_score:
                best_score, best = s, imp
        return max(0.0, min(1.0, best_score / 120.0)), best

    @staticmethod
    def _find_verdict_by_overlap(cand: Dict, signals: ColabSignals,
                                 min_overlap: float = 0.5) -> Optional[Dict]:
        """
        Colab runs sometimes rename windows between passes (e.g.
        VOD_CANDIDATE_007 vs RAW_CANDIDATE_007), so when the window_id lookup
        fails we match the Qwen verdict whose time range overlaps the
        candidate window the most (>=50% of the shorter window).
        """
        cs, ce = cand["start_time"], cand["end_time"]
        best, best_ov = None, 0.0
        for verdict in signals.qwen_verdicts.values():
            try:
                vs = float(verdict.get("start_time"))
                ve = float(verdict.get("end_time"))
            except (TypeError, ValueError):
                continue
            ov = min(ce, ve) - max(cs, vs)
            shortest = max(1e-6, min(ce - cs, ve - vs))
            if ov / shortest > best_ov:
                best_ov, best = ov / shortest, verdict
        return best if best_ov >= min_overlap else None

    def _qwen_score(self, cand: Dict, signals: ColabSignals
                    ) -> Tuple[float, Optional[str], Optional[str]]:
        """Returns (score -1..1, classification, hard_reject_reason)."""
        wid = str(cand.get("window_id", ""))
        verdict = signals.qwen_verdicts.get(wid)
        if verdict is None:
            verdict = self._find_verdict_by_overlap(cand, signals)
        if verdict is None:
            cls = str(cand.get("classification", "")).strip().lower()
            approved = cand.get("approved")
            verdict = {"classification": cls, "approved": approved,
                       "reason": cand.get("reason", "")} if cls or approved is not None else None
        if verdict is None:
            return 0.0, None, None   # no Qwen info: neutral, soft signals decide

        cls = verdict.get("classification") or ""
        if cls in QWEN_REJECT_CLASSES:
            return -1.0, cls, f"Qwen classified window as '{cls}'"
        if verdict.get("approved") is False:
            return -1.0, cls, f"Qwen rejected window: {verdict.get('reason', 'no reason')}"
        if cls in QWEN_PENALTY_CLASSES:
            return QWEN_PENALTY_CLASSES[cls], cls, None
        if cls in QWEN_BONUS_CLASSES:
            return QWEN_BONUS_CLASSES[cls], cls, None
        if verdict.get("approved") is True:
            return 0.7, cls or "approved", None
        return 0.0, cls or None, None

    # ------------------------------------------------------- creative hints

    def _creative_hints(self, cand: Dict, best_impact: Optional[Dict],
                        qwen_cls: Optional[str], signals: ColabSignals) -> Dict:
        start, end = cand["start_time"], cand["end_time"]

        # payoff: impact payoff > loudest audio spike > window peak > 60% mark
        payoff = None
        if best_impact and best_impact.get("payoff_ts") is not None:
            try:
                p = float(best_impact["payoff_ts"])
                if start <= p <= end:
                    payoff = p
            except (TypeError, ValueError):
                pass
        if payoff is None:
            spikes = self._events_in(signals.audio_events, start, end)
            if spikes:
                loudest = max(spikes, key=lambda e: float(e.get("volume", 0) or 0))
                payoff = event_time(loudest)
        if payoff is None and cand.get("peak_time") is not None:
            try:
                p = float(cand["peak_time"])
                payoff = p if start <= p <= end else None
            except (TypeError, ValueError):
                pass
        if payoff is None:
            payoff = start + 0.6 * (end - start)

        combo = (best_impact or {}).get("combo_type",
                                        cand.get("combo_type", "GENERIC_ACTION"))
        mood, vibe = COMBO_CREATIVE_HINTS.get(combo, ("neutral", ["action"]))

        # refine with death + Qwen class
        death = bool((best_impact or {}).get("death_signal",
                                             cand.get("death_signal", False)))
        if qwen_cls == "funny_fail" or (death and combo in ("KO_ONLY", "GENERIC_ACTION")):
            mood, vibe = "funny", ["fail", "funny", "missed", "panic"]
        elif qwen_cls == "panic_escape":
            mood, vibe = "tense", ["panic", "escape", "close"]
        elif qwen_cls in ("clutch", "teamfight") and mood == "neutral":
            mood, vibe = "hype", ["clutch", "fight", "hype"]

        story = (best_impact or {}).get("story_hint") or cand.get("story_hint") \
            or cand.get("reason") or "High-action Pokemon Unite moment"

        return {"payoff_ts": round(float(payoff), 1), "mood_hint": mood,
                "meme_vibe": vibe, "story_hint": str(story)[:240],
                "combo_type": combo}

    # ---------------------------------------------------------------- main

    def score_candidates(self, signals: ColabSignals,
                         source_vod: str = "") -> Dict:
        """Fuse all signals over every candidate window. Returns the report."""
        accepted: List[Dict] = []
        rejected: List[Dict] = []

        for cand in signals.candidates:
            start, end = cand["start_time"], cand["end_time"]
            length = end - start
            entry = {"window_id": cand.get("window_id"),
                     "start_time": start, "end_time": end}

            if not (self.min_window <= length <= self.max_window + 15):
                entry["reject_reason"] = (f"bad window length {length:.0f}s "
                                          f"(need {self.min_window:.0f}-{self.max_window:.0f}s)")
                rejected.append(entry)
                continue

            motion = self._motion_score(cand, signals)
            audio = self._audio_score(cand, signals)
            ocr, ocr_labels = self._ocr_score(cand, signals)
            impact, best_impact = self._impact_score(cand, signals)
            qwen, qwen_cls, hard_reject = self._qwen_score(cand, signals)

            breakdown = {"motion": round(motion, 3), "audio": round(audio, 3),
                         "ocr": round(ocr, 3), "impact": round(impact, 3),
                         "qwen": round(qwen, 3),
                         "qwen_classification": qwen_cls,
                         "ocr_labels": ocr_labels[:12]}
            entry["signal_breakdown"] = breakdown

            # HARD VETO: Qwen says this is not real gameplay
            if hard_reject:
                entry["reject_reason"] = hard_reject
                rejected.append(entry)
                continue

            fused = 100.0 * (
                self.w["motion"] * motion + self.w["audio"] * audio +
                self.w["ocr"] * ocr + self.w["impact"] * impact +
                self.w["qwen"] * max(0.0, qwen)
            )
            fused += 100.0 * self.w["qwen"] * min(0.0, qwen)   # penalties subtract
            fused = round(max(0.0, fused), 1)
            entry["fused_score"] = fused

            # motion/audio peaks alone are NOT approval: require corroboration
            corroborated = (ocr > 0 or impact > 0 or qwen > 0)
            if not corroborated and fused < self.accept_threshold + 20:
                entry["reject_reason"] = ("only motion/audio peaks, no OCR/impact/Qwen "
                                          "corroboration (could be lobby animation or "
                                          "Discord noise)")
                rejected.append(entry)
                continue

            if fused < self.accept_threshold:
                entry["reject_reason"] = (f"fused score {fused} below "
                                          f"threshold {self.accept_threshold}")
                rejected.append(entry)
                continue

            full = dict(cand)
            full.update(entry)
            full.update(self._creative_hints(cand, best_impact, qwen_cls, signals))
            accepted.append(full)

        # rank, de-overlap, cap
        accepted.sort(key=lambda c: c["fused_score"], reverse=True)
        kept: List[Dict] = []
        for c in accepted:
            clash = any(min(c["end_time"], k["end_time"]) -
                        max(c["start_time"], k["start_time"]) > 0.35 *
                        min(c["end_time"] - c["start_time"],
                            k["end_time"] - k["start_time"]) for k in kept)
            if clash:
                rejected.append({"window_id": c.get("window_id"),
                                 "start_time": c["start_time"],
                                 "end_time": c["end_time"],
                                 "fused_score": c["fused_score"],
                                 "reject_reason": "overlaps a higher-scored window"})
                continue
            kept.append(c)
            if len(kept) >= self.top_n:
                break
        kept.sort(key=lambda c: c["start_time"])

        report = {
            "source_vod": source_vod,
            "weights": self.w,
            "accept_threshold": self.accept_threshold,
            "accepted": kept,
            "rejected_count": len(rejected),
        }
        out_path = os.path.join(INPUTS_DIR, "fused_candidates.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        rej_path = os.path.join(DEBUG_DIR, "fusion_rejected.json")
        with open(rej_path, "w", encoding="utf-8") as f:
            json.dump(rejected, f, indent=2)

        print(f"\n🧪 [Fusion] {len(kept)} accepted / {len(rejected)} rejected "
              f"(threshold {self.accept_threshold})")
        for c in kept:
            print(f"   ✅ {c['window_id']}  {c['start_time']:.0f}-{c['end_time']:.0f}s  "
                  f"score={c['fused_score']}  mood={c['mood_hint']}  "
                  f"payoff@{c['payoff_ts']:.0f}s  [{c.get('combo_type')}]")
        print(f"   📝 Accepted -> {out_path}")
        print(f"   🗑️ Rejections (with reasons) -> {rej_path}")
        return report


def load_fused_candidates(inputs_dir: str = INPUTS_DIR) -> List[Dict]:
    """Read back the accepted fused candidates (used by cutter + creative)."""
    p = os.path.join(inputs_dir, "fused_candidates.json")
    if not os.path.exists(p):
        return []
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f).get("accepted", [])
    except Exception:
        return []
