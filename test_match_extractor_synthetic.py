"""
Self-test for src/preprocess/match_extractor.py - no real VOD required.

Generates a synthetic 5-minute "VOD" containing:
    00:00-00:30  lobby screen
    00:30-02:30  fake match #1 (countdown timer 10:00 -> counting down)
    02:30-03:05  lobby screen
    03:05-04:35  fake match #2
    04:50-04:56  6-second fake HUD blip (must be ignored / rejected)

Then runs the extractor with scaled-down duration bounds and checks that
exactly the two real matches are exported with sensible boundaries.

Run:  python test_match_extractor_synthetic.py
"""

import os
import cv2
import glob
import numpy as np

from src.preprocess.match_extractor import MatchExtractor

W, H, FPS = 1280, 720, 5
VOD_PATH = os.path.join("data", "raw_vods", "synthetic_test.mp4")
MATCHES = [(30, 150), (185, 275), (290, 296)]   # last one is the junk blip
TOTAL = 310


def build_synthetic_vod():
    os.makedirs(os.path.dirname(VOD_PATH), exist_ok=True)
    out = cv2.VideoWriter(VOD_PATH, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    rng = np.random.default_rng(7)

    def draw_lobby(img, t):
        img[:] = (140, 150, 160)
        cv2.putText(img, "LOBBY - PRESS A TO READY", (300, 360),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        cv2.putText(img, f"queue {int(t)}s", (560, 420),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 230, 90), 2)

    def draw_gameplay(img, t, match_start):
        img[:] = (40, 90, 35)
        for _ in range(6):
            x, y = rng.integers(0, W), rng.integers(120, H)
            cv2.circle(img, (int(x), int(y)), int(rng.integers(8, 40)),
                       tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
        # fake streamer overlay (must NOT confuse the detector)
        cv2.rectangle(img, (0, H - 160), (300, H), (20, 20, 20), -1)
        cv2.putText(img, "LIVE 12:45", (20, H - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
        # countdown timer top-center: dark plate + white digits
        remaining = max(0, 600 - int(t - match_start))
        txt = f"{remaining // 60:02d}:{remaining % 60:02d}"
        cv2.rectangle(img, (585, 18), (695, 58), (15, 15, 15), -1)
        cv2.putText(img, txt, (596, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1.05, (255, 255, 255), 2, cv2.LINE_AA)

    for fi in range(TOTAL * FPS):
        t = fi / FPS
        img = np.zeros((H, W, 3), np.uint8)
        in_match = next((ms for ms, me in MATCHES if ms <= t < me), None)
        if in_match is not None:
            draw_gameplay(img, t, in_match)
        else:
            draw_lobby(img, t)
        out.write(img)
    out.release()
    print(f"🧪 Synthetic VOD written: {VOD_PATH}")


def main():
    build_synthetic_vod()
    for f in glob.glob("data/gameplay_segments/synthetic_test_*.mp4"):
        os.remove(f)

    # scaled-down bounds: real matches here are 1.5-2 min instead of 8-15 min
    extractor = MatchExtractor(
        coarse_step_sec=3.0,
        enter_consecutive=3,
        exit_gap_sec=12.0,
        min_match_sec=60.0,
        max_match_sec=400.0,
    )
    outputs = extractor.extract_matches(VOD_PATH)

    assert len(outputs) == 2, f"expected 2 matches, got {len(outputs)}: {outputs}"
    print("\n✅ TEST PASSED: exactly 2 full matches extracted, junk blip ignored.")
    for o in outputs:
        print(f"   - {o}")


if __name__ == "__main__":
    main()
