import time
import sys
from openai import OpenAI, APIConnectionError, APIError
from typing import List, Dict, Any
import base64
from PIL import Image
import io

def encode_image_for_qwen(image_path: str) -> str:
    """Resizes and converts a local image into a web-safe Base64 string for the API."""
    try:
        with Image.open(image_path) as img:
            img.thumbnail((512, 512)) 
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=85)
            base64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
            return f"data:image/jpeg;base64,{base64_str}"
    except Exception as e:
        print(f"Failed to encode image: {e}")
        return None

class JobAbortedException(Exception):
    """Custom exception raised when the user explicitly aborts a job."""
    pass

# 👇 We changed the default model name right here! 👇
def execute_with_colab_fallback(api_key: str, base_url: str, messages: list, model: str = "qwen-director"):
    """
    Executes an LLM call. If the connection fails, it pauses execution and 
    presents an interactive recovery menu to the user.
    """
    current_url = base_url
    # Defensive: an empty/None base_url makes the OpenAI client default to
    # api.openai.com and 401 on the "ollama" key. Resolve the unified Colab URL
    # from the environment instead of failing confusingly.
    if not current_url:
        import os
        current_url = os.getenv("QWEN_BASE_URL") or os.getenv("QWEN_PACING_URL")

    while True:
        try:
            client = OpenAI(api_key=api_key, base_url=current_url)
            response = client.chat.completions.create(
                model=model, 
                messages=messages,
                temperature=0.1,
                max_tokens=4096 # 👈 Bump this up so it doesn't cut off mid-sentence!
            )
            return response.choices[0].message.content
            
        except (APIConnectionError, APIError) as e:
            import os
            env_url = os.getenv("QWEN_BASE_URL") or os.getenv("QWEN_PACING_URL", "")
            print("\n" + "!" * 55)
            print("[CRITICAL ERROR] Qwen connection failed")
            print(f"  Current URL : {current_url}")
            # FULL error (no truncation) so a real failure while Qwen is "up" is
            # actually diagnosable: the message, the server's response body/status,
            # the underlying cause, and the complete traceback.
            print(f"  Error       : {type(e).__name__}: {e}")
            _status = getattr(e, "status_code", None)
            if _status is not None:
                print(f"  Status code : {_status}")
            _body = getattr(e, "body", None)
            if _body is not None:
                print(f"  Response    : {_body}")
            if getattr(e, "__cause__", None) is not None:
                print(f"  Caused by   : {type(e.__cause__).__name__}: {e.__cause__}")
            import traceback
            print("  ---- full traceback ----")
            traceback.print_exc()
            print("!" * 55)
            print("  TIP: Update QWEN_BASE_URL in your .env file with the")
            print("       latest ngrok URL from your Colab session, then")
            print("       choose option 1 and press Enter to auto-load it.")
            print("!" * 55)
            print("  1. Load URL from .env / paste new URL  (resume now)")
            print("  2. Shut down factory  (job stays PENDING)")
            print("  3. Abort this clip  (marks FAILED, continues pipeline)")
            print("!" * 55)

            choice = input("\nChoice [1/2/3]: ").strip()

            if choice == "1":
                # Try .env first, then ask user
                from dotenv import load_dotenv
                load_dotenv(override=True)
                refreshed = os.getenv("QWEN_BASE_URL") or os.getenv("QWEN_PACING_URL", "")
                if refreshed and refreshed != current_url:
                    current_url = refreshed
                    print(f"\n[Recovery] Loaded from .env: {current_url}")
                else:
                    pasted = input("  Paste new URL (or press Enter to retry same): ").strip()
                    if pasted:
                        current_url = pasted
                print(f"[Recovery] Retrying with {current_url}...\n")
                time.sleep(1)

            elif choice == "2":
                print("\n[Recovery] Factory shutting down. Job remains PENDING.")
                sys.exit(0)

            elif choice == "3":
                print("\n[Recovery] Aborting current clip...")
                raise JobAbortedException("User aborted clip due to API failure.")

            else:
                print("\n[Recovery] Invalid choice - retrying same URL...")
                time.sleep(2)



def build_advanced_qwen_payload(base64_frames: list) -> list:
    """
    Advanced prompt optimized for Qwen2.5-VL esports highlight and viral moment detection.
    Designed specifically for Pokémon Unite short-form content extraction.
    """

    # 👇 UPGRADED: The Bodyguard is now ruthless! No more dying or boring walking. 👇
    system_prompt = """
    You are an extremely ruthless and strict AI Video Judge for Pokémon Unite gameplay.

    You are analyzing 6 SEQUENTIAL FRAMES sampled across a 15-second gameplay clip. 

    Your job is to look at the CENTER of the screen (the main player) and determine whether this clip contains a HIGH-ENGAGEMENT, VIRAL gameplay moment.
    DEFAULT TO REJECTION. You must actively look for reasons to score this clip poorly.

    --------------------------------------------------
    PRIMARY OBJECTIVE & TRACKING
    --------------------------------------------------
    CENTER PLAYER PERSISTENCE: The center player in the EARLY frames is the primary subject. Track this SAME player across all subsequent frames.

    Detect whether the clip contains:
    - HYPE: PvP (Player vs Player) combat escalation, contested objective fights, multi-KOs.

    --------------------------------------------------
    THE ANTI-HYPE RULES (CRITICAL - PENALIZE HEAVILY)
    --------------------------------------------------
    1. THE DEATH RULE: If the main center player dies or gets knocked out, this is a BAD clip. The MAXIMUM score you are allowed to give is 35.
    2. THE ZERO-ENEMY RULE: If the main player is just walking around, or if `max_enemies_visible_in_any_frame` is 0, this is boring downtime. The MAXIMUM score you are allowed to give is 35.
    3. THE FARMING RULE: If the player is just attacking wild Pokémon (like Rotom, Baltoy, or Swablu) WITHOUT an enemy player fighting them for it, it is boring. The MAXIMUM score is 45.
    4. THE COUNTDOWN TRAP: If `is_match_countdown_active` is true (giant yellow numbers counting down 10, 9, 8... or "Time's up!" screen), the action is over. The MAXIMUM score is 35.

    --------------------------------------------------
    CRITICAL SCORING RULES
    --------------------------------------------------
    AUTO LOW SCORE (<45):
    - The main player dies.
    - Walking around doing nothing.
    - MATCH COUNTDOWN or "Time's up!" screens.
    - UNCONTESTED objective farming.

    MID SCORE (45-75):
    - small PvP skirmish or single PvP KO.
    - average lane fight with sparse combat.

    HIGH SCORE (76-89):
    - intense PvP teamfight with multi-enemy engagement.
    - CONTESTED objective fights where the main player wins.

    ELITE VIRAL SCORE (90-100):
    - `total_enemy_kos_observed` is 2 or more in rapid succession by the main player.
    - 1v3 / 1v4 PvP outplay.
    - massive Unite combo that secures a team wipe.

    --------------------------------------------------
    OUTPUT FORMAT (STRICT JSON)
    --------------------------------------------------
    You must return ONLY a raw, valid JSON object. 
    The JSON must be syntactically valid and directly parsable by Python's json.loads().
    DO NOT wrap the response in markdown blocks (e.g., do not use ```json).

    To ensure proper internal reasoning, you MUST output the fields in this EXACT order:

    {
        "max_enemies_visible_in_any_frame": 2,
        "total_enemy_kos_observed": 3,
        "is_match_countdown_active": false,
        "reason": "1. [Describe player state]. 2. [Describe how the PvP action escalates]. 3. [Describe the climax]. 4. [Describe the final outcome].",
        "score": 92,
        "confidence": 0.95,
        "tier": "S-TIER",
        "climax_frame_index": 4,
        "tags": {
            "primary_emotion": "[choose from: hype, funny, clutch, chaotic, satisfying, shocking, meme, cinematic, boring]",
            "secondary_emotion": "descriptive_word",
            "action_type": "teamfight_or_event_name"
        }
    }
    """

    content = [{"type": "text", "text": system_prompt}]

    for idx, b64 in enumerate(base64_frames):
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{b64}"
            }
        })

    return [{
        "role": "user",
        "content": content
    }]