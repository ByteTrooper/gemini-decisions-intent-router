"""Demo: route a few caller turns, including one multi-turn exchange.

    export GEMINI_API_KEY=...   # free key: https://aistudio.google.com/apikey
    python demo.py
"""
import os

from intent_router import IntentRouter


def main():
    router = IntentRouter(api_key=os.environ["GEMINI_API_KEY"])

    print("== single turns ==")
    for utterance in [
        "you charged my card twice for the same order last week",
        "i need to move my thursday flight to friday morning",
        "get me a real person on the line right now",
        "what time does your office close today",
    ]:
        print(router.route_json(utterance), "\n")

    print("== multi-turn (history serialized as text) ==")
    history = [
        {"role": "caller", "text": "hi, my internet is down again, third time this month"},
        {"role": "agent", "text": "Sorry about that. I can run a line check."},
        {"role": "caller", "text": "you said that last time and nothing happened"},
    ]
    print(router.route_json("forget the line check, this is ridiculous", history))


if __name__ == "__main__":
    main()
