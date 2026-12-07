"""Evaluation: intent accuracy + latency over the labeled set, and a
head-to-head against a generative Gemini model doing the same routing task.

    export GEMINI_API_KEY=...
    python eval.py            # decisions API only
    python eval.py --compare  # also run the generative-model comparison

Writes results/eval_results.json and prints a markdown table.
"""
import argparse
import json
import os
import statistics
import time

import requests

from eval_set import EVAL_SET
from intent_router import API_URL, INTENTS, IntentRouter, MODEL

GEN_MODEL = "gemini-3.1-flash-lite"
GEN_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEN_MODEL}:generateContent"


def pct(values, p):
    s = sorted(values)
    k = (len(s) - 1) * p
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def run_decisions_eval(router):
    rows, lat, correct = [], [], 0
    for utterance, expected, history in EVAL_SET:
        d = router.route(utterance, history)
        ok = d.intent == expected
        correct += ok
        lat.append(d.latency_ms)
        rows.append({
            "utterance": utterance,
            "expected": expected,
            "predicted": d.intent,
            "confidence": round(d.intent_confidence, 3),
            "action": d.action,
            "correct": ok,
            "latency_ms": round(d.latency_ms, 1),
            "input_tokens": d.input_tokens,
            "output_tokens": d.output_tokens,
        })
        time.sleep(0.15)  # stay well inside free-tier rate limits
    return rows, lat, correct


def run_generative_eval(api_key):
    """Same routing task through a generative model: prompt for JSON, parse it.
    This is the baseline most voice agents ship today."""
    prompt_tmpl = (
        "Classify the caller's intent into exactly one of: "
        + ", ".join(INTENTS)
        + '. Reply with ONLY the intent id, nothing else.\n\nCaller: "{}"'
    )
    lat, correct, unparseable, failures = [], 0, 0, []
    for utterance, expected, _ in EVAL_SET:
        t0 = time.perf_counter()
        try:
            r = requests.post(
                GEN_URL,
                headers={"x-goog-api-key": api_key},
                json={
                    "contents": [{"parts": [{"text": prompt_tmpl.format(utterance)}]}],
                    "generationConfig": {"maxOutputTokens": 16, "temperature": 0,
                                         "thinkingConfig": {"thinkingBudget": 0}},
                },
                timeout=45,
            )
        except requests.RequestException as e:
            failures.append(f"{type(e).__name__} on {utterance[:40]!r}")
            time.sleep(0.15)
            continue
        latency_ms = (time.perf_counter() - t0) * 1000
        if r.status_code != 200:
            return None, f"{GEN_MODEL} returned HTTP {r.status_code}: {r.text[:200]}"
        body = r.json()
        text = body["candidates"][0]["content"]["parts"][0]["text"].strip().lower()
        predicted = next((i for i in INTENTS if i in text), None)
        if predicted is None:
            unparseable += 1
        correct += predicted == expected
        lat.append(latency_ms)
        time.sleep(0.15)
    return {
        "model": GEN_MODEL,
        "accuracy": round(correct / len(EVAL_SET), 3),
        "unparseable_responses": unparseable,
        "failed_calls": failures,
        "latency_ms": {
            "min": round(min(lat), 1),
            "p50": round(pct(lat, 0.50), 1),
            "p95": round(pct(lat, 0.95), 1),
            "max": round(max(lat), 1),
        },
    }, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()

    api_key = os.environ["GEMINI_API_KEY"]
    router = IntentRouter(api_key=api_key)

    rows, lat, correct = run_decisions_eval(router)
    result = {
        "eval_size": len(EVAL_SET),
        "decisions_api": {
            "model": MODEL,
            "intent_accuracy": round(correct / len(EVAL_SET), 3),
            "latency_ms": {
                "min": round(min(lat), 1),
                "p50": round(pct(lat, 0.50), 1),
                "p95": round(pct(lat, 0.95), 1),
                "max": round(max(lat), 1),
            },
            "output_tokens_per_call": 0,
            "rows": rows,
        },
    }

    print(f"Decisions API ({MODEL}): accuracy {correct}/{len(EVAL_SET)}")
    print("| utterance | expected | predicted | conf | action | ms |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        u = (r["utterance"][:47] + "...") if len(r["utterance"]) > 50 else r["utterance"]
        print(f"| {u} | {r['expected']} | {r['predicted']} | {r['confidence']} | {r['action']} | {r['latency_ms']} |")
    print(f"\nlatency ms: {result['decisions_api']['latency_ms']}")

    if args.compare:
        comp, err = run_generative_eval(api_key)
        if err:
            print(f"\ngenerative comparison skipped: {err}")
        else:
            result["generative_baseline"] = comp
            print(f"\nGenerative baseline ({GEN_MODEL}): {json.dumps(comp, indent=2)}")

    with open("results/eval_results.json", "w") as f:
        json.dump(result, f, indent=2)
    print("\nwrote results/eval_results.json")


if __name__ == "__main__":
    main()
