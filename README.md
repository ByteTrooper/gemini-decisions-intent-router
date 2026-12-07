# gemini-decisions-intent-router

An intent router for a voice agent, built on Google's **Gemini Decisions API**
(`gemini-decision-1`, v1beta). One fast API call per caller turn returns
**what the caller wants**, **whether to escalate**, and **how frustrated they
are** as calibrated probabilities. All routing policy stays in plain code.

Docs: <https://aistudio.google.com/docs/decisions-api>

## Why not just ask an LLM?

Voice agents branch on every turn. Doing that with a generative model means
token-by-token decoding plus JSON parsing, both of which add latency to a live
phone call. The Decisions API evaluates typed questions (`noul` yes/no,
`choice`, `score`) in a single prefill pass and returns probabilities with
**zero output tokens**. You branch on floats, not on parsed text.

## How it works

```
caller audio -> STT -> transcript
                            |
                     IntentRouter.route()
                            |
        POST /v1beta/decisions (gemini-decision-1)
        input: serialized conversation (last turns + caller turn)
        questions:
          intent      (choice over 7 handlers)
          is_urgent   (yes/no)
          frustration (score 0-2)
                            |
              policy in plain Python (intent_router.py)
                            |
        route:<handler> | escalate_human | clarify
```

Per call you get an intent, its calibrated confidence, P(urgent), and a
frustration score. The policy:

- caller asked for a human -> `escalate_human`
- `P(urgent) >= 0.8` or frustration >= 1.5 -> `escalate_human`
- intent confidence < 0.6 -> `clarify` (fallback prompt, don't guess)
- otherwise -> `route:<handler>`

Thresholds are constructor args; tune them on your own labeled traffic.

## Quickstart

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...   # free key: https://aistudio.google.com/apikey
python demo.py              # a few example turns, incl. multi-turn
python eval.py --compare    # accuracy + latency vs a generative baseline
```

Free tier covers this demo at no cost; the Decisions API bills shared input
tokens once per request regardless of question count, and output tokens are
always 0. Keep request rates modest on the free tier.

## Measured results (Dec 8, 2026, free tier, Bengaluru -> API)

20 labeled utterances, messy on purpose (hesitations, no punctuation, one
multi-turn pair). Full data in `results/eval_results.json`.

| | accuracy | min | p50 | p95 | max | output tokens |
|---|---|---|---|---|---|---|
| **Decisions API** (`gemini-decision-1`) | 20/20 | 222 ms | 257 ms | 299 ms | 329 ms | 0 |
| Generative baseline (`gemini-3.1-flash-lite`, thinking off) | 20/20 | 586 ms | 1230 ms | 5850 ms | 7477 ms | >=1 |

On this set the Decisions API is ~5x faster at p50 and ~20x at p95, and the
answer needs no parsing. Accuracy is equal here; the eval set is small, so
treat that as a sanity check, not a benchmark.

## Notes and limitations

- The API is Beta on the Gemini Developer API (v1beta) only.
- Conversation history isn't a supported input block; serialize turns as text
  (see `IntentRouter.route`).
- Choice probabilities always distribute across your options, even when none
  fits: keep the `other` catch-all and the confidence gate.
- Treat caller text as untrusted: user-supplied text can argue for its own
  classification. Keep a human or a second check on high-stakes actions.
- The Python SDK path (`client.decisions.create`) needs google-genai >= 3.2;
  this repo calls the REST endpoint directly so it runs on older SDKs.

## Files

- `intent_router.py` - the router and routing policy
- `eval_set.py` - 20 labeled utterances
- `eval.py` - accuracy/latency eval + generative baseline comparison
- `demo.py` - runnable examples
- `results/eval_results.json` - latest measured numbers
