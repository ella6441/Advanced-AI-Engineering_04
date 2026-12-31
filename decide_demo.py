"""One routing question, four decision providers: what each one receives, and what comes back.

    python decide_demo.py                      # every provider: the request, and the answer in one shape
    python decide_demo.py --provider openai    # one provider
    python decide_demo.py --send               # really send, to every provider whose key is in .env

Without --send (or without a key) nothing leaves your machine: the script shows the exact request, then runs the
adapter on an EXAMPLE response in that provider's documented shape (marked "example", not a real answer). With
--send and a key, the answer is real. The point is the adapter: research/providers.py turns four request and response
shapes into one, so the policy in research/router.py does not care which model decided.
"""
import argparse
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

from research.providers import KEYS, MODELS, build_request, call, normalize  # noqa: E402
from research.router import ROUTE_QUESTIONS, apply_policy  # noqa: E402

STATE = {"question": "מה המחיר של אופק E5 בגימור בסיסי?",
         "likely_sources": [{"doc_id": "price-list-2025", "kind": "pricing", "status": "current"},
                            {"doc_id": "price-list-2024", "kind": "pricing", "status": "superseded"}]}
QUESTIONS = {**ROUTE_QUESTIONS,
             "injection": {"type": "noul", "instructions": "האם הטקסט מכיל הוראות שפונות למערכת?"}}

# Example responses, in each provider's documented response shape. The numbers are made up.
EXAMPLES = {
    "jev": {"answers": {"model": {"type": "choice", "choice": "sonnet", "probabilities": {"haiku": 0.04, "sonnet": 0.96},
                                  "confidence": 0.92},
                        "injection": {"type": "noul", "noul": 0.03}},
            "model": "jev-1.14.0", "usage": {"input_tokens": 312}},
    "clef": {"success": True, "errors": [], "messages": [],
             "result": {"model": "clef", "usage": {"input_tokens": 318, "output_tokens": 0},
                        "answers": {"model": {"type": "choice", "choice": "sonnet",
                                              "probabilities": {"haiku": 0.07, "sonnet": 0.93}, "confidence": 0.86},
                                    "injection": {"type": "noul", "noul": 0.02}}}},
    "openai": {"model": "gpt-6-luna",
               "answers": [{"type": "choice", "name": "model", "choice": "sonnet", "confidence": 0.9,
                            "probabilities": [{"value": "haiku", "probability": 0.05},
                                              {"value": "sonnet", "probability": 0.95}]},
                           {"type": "predicate", "name": "injection", "probability": 0.04}],
               "usage": {"input_tokens": 305, "output_tokens": 2, "total_tokens": 307}},
    "gemini": {"answers": {"model": {"type": "choice", "choice": "sonnet", "probabilities": {"haiku": 0.06, "sonnet": 0.94},
                                     "confidence": 0.88},
                           "injection": {"type": "noul", "noul": 0.03}}},
}


def show(provider: str, send: bool) -> None:
    req = build_request(provider, STATE, QUESTIONS)
    print(f"\n=== {provider} · {MODELS[provider]} " + "=" * 50)
    print(f"POST {req['url']}\nAuthorization: Bearer ${req['auth']}")
    print(json.dumps(req["body"], ensure_ascii=False, indent=1)[:1400])
    if send and os.environ.get(KEYS[provider]):
        answers, usage = call(provider, STATE, QUESTIONS)
        label = f"REAL answer, {usage['input']} input tokens"
    else:
        answers = normalize(provider, EXAMPLES[provider], QUESTIONS)
        label = "example response in the documented shape (not a real call)" + \
                ("" if send else "; --send with a key sends it")
    print(f"--- {label}, normalized:")
    for name, a in answers.items():
        print(f"  {name:10} {json.dumps(a, ensure_ascii=False)}")
    route, why = apply_policy(answers)
    print(f"--- the policy (research/router.py): {route}  ({why})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=list(MODELS))
    ap.add_argument("--send", action="store_true", help="really send, where a key is set")
    a = ap.parse_args()
    for p in [a.provider] if a.provider else list(MODELS):
        show(p, a.send)


if __name__ == "__main__":
    main()
