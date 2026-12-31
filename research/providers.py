"""The popular decision models, behind one function: the same questions, each provider's request shape, and the
answers normalized back to one shape.

    from research.providers import call, build_request
    answers, usage = call("clef", state, questions)      # needs the provider's key in .env
    print(build_request("openai", state, questions))     # what would be sent, without sending (python decide_demo.py)

The questions are always written in Jev's shape (a dict: name -> {type, instructions, criteria}), with types
"choice" and "noul". Each adapter translates them:

  provider   endpoint                                                  input key  questions   yes/no type
  jev        POST https://api.typesafe.ai/v1/systemone                 state      dict        noul
  clef       POST .../accounts/{id}/ai/run/@cf/cloudflare/clef         state      dict        noul   (Jev-compatible,
                                                                                                    answers in "result")
  openai     POST https://api.openai.com/v1/decisions (gpt-6-luna)     input      list+name   predicate
  gemini     google-genai: client.decisions.create(gemini-decision-1)  input      dict        noul   (content blocks)

And the answers come back in one shape:
  choice: {"type": "choice", "choice": ..., "probabilities": {option: p}, "confidence": ...}
  noul:   {"type": "noul", "noul": p}
A per-question refusal (OpenAI returns {"type": "refusal"}) becomes None. The caller must treat None as "not
decided": the policy in research/router.py fails closed on it.

Formats from each vendor's docs as of December 2026 (README.md lists the pages). NOT tested against the live APIs by
the course staff: no keys. Gemini's response field names were not in the docs we read; normalize() reads the
Jev-style names and fails loudly if they differ.
"""
import json
import os
import time
import urllib.error
import urllib.request

# dollars per million tokens: (input, output). Check each pricing page before relying on these.
PRICES = {"jev": (0.042, 0.0), "clef": (0.24, 0.0), "clef-flash": (0.038, 0.0), "openai": (0.10, 0.50),
          "gemini": (0.10, 0.0)}
MODELS = {"jev": "jev-1.14.0", "clef": "clef", "openai": "gpt-6-luna", "gemini": "gemini-decision-1"}
KEYS = {"jev": "TYPESAFE_API_KEY", "clef": "CF_API_TOKEN", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}


def _text(state) -> str:
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)


# ---- requests --------------------------------------------------------------------------------------------
def build_request(provider: str, state, questions: dict) -> dict:
    """-> {"url", "headers" (without the secret), "body"}: exactly what would be sent."""
    model = os.environ.get(f"{provider.upper()}_DECISION_MODEL", MODELS[provider])
    if provider == "jev":
        return {"url": "https://api.typesafe.ai/v1/systemone", "auth": KEYS[provider],
                "body": {"model": model, "state": state, "questions": questions}}
    if provider == "clef":
        account = os.environ.get("CF_ACCOUNT_ID", "<CF_ACCOUNT_ID>")
        return {"url": f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/@cf/cloudflare/{model}",
                "auth": KEYS[provider], "body": {"model": model, "state": state, "questions": questions}}
    if provider == "openai":
        qs = []
        for name, q in questions.items():
            if q["type"] == "choice":
                qs.append({"type": "choice", "name": name, "instructions": q["instructions"],
                           "choices": [{"value": o, "description": d} for o, d in q["criteria"].items()]})
            elif q["type"] == "noul":
                qs.append({"type": "predicate", "name": name, "instructions": q["instructions"]})
            else:
                raise ValueError(f"{name}: this adapter translates choice and noul only")
        return {"url": "https://api.openai.com/v1/decisions", "auth": KEYS[provider],
                "body": {"model": model, "input": _text(state), "questions": qs}}
    if provider == "gemini":
        return {"url": "google-genai: client.decisions.create(...)", "auth": KEYS[provider],
                "body": {"model": model, "input": [{"type": "text", "text": _text(state)}], "questions": questions}}
    raise ValueError(f"unknown provider {provider!r}: {', '.join(MODELS)}")


# ---- answers ---------------------------------------------------------------------------------------------
def confidence(probabilities: dict) -> float:
    k = len(probabilities)
    top = max(probabilities.values())
    return round(max(0.0, (top - 1 / k) / (1 - 1 / k)), 4) if k > 1 else 1.0


def normalize(provider: str, data: dict, questions: dict) -> dict:
    """Each provider's response -> {name: answer in the one shape, or None}."""
    if provider == "openai":
        raw = {a.get("name"): a for a in data["answers"]}
        out = {}
        for name, q in questions.items():
            a = raw.get(name)
            if not a or a["type"] == "refusal":
                out[name] = None
            elif a["type"] == "predicate":
                out[name] = {"type": "noul", "noul": a["probability"]}
            else:
                probs = {p["value"]: p["probability"] for p in a["probabilities"]}
                out[name] = {"type": "choice", "choice": a["choice"], "probabilities": probs,
                             "confidence": a.get("confidence", confidence(probs))}
        return out
    answers = data["result"]["answers"] if provider == "clef" and "result" in data else data["answers"]
    out = {}
    for name in questions:
        a = answers.get(name)
        if a and a.get("type") in ("choice", "score") and "confidence" not in a:
            a["confidence"] = confidence(a["probabilities"])
        out[name] = a
    return out


def usage_of(provider: str, data: dict) -> dict:
    u = (data.get("result") or {}).get("usage") if provider == "clef" else data.get("usage")
    u = u or {}
    return {"input": u.get("input_tokens", 0), "output": u.get("output_tokens", 0)}


def cost_usd(provider: str, usage: dict) -> float:
    p_in, p_out = PRICES[provider]
    return round((usage["input"] * p_in + usage["output"] * p_out) / 1e6, 10)


# ---- sending ---------------------------------------------------------------------------------------------
def _post(url: str, key: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:      # 429 / 529 / 503: back off and retry; anything else is a real error
            if e.code in (429, 503, 529) and attempt < 3:
                time.sleep(2 ** attempt)
                continue
            raise


def call(provider: str, state, questions: dict) -> tuple[dict, dict]:
    """Sends the questions to one provider. -> (answers in the one shape, usage {input, output})."""
    key = os.environ.get(KEYS[provider])
    if not key:
        raise SystemExit(f"{provider} needs {KEYS[provider]} in .env")
    req = build_request(provider, state, questions)
    if provider == "gemini":
        from google import genai           # pip install google-genai
        client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
        resp = client.decisions.create(**req["body"])
        data = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
    else:
        data = _post(req["url"], key, req["body"])
    return normalize(provider, data, questions), usage_of(provider, data)
