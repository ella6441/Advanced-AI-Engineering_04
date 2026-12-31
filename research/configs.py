"""The configurations bench.py measures. A configuration is everything about how the agent runs that is not
the prompt: which model, whether the prompt cache is on, and who picks the model.

    python bench.py --config rules,jev
    python bench.py --config jev-sonnet,jev-verify,jev-safe

Add your own: a new entry here, then python bench.py --config <name>. For a threshold sweep without running the
agent, use sweep.py.
"""
from research.pricing import HAIKU, OPUS, SONNET

CONFIGS = {
    # lesson 5
    "baseline": {"model": SONNET, "cache": False, "router": None},
    "cached":   {"model": SONNET, "cache": True,  "router": None},
    "haiku":    {"model": HAIKU,  "cache": True,  "router": None},
    "opus":     {"model": OPUS,   "cache": True,  "router": None},
    "rules":    {"model": None,   "cache": True,  "router": "rules"},      # lesson 5's "routed": regex rules
    "cascade":  {"model": None,   "cache": True,  "router": "cascade"},
    # lesson 6: a decision model routes. threshold: the probability an option needs before the code acts on it
    # alone. fallback: the path below the threshold ("sonnet" or "verify" = Haiku, checked, Sonnet if it fails).
    "jev":        {"model": None, "cache": True, "router": "decision", "threshold": 0.0, "fallback": "sonnet"},
    "jev-sonnet": {"model": None, "cache": True, "router": "decision", "threshold": 0.85, "fallback": "sonnet"},
    "jev-verify": {"model": None, "cache": True, "router": "decision", "threshold": 0.85, "fallback": "verify"},
    # the challenge: the same, plus a safety gate on the answer before it is sent (research/gates.py)
    "jev-safe":   {"model": None, "cache": True, "router": "decision", "threshold": 0.85, "fallback": "verify",
                   "gate": True},
}


def get_config(name: str) -> dict:
    if name not in CONFIGS:
        raise SystemExit(f"no configuration {name!r}. Known: {', '.join(CONFIGS)}")
    return {"name": name, **CONFIGS[name]}

# What runs in production. The gate checks this one; changing it is the change a PR proposes.
ACTIVE = "rules"
