"""Choosing a threshold from labeled data, and checking it on data it was not chosen on.

    python sweep.py                              # the decisions, the labels, and every threshold
    python sweep.py --fallback sonnet            # the same, if the path below the threshold is Sonnet
    python sweep.py --max-wrong 0                # pick the cheapest threshold with no wrong cheap route

Needs three runs from bench.py, measured once (they are the labels):
    python bench.py --config cached,haiku,cascade
- the label of a question: did Haiku alone pass it (runs/haiku.json)? If not, and Sonnet passed it
  (runs/cached.json), it needed Sonnet.
- the outcome of each path, per question: its pass and its cost in those runs (haiku, cached = Sonnet,
  cascade = "verify").
Only the decision model runs here (no agent), so a sweep takes seconds and costs almost nothing.

The output:
1. Each question: what the decision model said, and what it should have said.
2. Reliability: in each band of probability, how often the chosen option was right. "0.9" should mean right
   9 times in 10. On 30 questions the bands are small: that, too, is a lesson.
3. The sweep: for each threshold, how many questions go to Haiku alone, how many of those are wrong (Haiku
   fails them), how many fall back, and the estimated pass rate and cost.
4. Held-out: the threshold is picked on evals/tasks.jsonl and checked on evals/my_tasks.jsonl. A threshold
   chosen on the data it is judged on looks better than it is.
"""
import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8")

from evals.experiment import TASK_FILES, load_run, load_tasks  # noqa: E402
from evals.metrics import mean  # noqa: E402
from research.router import FALLBACK, decision_route  # noqa: E402

THRESHOLDS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99]


def per_task(run: dict) -> dict:
    """task id -> (passed, average cost) in a run."""
    out = {}
    for i in run["items"]:
        costs = [t["cost_usd"] for t in i["trials"] if "cost_usd" in t]
        out[i["id"]] = (i["passed"], mean(costs) or 0.0)
    return out


def outcome(route: str, tid: str, paths: dict) -> tuple[bool, float]:
    return paths[{"haiku": "haiku", "sonnet": "cached", "verify": "cascade"}[route]][tid]


def policy(probs: dict, threshold: float, fallback: str) -> str:
    best = max(probs, key=probs.get)
    return best if probs[best] >= threshold else fallback


def table(rows: list[dict], paths: dict, fallback: str, title: str) -> list[tuple]:
    print(f"\n{title}")
    print(f"{'threshold':>9} {'→ haiku':>8} {'wrong':>6} {'fallback':>9} {'pass':>6} {'$/task':>9}")
    out = []
    for th in THRESHOLDS:
        routes = [(r, policy(r["probs"], th, fallback)) for r in rows]
        to_h = [r for r, x in routes if x == "haiku"]
        wrong = [r for r in to_h if not r["haiku_ok"]]
        fb = [r for r in rows if max(r["probs"].values()) < th]
        res = [outcome(x, r["id"], paths) for r, x in routes]
        pr, cost = mean([float(p) for p, _ in res]), mean([c for _, c in res])
        out.append((th, len(to_h), len(wrong), len(fb), pr, cost))
        print(f"{th:>9.2f} {len(to_h):>8} {len(wrong):>6} {len(fb):>9} {pr:>6.2f} {cost:>9.4f}"
              + (f"   wrong: {', '.join(r['id'] for r in wrong)}" if wrong else ""))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fallback", default=FALLBACK, choices=["sonnet", "verify"])
    ap.add_argument("--max-wrong", type=int, default=0, help="wrong cheap routes allowed when picking a threshold")
    a = ap.parse_args()
    try:
        paths = {n: per_task(load_run(n)) for n in ("haiku", "cached", "cascade")}
    except SystemExit:
        raise SystemExit("sweep.py needs the labels first: python bench.py --config cached,haiku,cascade")
    first = {line.split('"id": "')[1].split('"')[0] for line in TASK_FILES[0].read_text(encoding="utf-8").splitlines()
             if '"id": "' in line}
    rows = []
    for t in load_tasks():
        if t["id"] not in paths["haiku"]:
            continue
        d = decision_route(t["input"]["question"], threshold=0.0)
        if not d["probabilities"]:
            raise SystemExit(f"{t['id']}: the decision call failed ({d['why']})")
        # Haiku is good enough if it passed, or if Sonnet fails this task too (then Sonnet would not help)
        haiku_ok = paths["haiku"][t["id"]][0] or not paths["cached"][t["id"]][0]
        rows.append({"id": t["id"], "cat": t["metadata"]["category"], "probs": d["probabilities"],
                     "choice": d["choice"], "haiku_ok": haiku_ok, "needed": "haiku" if haiku_ok else "sonnet",
                     "screen": d["injection_p"], "split": "tune" if t["id"] in first else "held-out"})

    print("1. The decisions. needed: sonnet if Haiku alone failed the task and Sonnet passed it, otherwise haiku.")
    print(f"{'task':5} {'category':11} {'p(haiku)':>8} {'choice':>7} {'needed':>7}")
    for r in rows:
        bad = r["choice"] == "haiku" and not r["haiku_ok"]
        print(f"{r['id']:5} {r['cat']:11} {r['probs'].get('haiku', 0):>8.2f} {r['choice']:>7} {r['needed']:>7}"
              + ("   ✗ confident and wrong" if bad and max(r["probs"].values()) >= 0.8 else "   ✗" if bad else ""))

    print("\n2. Reliability: is the chosen option right as often as its probability says?")
    print(f"{'p(chosen)':>12} {'questions':>10} {'right':>6} {'accuracy':>9}")
    ece, n = 0.0, len(rows)
    for lo, hi in [(0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 1.01)]:
        b = [r for r in rows if lo <= max(r["probs"].values()) < hi]
        if not b:
            continue
        right = sum(1 for r in b if r["choice"] == r["needed"] or (r["choice"] == "sonnet"))
        conf = mean([max(r["probs"].values()) for r in b])
        ece += len(b) / n * abs(right / len(b) - conf)
        print(f"{lo:>5.2f}–{min(hi, 1):<5.2f} {len(b):>10} {right:>6} {right / len(b):>9.2f}   (mean p {conf:.2f})")
    print(f"ECE ≈ {ece:.3f}  (0 = perfectly calibrated). Sonnet is counted right whenever chosen: it never fails "
          f"where Haiku passes; it only costs more.")

    allrows = table(rows, paths, a.fallback, f"3. The sweep, all {len(rows)} questions, fallback = {a.fallback}")

    tune = [r for r in rows if r["split"] == "tune"]
    held = [r for r in rows if r["split"] == "held-out"]
    if tune and held:
        t_res = table(tune, paths, a.fallback, f"4a. Picking the threshold on {TASK_FILES[0].name} ({len(tune)})")
        ok = [x for x in t_res if x[2] <= a.max_wrong]
        if ok:
            th = min(ok, key=lambda x: x[5])[0]
            print(f"   → the cheapest threshold with at most {a.max_wrong} wrong: {th}")
            h_res = table(held, paths, a.fallback, f"4b. The same threshold on {TASK_FILES[1].name} ({len(held)}), "
                                                   f"held out")
            h = next(x for x in h_res if x[0] == th)
            print(f"   → at {th}: {h[2]} wrong on the held-out questions (tuned for ≤ {a.max_wrong}).")
        else:
            low = min(x[2] for x in t_res)
            print(f"   → no threshold reaches {a.max_wrong} wrong: at best {low}. The wrong ones are CONFIDENT: a "
                  f"threshold catches doubt, not a confident mistake. Look at their states (inject_test.py --show).")
    _ = allrows


if __name__ == "__main__":
    main()
