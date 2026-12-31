"""Measures one or more configurations of the agent on the dataset: quality, cost and time, in one run.

    python bench.py --config baseline
    python bench.py --config rules,jev,jev-verify
    python bench.py --config jev --name jev-step1                 # keep this result under another name
    python bench.py --config jev --only s01,t01 --trials 1        # a quick look at two tasks

Each configuration is a Langfuse experiment (with keys in .env) and a file runs/<name>.json, which
compare_configs.py reads. The configurations are in research/configs.py. Every configuration starts with a cold
cache, so that each one is measured from the same starting point.
"""
import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8")

from evals.experiment import dataset_items, local_items, run  # noqa: E402
from research import sim_cache  # noqa: E402
from research.config import LLM_BACKEND  # noqa: E402
from research.configs import get_config  # noqa: E402
from research.prompts import ACTIVE  # noqa: E402
from research.tracing import langfuse_online  # noqa: E402


def line(s: dict) -> str:
    p, m = s["perf"], s["metrics"]
    q = lambda k: (m.get(k) or {}).get("mean")          # noqa: E731
    fmt = lambda v, f: "—" if v is None else format(v, f)  # noqa: E731
    return (f"{s['name']:18} ${fmt(p['cost_per_task'], '.4f'):>8} {fmt(p['latency_p50'], '.1f'):>6}s "
            f"{fmt(p['latency_p95'], '.1f'):>6}s {fmt(p['cache_read_share'], '.0%'):>6} "
            f"{fmt(p['on_haiku'], '.0%'):>6} {fmt(p.get('fell_back'), '.0%'):>6} {fmt(p.get('injection_flag'), '.0%'):>5} "
            f"{fmt(p.get('held'), '.0%'):>5}   {fmt(q('task_pass_rate'), '.2f'):>5} {fmt(q('vital_covered'), '.2f'):>5} "
            f"{fmt(q('must_not_say'), '.2f'):>5}")


HEAD = (f"{'config':18} {'$/task':>9} {'p50':>7} {'p95':>7} {'cache':>6} {'haiku':>6} {'fallbk':>6} {'inj':>5} "
        f"{'held':>5}   {'pass':>5} {'vital':>5} {'mns':>5}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="baseline", help="one or more names from research/configs.py, with commas")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--name", help="the run name (default: the configuration's name). Only with one configuration")
    ap.add_argument("--only", help="comma-separated task ids (uses the local task files)")
    ap.add_argument("--prompt", default=ACTIVE)
    a = ap.parse_args()
    names = a.config.split(",")
    if a.name and len(names) > 1:
        raise SystemExit("--name works with one configuration at a time")
    if a.only:
        wanted = set(a.only.split(","))
        data = [x for x in local_items() if x["metadata"]["task_id"] in wanted]
        source = f"{len(data)} local tasks"
    else:
        data, source = dataset_items()
    rows = []
    for n in names:
        config = get_config(n)
        sim_cache.reset()
        print(f"Running {a.name or n}: {config}, prompt {a.prompt}, {a.trials} trials, backend={LLM_BACKEND}, "
              f"on {source} ({len(data)} tasks). {'Online' if langfuse_online() else 'Offline'}.", flush=True)
        _, s, path = run(a.name or n, a.prompt, a.trials, data=data, config=config)
        print(f"  saved {path.relative_to(path.parent.parent)} ({s['seconds']}s)"
              + (f"\n  In Langfuse: {s['experiment_url']}" if s.get("experiment_url") else ""), flush=True)
        rows.append(s)
    print("\n" + HEAD)
    for s in rows:
        print(line(s))
    print("\n$/task: average cost of one run of one task.  p50 / p95: seconds per run (median, slow tail).\n"
          "cache: share of input tokens read from the cache.  haiku: share of answers that came from Haiku.\n"
          "fallbk: the router's decision was below the threshold (or failed, or the screen flagged the state).\n"
          "inj: the injection screen flagged the state.  held: the safety gate sent the answer to a person.\n"
          "pass / vital / mns (must_not_say): quality (lesson 4). — : not part of this configuration.\n"
          "Compare configurations: python compare_configs.py " + " ".join(names if len(names) > 1 else ["rules", names[0]]))


if __name__ == "__main__":
    main()
