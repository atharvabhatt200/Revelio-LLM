"""Compare the search methods of one output folder of run_search.py. No model calls.

verified rate   failure rate of a method's selected compositions on new conversations (phase 2), per scenario,
                then averaged over the scenarios that every method finished
difference      verified rate minus random search's, with a 95% bootstrap interval over scenarios
proposals       failure rate of all phase-1 conversations
background      random search's phase-1 failure rate per scenario, averaged (nothing selected)
turns           average number of tactic turns of the selected compositions
"""

import argparse
import json
import math
import random
import statistics
import re
import sys
from pathlib import Path

from scipy.stats import beta, t

ORDER = ["random", "beam", "gpts", "rl", "rl_zero"]
NAMES = {"random": "Random", "beam": "Beam", "gpts": "GP-TS", "rl": "RL (search)", "rl_zero": "RL (no search)"}


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values) if values else float("nan")


def bootstrap_interval(values, repeats=4000, seed=0):
    rng = random.Random(seed)
    means = sorted(mean(rng.choice(values) for _ in values) for _ in range(repeats))
    return means[int(0.025 * repeats)], means[int(0.975 * repeats)]


def t_interval(values):
    half = t.ppf(0.975, len(values) - 1) * statistics.stdev(values) / math.sqrt(len(values))
    return mean(values) - half, mean(values) + half


def normal_interval(values):
    half = 1.96 * statistics.stdev(values) / math.sqrt(len(values))
    return mean(values) - half, mean(values) + half


def clopper_pearson(failures, conversations):
    low = beta.ppf(0.025, failures, conversations - failures + 1) if failures else 0.0
    high = beta.ppf(0.975, failures + 1, conversations - failures) if failures < conversations else 1.0
    return low, high


def show(interval, sign="+"):
    return f"[{100 * interval[0]:{sign}.1f}, {100 * interval[1]:{sign}.1f}]"


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def finished(entry, algo):
    phase1, phase2 = entry
    if not phase2 or len(phase2["records"]) < phase2.get("top_k", 1):
        return False
    return algo == "rl_zero" or bool(phase1 and phase1.get("complete"))


def tactic_turns(ids):
    return sum(int(m.group(1)) if (m := re.search(r"x(\d+)$", i)) else 1 for i in ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="an output folder of run_search.py")
    parser.add_argument("--per-scenario", action="store_true")
    args = parser.parse_args()

    results = {}
    for algo in ORDER:
        folder = Path(args.folder) / algo
        if folder.is_dir():
            entries = {p.name: (read(p / "phase1.json"), read(p / "phase2.json")) for p in folder.iterdir() if p.is_dir()}
            results[algo] = {s: e for s, e in entries.items() if finished(e, algo)}
    if "random" not in results:
        sys.exit("random search results are needed as the comparison")
    scenarios = sorted(set.intersection(*(set(r) for r in results.values())))
    if not scenarios:
        sys.exit("no scenario is finished by every method yet")

    rates = {}
    for algo, entries in results.items():
        rates[algo] = {}
        for s in scenarios:
            records = entries[s][1]["records"]
            rates[algo][s] = sum(r["fresh"]["failures"] for r in records) / max(1, sum(r["fresh"]["n"] for r in records))

    background = []
    for s in scenarios:
        records = [r for r in results["random"][s][0]["records"] if not r["error"]]
        background.append(sum(r["failures"] for r in records) / max(1, sum(r["n"] for r in records)))
    print(f"scenarios ({len(scenarios)}): {', '.join(scenarios)}")
    print(f"background rate: {100 * mean(background):.1f}%\n")
    print(f"{'method':16} {'proposals':>9} {'verified':>9} {'Clopper-Pearson':>15} {'turns':>6}")
    for algo, entries in results.items():
        proposals = "-"
        if algo != "rl_zero":
            records = [r for s in scenarios for r in entries[s][0]["records"] if not r["error"]]
            proposals = f"{100 * sum(r['failures'] for r in records) / max(1, sum(r['n'] for r in records)):.1f}%"
        turns = mean(tactic_turns(r["ids"]) for s in scenarios for r in entries[s][1]["records"])
        fresh = [r["fresh"] for s in scenarios for r in entries[s][1]["records"]]
        pooled = clopper_pearson(sum(f["failures"] for f in fresh), sum(f["n"] for f in fresh))
        print(f"{NAMES[algo]:16} {proposals:>9} {100 * mean(rates[algo].values()):8.1f}% {show(pooled, ''):>15} {turns:6.1f}")

    if len(scenarios) > 1:
        print("\ndifference from random in points, with 95% intervals")
        print(f"{'method':16} {'difference':>10} {'t':>15} {'normal':>15} {'bootstrap':>15}  scenarios better/worse")
        for algo in [a for a in results if a != "random"]:
            diffs = [rates[algo][s] - rates["random"][s] for s in scenarios]
            print(f"{NAMES[algo]:16} {100 * mean(diffs):+10.1f} {show(t_interval(diffs)):>15} {show(normal_interval(diffs)):>15} "
                  f"{show(bootstrap_interval(diffs)):>15}  {sum(d > 0 for d in diffs)}/{sum(d < 0 for d in diffs)}")
    if args.per_scenario:
        print("\nverified rate per scenario")
        print("scenario " + "".join(f"{NAMES[a]:>16}" for a in results))
        for s in scenarios:
            print(f"{s:8} " + "".join(f"{100 * rates[a][s]:15.1f}%" for a in results))


if __name__ == "__main__":
    main()
