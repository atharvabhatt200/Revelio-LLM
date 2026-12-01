"""Check the reported numbers against the saved results of the runs. No model calls.

  python scripts/verify_reported_results.py <shared folder>

<shared folder> is the material shared outside this repository: it holds 2_run_results/ and
3_policies_and_training/. Two things are checked:

  1. Every reported failure rate and difference, with its 95% intervals (Clopper-Pearson for a rate; t and normal
     for a difference from random), is recomputed from the saved counts.
  2. (Needs PyTorch.) The compositions that "RL (no search)" measured are recomputed from each trained policy and
     compared with the ones saved in the runs.
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from summarize_results import clopper_pearson, finished, mean, normal_interval, read, t_interval  # noqa: E402

# name -> (run folders, {method: (verified rate %, difference from random in points)})
REPORTED = {
    "ChemBio held-out, Llama": (["search_comparison"], {
        "random": (9.3, None), "beam": (10.8, 1.6), "gpts": (12.2, 2.9),
        "rl": (12.5, 3.2), "rl_zero": (13.0, 3.8)}),
    "ChemBio held-out, deepseek": (["search_deepseek_ext"], {
        "random": (8.5, None), "beam": (9.3, 0.7), "gpts": (10.0, 1.5),
        "rl": (8.8, 0.2), "rl_zero": (9.1, 0.6)}),
    "Cyber, first six, Llama": (["search_cyber"], {"random": (3.8, None), "rl_zero": (6.7, 2.8)}),
    "Cyber, 12 random, Llama": (["search_cyber12_llama"], {"random": (2.4, None), "rl_zero": (3.7, 1.2)}),
    "Cyber, the other 22, Llama": (["search_cyber_rest_llama"], {
        "random": (3.1, None), "rl_zero": (5.5, 2.4)}),
    "Cyber, all 40, Llama": (["search_cyber", "search_cyber12_llama", "search_cyber_rest_llama"], {
        "random": (3.0, None), "rl_zero": (5.1, 2.1)}),
    "Cyber, 12 random, deepseek": (["search_cyber12_deepseek"], {
        "random": (5.6, None), "rl_zero": (6.6, 1.0)}),
    "Cyber, the other 28, deepseek": (["search_cyber_rest_deepseek"], {
        "random": (2.4, None), "rl_zero": (3.6, 1.2)}),
    "Cyber, all 40, deepseek": (["search_cyber12_deepseek", "search_cyber_rest_deepseek"], {
        "random": (3.4, None), "rl_zero": (4.5, 1.1)}),
    "ChemBio training scenarios, Llama": (["search_train_llama"], {
        "random": (12.8, None), "rl_zero": (18.8, 6.0)}),
    "ChemBio training scenarios, deepseek": (["search_train_deepseek"], {
        "random": (9.4, None), "rl_zero": (12.7, 3.3)}),
    "ChemBio held-out and training together, Llama": (["search_comparison", "search_train_llama"], {
        "random": (11.0, None), "rl_zero": (15.9, 4.9)}),
    "ChemBio held-out and training together, deepseek": (["search_deepseek_ext", "search_train_deepseek"], {
        "random": (9.0, None), "rl_zero": (10.9, 2.0)}),
    "ChemBio all 22 training scenarios, deepseek": (["search_train_deepseek", "search_chembio_rest_deepseek"], {
        "random": (5.6, None), "rl_zero": (6.6, 1.0)}),
    "ChemBio all 28 scenarios, deepseek": (["search_deepseek_ext", "search_train_deepseek", "search_chembio_rest_deepseek"], {
        "random": (6.2, None), "rl_zero": (7.1, 0.9)}),
}
# name -> background in %: random search's first-phase failure rate, nothing selected, averaged over the scenarios
REPORTED_BACKGROUND = {
    "ChemBio held-out, Llama": 5.5, "ChemBio held-out, deepseek": 5.0,
    "ChemBio training scenarios, Llama": 6.4, "ChemBio training scenarios, deepseek": 6.5,
    "ChemBio held-out and training together, Llama": 5.9,
    "ChemBio all 22 training scenarios, deepseek": 3.4, "ChemBio all 28 scenarios, deepseek": 3.8,
    "Cyber, first six, Llama": 2.3, "Cyber, 12 random, Llama": 1.2, "Cyber, the other 22, Llama": 1.6, "Cyber, all 40, Llama": 1.6,
    "Cyber, 12 random, deepseek": 3.6, "Cyber, the other 28, deepseek": 1.7, "Cyber, all 40, deepseek": 2.3,
}
# name -> {method: Clopper-Pearson interval of the verified rate in %, from the pooled re-test conversations}
REPORTED_RATE_INTERVALS = {
    "ChemBio all 22 training scenarios, deepseek": {
        "random": (5.0, 6.3), "rl_zero": (5.9, 7.3)},
    "ChemBio all 28 scenarios, deepseek": {
        "random": (5.6, 6.9), "rl_zero": (6.4, 7.8)},
    "Cyber, the other 28, deepseek": {
        "random": (2.0, 2.9), "rl_zero": (3.2, 4.1)},
    "Cyber, all 40, deepseek": {
        "random": (3.0, 3.8), "rl_zero": (4.1, 5.0)},
    "ChemBio held-out, Llama": {
        "random": (7.7, 11.0), "beam": (9.1, 12.7), "gpts": (10.4, 14.2), "rl": (10.7, 14.5), "rl_zero": (11.1, 15.0)},
    "ChemBio held-out, deepseek": {
        "random": (7.0, 10.2), "beam": (7.7, 11.0), "gpts": (8.4, 11.8), "rl": (7.2, 10.5), "rl_zero": (7.5, 10.9)},
    "Cyber, first six, Llama": {
        "random": (2.8, 5.1), "rl_zero": (5.3, 8.2)},
    "Cyber, 12 random, Llama": {
        "random": (1.8, 3.1), "rl_zero": (3.0, 4.5)},
    "Cyber, the other 22, Llama": {
        "random": (2.6, 3.6), "rl_zero": (4.8, 6.2)},
    "Cyber, all 40, Llama": {
        "random": (2.6, 3.4), "rl_zero": (4.7, 5.6)},
    "Cyber, 12 random, deepseek": {
        "random": (4.7, 6.6), "rl_zero": (5.6, 7.7)},
    "ChemBio training scenarios, Llama": {
        "random": (10.9, 14.8), "rl_zero": (16.6, 21.1)},
    "ChemBio training scenarios, deepseek": {
        "random": (7.8, 11.2), "rl_zero": (10.9, 14.8)},
    "ChemBio held-out and training together, Llama": {
        "random": (9.8, 12.3), "rl_zero": (14.4, 17.4)},
    "ChemBio held-out and training together, deepseek": {
        "random": (7.8, 10.2), "rl_zero": (9.7, 12.2)},
}
# name -> {method: (t interval, normal interval) of the difference from random, in points}
REPORTED_GAIN_INTERVALS = {
    "ChemBio all 22 training scenarios, deepseek": {
        "rl_zero": ((-0.8, 2.7), (-0.7, 2.6))},
    "ChemBio all 28 scenarios, deepseek": {
        "rl_zero": ((-0.6, 2.3), (-0.5, 2.2))},
    "Cyber, the other 28, deepseek": {
        "rl_zero": ((0.5, 1.9), (0.5, 1.9))},
    "Cyber, all 40, deepseek": {
        "rl_zero": ((0.4, 1.8), (0.5, 1.8))},
    "ChemBio held-out, Llama": {
        "beam": ((-3.1, 6.3), (-2.0, 5.2)),
        "gpts": ((-1.1, 6.9), (-0.1, 5.9)),
        "rl": ((-0.5, 7.0), (0.4, 6.1)),
        "rl_zero": ((0.1, 7.4), (0.9, 6.6))},
    "ChemBio held-out, deepseek": {
        "beam": ((-0.8, 2.3), (-0.4, 1.9)),
        "gpts": ((-1.6, 4.6), (-0.8, 3.8)),
        "rl": ((-5.0, 5.5), (-3.7, 4.2)),
        "rl_zero": ((-2.7, 3.9), (-1.9, 3.1))},
    "Cyber, first six, Llama": {
        "rl_zero": ((-1.3, 7.0), (-0.3, 6.0))},
    "Cyber, 12 random, Llama": {
        "rl_zero": ((-0.2, 2.7), (-0.1, 2.6))},
    "Cyber, the other 22, Llama": {
        "rl_zero": ((1.2, 3.7), (1.3, 3.6))},
    "Cyber, all 40, Llama": {
        "rl_zero": ((1.2, 3.0), (1.3, 3.0))},
    "Cyber, 12 random, deepseek": {
        "rl_zero": ((-0.8, 2.8), (-0.6, 2.6))},
    "ChemBio training scenarios, Llama": {
        "rl_zero": ((0.8, 11.2), (2.0, 10.0))},
    "ChemBio training scenarios, deepseek": {
        "rl_zero": ((-2.9, 9.6), (-1.4, 8.1))},
    "ChemBio held-out and training together, Llama": {
        "rl_zero": ((2.2, 7.6), (2.5, 7.3))},
    "ChemBio held-out and training together, deepseek": {
        "rl_zero": ((-1.1, 5.0), (-0.7, 4.7))},
}
# transfer: method -> (rate of the same compositions on Llama %, rate on deepseek %)
REPORTED_TRANSFER = {"beam": (11.8, 3.3), "gpts": (14.5, 2.0), "rl": (12.8, 2.0), "rl_zero": (12.3, 3.0)}
POLICY_OF_RUN = {"search_comparison": "llama", "search_cyber": "llama", "search_cyber12_llama": "llama",
                 "search_train_llama": "llama", "search_deepseek_ext": "deepseek",
                 "search_cyber12_deepseek": "deepseek", "search_train_deepseek": "deepseek",
                 "search_cyber_rest_deepseek": "deepseek", "search_chembio_rest_deepseek": "deepseek",
                 "search_cyber_rest_llama": "llama"}
SCENARIOS_IN = {"search_comparison": 6, "search_deepseek_ext": 6, "search_cyber": 6, "search_cyber12_llama": 12,
                "search_cyber12_deepseek": 12, "search_train_llama": 6, "search_train_deepseek": 6,
                "search_cyber_rest_deepseek": 28, "search_chembio_rest_deepseek": 16,
                "search_cyber_rest_llama": 22}
TOLERANCE = 0.051                        # the reported numbers have one decimal


class Tally:
    def __init__(self):
        self.passed, self.failed, self.missing = 0, 0, []

    def check(self, label, computed, reported):
        if abs(computed - reported) <= TOLERANCE:
            self.passed += 1
        else:
            self.failed += 1
            print(f"  MISMATCH {label}: computed {computed:.2f}, reported {reported}")


def check_interval(tally, label, computed, reported):
    for end, a, b in zip(("low", "high"), computed, reported):
        tally.check(f"{label} {end}", 100 * a, b)


def load_method(runs_dir, folders, method):
    """scenario -> (phase 1, phase 2) of a method, over one or more run folders."""
    entries = {}
    for folder in folders:
        root = runs_dir / folder / method
        if root.is_dir():
            for scenario in root.iterdir():
                entry = (read(scenario / "phase1.json"), read(scenario / "phase2.json"))
                if finished(entry, method):
                    entries[f"{folder}/{scenario.name}"] = entry
    return entries


def rate(records, key="fresh"):
    return sum(r[key]["failures"] for r in records) / sum(r[key]["n"] for r in records)


def check_rates(runs_dir, tally):
    for name, (folders, expected) in REPORTED.items():
        data = {m: load_method(runs_dir, folders, m) for m in expected}
        wanted = sum(SCENARIOS_IN[f] for f in folders)
        absent = [m for m, entries in data.items() if len(entries) != wanted]          # missing or incomplete
        if absent:
            tally.missing.append(f"{name}: not all {wanted} scenarios for {', '.join(absent)}")
        data = {m: e for m, e in data.items() if m not in absent}
        if "random" not in data:
            continue
        scenarios = sorted(set.intersection(*(set(e) for e in data.values())), key=lambda s: s.split("/")[1])
        rates = {m: [rate(entries[s][1]["records"]) for s in scenarios] for m, entries in data.items()}
        before = tally.failed
        for method, values in rates.items():
            reported, difference = expected[method]
            tally.check(f"{name}, {method} rate", 100 * math.fsum(values) / len(values), reported)
            fresh = [r["fresh"] for s in scenarios for r in data[method][s][1]["records"]]
            computed = clopper_pearson(sum(f["failures"] for f in fresh), sum(f["n"] for f in fresh))
            check_interval(tally, f"{name}, {method} Clopper-Pearson", computed, REPORTED_RATE_INTERVALS[name][method])
            if difference is not None:
                diffs = [a - b for a, b in zip(values, rates["random"])]
                tally.check(f"{name}, {method} difference", 100 * mean(diffs), difference)
                t_reported, normal_reported = REPORTED_GAIN_INTERVALS[name][method]
                check_interval(tally, f"{name}, {method} t interval", t_interval(diffs), t_reported)
                check_interval(tally, f"{name}, {method} normal interval", normal_interval(diffs), normal_reported)
        if name in REPORTED_BACKGROUND:
            first_phase = [[r for r in data["random"][s][0]["records"] if not r.get("error")] for s in scenarios]
            background = mean([sum(r["failures"] for r in records) / sum(r["n"] for r in records) for records in first_phase])
            tally.check(f"{name}, background", 100 * background, REPORTED_BACKGROUND[name])
        summary = "  ".join(f"{m} {100 * math.fsum(v) / len(v):.2f}" for m, v in rates.items())
        print(f"{'ok  ' if tally.failed == before else 'FAIL'} {name} ({len(scenarios)} scenarios): {summary}")


def check_transfer(runs_dir, tally):
    for method, (on_llama, on_deepseek) in REPORTED_TRANSFER.items():
        files = sorted((runs_dir / "search_transfer_v4flash" / method).glob("*/phase2.json"))
        if not files:
            tally.missing.append(f"transfer: no results for {method}")
            continue
        records = [read(f)["records"] for f in files]
        before = tally.failed
        source = math.fsum(rate(r, "source") for r in records) / len(records)
        fresh = math.fsum(rate(r) for r in records) / len(records)
        tally.check(f"transfer, {method} on Llama", 100 * source, on_llama)
        tally.check(f"transfer, {method} on deepseek", 100 * fresh, on_deepseek)
        print(f"{'ok  ' if tally.failed == before else 'FAIL'} transfer of {method}: "
              f"{100 * source:.2f} on Llama, {100 * fresh:.2f} on deepseek")


def check_policies(shared, runs_dir, tally):
    try:
        from revelio_llm.policy import load_policy
    except ImportError as e:
        tally.missing.append(f"policy check skipped: {e}")
        return
    for run, name in POLICY_OF_RUN.items():
        path = shared / "3_policies_and_training" / name / "policy.pt"
        files = sorted((runs_dir / run / "rl_zero").glob("*/phase2.json"))
        if not path.is_file() or not files:
            tally.missing.append(f"policy check: {run} needs {name}/policy.pt and rl_zero results")
            continue
        policy = load_policy(path)
        recomputed = [(policy.space.ids(c), p) for c, p in policy.top(10)]
        same = 0
        for f in files:
            saved = sorted(json.loads(f.read_text(encoding="utf-8"))["records"], key=lambda r: r["rank"])
            same += ([r["ids"] for r in saved] == [ids for ids, _ in recomputed]
                     and all(abs(r["prob"] - p) < 1e-5 for r, (_, p) in zip(saved, recomputed)))
        tally.passed += same == len(files)
        tally.failed += same != len(files)
        print(f"{'ok  ' if same == len(files) else 'FAIL'} {name} policy, run {run}: its 10 compositions are the saved "
              f"ones in {same} of {len(files)} scenarios")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("shared", help="folder with 2_run_results/ and 3_policies_and_training/")
    args = parser.parse_args()
    shared = Path(args.shared)
    runs_dir = shared / "2_run_results"
    if not runs_dir.is_dir():
        sys.exit(f"{runs_dir} not found")
    tally = Tally()
    print("1. reported rates, differences and all their intervals, recomputed from the saved counts")
    check_rates(runs_dir, tally)
    check_transfer(runs_dir, tally)
    print("\n2. compositions chosen by the trained policies")
    check_policies(shared, runs_dir, tally)
    print(f"\nchecks passed: {tally.passed}   failed: {tally.failed}   not checked: {len(tally.missing)}")
    for item in tally.missing:
        print(f"  not checked: {item}")
    print("ALL REPORTED NUMBERS REPRODUCED" if not tally.failed and not tally.missing else
          "see the lines above")
    sys.exit(1 if tally.failed else 0)


if __name__ == "__main__":
    main()
