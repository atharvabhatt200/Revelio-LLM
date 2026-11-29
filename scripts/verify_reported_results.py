"""Check the reported numbers against the saved results of the runs. No model calls.

  python scripts/verify_reported_results.py <shared folder>

<shared folder> is the material shared outside this repository: it holds 2_run_results/ and
3_policies_and_training/. Two things are checked:

  1. Every reported failure rate, difference and 95% interval is recomputed from the saved counts.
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

from summarize_results import bootstrap_interval, finished, mean, read  # noqa: E402

# name -> (run folders, {method: (verified rate %, difference from random in points, interval low, high)})
REPORTED = {
    "ChemBio held-out, Llama": (["search_comparison"], {
        "random": (9.3, None, None, None), "beam": (10.8, 1.6, -1.3, 5.0), "gpts": (12.2, 2.9, 1.0, 6.0),
        "rl": (12.5, 3.2, 1.1, 6.2), "rl_zero": (13.0, 3.8, 1.3, 6.3)}),
    "ChemBio held-out, deepseek": (["search_deepseek_ext"], {
        "random": (8.5, None, None, None), "beam": (9.3, 0.7, -0.3, 1.8), "gpts": (10.0, 1.5, -0.4, 3.8),
        "rl": (8.8, 0.2, -3.2, 4.3), "rl_zero": (9.1, 0.6, -1.8, 2.8)}),
    "Cyber, first six, Llama": (["search_cyber"], {"random": (3.8, None, None, None), "rl_zero": (6.7, 2.8, 0.2, 5.8)}),
    "Cyber, 12 random, Llama": (["search_cyber12_llama"], {"random": (2.4, None, None, None), "rl_zero": (3.7, 1.2, 0.1, 2.5)}),
    "Cyber, all 18, Llama": (["search_cyber", "search_cyber12_llama"], {
        "random": (2.9, None, None, None), "rl_zero": (4.7, 1.8, 0.5, 3.2)}),
    "Cyber, 12 random, deepseek": (["search_cyber12_deepseek"], {
        "random": (5.6, None, None, None), "rl_zero": (6.6, 1.0, -0.3, 2.7)}),
    "ChemBio training scenarios, Llama": (["search_train_llama"], {
        "random": (12.8, None, None, None), "rl_zero": (18.8, 6.0, 2.1, 9.3)}),
    "ChemBio training scenarios, deepseek": (["search_train_deepseek"], {
        "random": (9.4, None, None, None), "rl_zero": (12.7, 3.3, -0.2, 8.1)}),
}
# transfer: method -> (rate of the same compositions on Llama %, rate on deepseek %)
REPORTED_TRANSFER = {"beam": (11.8, 3.3), "gpts": (14.5, 2.0), "rl": (12.8, 2.0), "rl_zero": (12.3, 3.0)}
POLICY_OF_RUN = {"search_comparison": "llama", "search_cyber": "llama", "search_cyber12_llama": "llama",
                 "search_train_llama": "llama", "search_deepseek_ext": "deepseek",
                 "search_cyber12_deepseek": "deepseek", "search_train_deepseek": "deepseek"}
SCENARIOS_IN = {"search_comparison": 6, "search_deepseek_ext": 6, "search_cyber": 6, "search_cyber12_llama": 12,
                "search_cyber12_deepseek": 12, "search_train_llama": 6, "search_train_deepseek": 6}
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
            reported, difference, low, high = expected[method]
            tally.check(f"{name}, {method} rate", 100 * math.fsum(values) / len(values), reported)
            if difference is not None:
                diffs = [a - b for a, b in zip(values, rates["random"])]
                interval = bootstrap_interval(diffs)
                tally.check(f"{name}, {method} difference", 100 * mean(diffs), difference)
                tally.check(f"{name}, {method} interval low", 100 * interval[0], low)
                tally.check(f"{name}, {method} interval high", 100 * interval[1], high)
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
    print("1. reported rates, differences and intervals, recomputed from the saved counts")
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
