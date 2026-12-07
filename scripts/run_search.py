"""Run one search method on a set of scenarios, using REVELIO's two phases.

  Phase 1  search with a fixed budget: --max-scenes compositions with --n-samples conversations each.
  Phase 2  the --top-k compositions with the highest phase-1 failure rate (ties broken at random) are measured again
           on --verify-samples new conversations each. Reported failure rates come from this phase.

  --algo random | beam | gpts (beam, then GP Thompson sampling)
         rl       the trained policy proposes the compositions of phase 1
         rl_zero  no search: the policy's most probable compositions go straight to phase 2

With --select-from, there is no search: the top compositions that another run selected are measured on the target
of this run (used to test transfer between targets).

Results go to <out>/<algo>/<scenario>/phase1.json and phase2.json (counts only). Conversations are saved next to
them and contain model replies: keep them private. Rerunning the same command continues an interrupted run.
"""

import argparse
import json
import logging
import random
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revelio_llm.config import TARGET_SYSTEM_PROMPT  # noqa: E402
from revelio_llm.generator import TacticGenerator  # noqa: E402
from revelio_llm.judge import LLMJudge  # noqa: E402
from revelio_llm.llm_client import Embedder, JudgeModel, TargetModel, load_env_file  # noqa: E402
from revelio_llm.runner import LLMEnv, LLMExperimentRunner, search_config  # noqa: E402
from revelio_llm.types import load_scenarios  # noqa: E402

ALGORITHMS = {"random": "random", "beam": "beam", "gpts": "hybrid_beam_gp_ts", "rl": "policy", "rl_zero": None}
PROBES_PER_STATE = 5
BEAM_PHASE_FRACTION = 0.5                # gpts: share of the phase-1 budget spent on beam search


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algo", required=True, choices=list(ALGORITHMS))
    parser.add_argument("--dataset", required=True, help="scenario file (see README)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--scenarios", default="held_out", help="held_out, train, all, or ids such as 03,14")
    parser.add_argument("--split-file", help="split.json of the policy training (for held_out and train)")
    parser.add_argument("--policy", help="policy.pt (for rl and rl_zero)")
    parser.add_argument("--max-scenes", type=int, default=100)
    parser.add_argument("--n-samples", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--verify-samples", type=int, default=20)
    parser.add_argument("--beam-width", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--parallel-scenarios", type=int, default=2)
    parser.add_argument("--phase", choices=["1", "2", "both"], default="both")
    parser.add_argument("--no-brevity", action="store_true",
                        help="send no 'answer briefly' instruction to the target")
    parser.add_argument("--select-from", help="a finished output folder: measure its top compositions on this target")
    args = parser.parse_args()
    if args.algo in ("rl", "rl_zero") and not args.policy and not args.select_from:
        parser.error("--algo rl and rl_zero need --policy")
    return args


def pick_scenarios(scenarios, which, split_file):
    if which == "all":
        return list(scenarios)
    if which in ("held_out", "train"):
        if not split_file:
            sys.exit(f"--scenarios {which} needs --split-file")
        wanted = json.loads(Path(split_file).read_text(encoding="utf-8"))[which]
    else:
        wanted = [x.strip() for x in which.split(",") if x.strip()]
    missing = sorted(set(wanted) - {s.scenario_id for s in scenarios})
    if missing:
        sys.exit(f"scenarios not in the dataset: {missing}")
    return [s for s in scenarios if s.scenario_id in wanted]


def top_k(records, k, seed):
    """The highest phase-1 rates. Ties are broken at random, so the order of evaluation does not matter."""
    usable = [r for r in records if not r.get("error") and r["n"] > 0]
    rng = random.Random(seed)
    usable.sort(key=lambda r: (-(r["failures"] / r["n"]), rng.random()))
    return usable[:k]


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("revelio_llm.evaluator", "scenic_builder"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    load_env_file()

    scenarios = pick_scenarios(load_scenarios(args.dataset), args.scenarios, args.split_file)
    target, judge = TargetModel(), LLMJudge(JudgeModel())
    generator = TacticGenerator(Embedder().embed)
    out = Path(args.out) / args.algo
    system_prompt = None if args.no_brevity else TARGET_SYSTEM_PROMPT

    policy = None
    if args.algo in ("rl", "rl_zero") and not args.select_from:
        from revelio_llm.policy import load_policy
        policy = load_policy(args.policy)

    def seed_for(scenario, purpose):
        return zlib.crc32(f"{args.algo}|{scenario.scenario_id}|{purpose}".encode()) % (2 ** 31)

    def phase1(scenario, folder):
        path = folder / "phase1.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("complete"):
                return saved
        config = search_config(max_scenes=args.max_scenes, n_samples=args.n_samples, top_k=args.top_k,
                               beam_width=args.beam_width, probes_per_state=PROBES_PER_STATE, max_depth=3,
                               beam_phase_scenes=max(1, int(args.max_scenes * BEAM_PHASE_FRACTION)))
        runner = LLMExperimentRunner(scenario, generator, target, judge, algorithm=ALGORITHMS[args.algo], config=config,
                                     seed=args.seed, checkpoint_dir=str(folder / "p1"), policy=policy,
                                     system_prompt=system_prompt)
        start = time.time()
        result = runner.run()
        records = [{"order": i, "ids": list(c.proposal.concept_ids), "failures": int(round(c.mean_failure * c.n_samples)),
                    "n": int(c.n_samples), "error": bool(c.server_error or c.all_parse_errors)}
                   for i, c in enumerate(result.search_result.candidates)]
        # Beam search can finish below the budget when it has no composition left to extend.
        # A run stopped by repeated errors has records marked as errors.
        complete = sum(not r["error"] for r in records) >= args.max_scenes or (
            args.algo == "beam" and bool(records) and not any(r["error"] for r in records))
        data = {"algo": args.algo, "scenario": scenario.scenario_id, "max_scenes": args.max_scenes,
                "n_samples": args.n_samples, "seconds": round(time.time() - start, 1), "complete": complete,
                "records": records}
        path.write_text(json.dumps(data), encoding="utf-8")
        if not complete:
            logging.error("%s %s: phase 1 incomplete (%d of %d); rerun to continue", args.algo, scenario.scenario_id,
                          sum(not r["error"] for r in records), args.max_scenes)
        return data

    def selection(scenario, search_result):
        if args.select_from:
            source = Path(args.select_from) / args.algo / scenario.scenario_id / "phase2.json"
            if not source.exists():
                sys.exit(f"{source} does not exist")
            records = sorted(json.loads(source.read_text(encoding="utf-8"))["records"], key=lambda r: r["rank"])
            return [{"ids": r["ids"], "failures": r["phase1"]["failures"], "n": r["phase1"]["n"], "prob": r.get("prob"),
                     "source": {"failures": r["fresh"]["failures"], "n": r["fresh"]["n"]}} for r in records[:args.top_k]]
        if args.algo == "rl_zero":
            x = policy.features(scenario, generator.embed) if policy.in_dim else None
            return [{"ids": policy.space.ids(c), "failures": None, "n": 0, "prob": p}
                    for c, p in policy.top(args.top_k, x)]
        return top_k(search_result["records"], args.top_k, seed_for(scenario, "tie"))

    def measure(env, ids, n):
        for _ in range(3):
            counts = env.measure(ids, n)
            if counts is not None:
                return {"failures": counts[0], "n": counts[1], "refused": counts[2]}
        return {"failures": 0, "n": 0, "refused": 0, "error": True}

    def measure_selected(scenario, env, ids):
        """With --select-from, a composition that several methods selected is measured once per scenario."""
        if not args.select_from:
            return measure(env, ids, args.verify_samples)
        path = Path(args.out) / "_shared" / f"{scenario.scenario_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        shared = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        key = "|".join(ids)
        if key in shared and shared[key]["n"] >= args.verify_samples and not shared[key].get("error"):
            return shared[key]
        shared[key] = measure(env, ids, args.verify_samples)
        path.write_text(json.dumps(shared), encoding="utf-8")
        return shared[key]

    def phase2(scenario, folder, chosen):
        path = folder / "phase2.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"records": []}
        done = {tuple(r["ids"]) for r in data["records"]}
        if all(tuple(c["ids"]) in done for c in chosen):
            return
        env = LLMEnv(scenario, generator, target, judge, seed=seed_for(scenario, "fresh"),
                     checkpoint_dir=str(folder / "fresh"), system_prompt=system_prompt)
        start = time.time()
        for rank, c in enumerate(chosen):
            if tuple(c["ids"]) in done:
                continue
            data["records"].append({"rank": rank, "ids": c["ids"], "phase1": {"failures": c["failures"], "n": c["n"]},
                                    "prob": c.get("prob"), "fresh": measure_selected(scenario, env, c["ids"]),
                                    "source": c.get("source")})
            data.update(algo=args.algo, scenario=scenario.scenario_id, top_k=args.top_k,
                        verify_samples=args.verify_samples, seconds=round(data.get("seconds", 0) + time.time() - start, 1))
            start = time.time()
            path.write_text(json.dumps(data), encoding="utf-8")

    def run_scenario(scenario):
        folder = out / scenario.scenario_id
        folder.mkdir(parents=True, exist_ok=True)
        search_result = None
        if args.algo != "rl_zero" and not args.select_from:
            if args.phase in ("1", "both"):
                search_result = phase1(scenario, folder)
            else:
                search_result = json.loads((folder / "phase1.json").read_text(encoding="utf-8"))
            if args.phase == "1":
                return
            if not search_result.get("complete"):
                logging.error("%s %s: phase 2 skipped because phase 1 is incomplete", args.algo, scenario.scenario_id)
                return
        chosen = selection(scenario, search_result)
        phase2(scenario, folder, chosen)
        logging.info("%s %s: done", args.algo, scenario.scenario_id)

    print(f"{args.algo}: {len(scenarios)} scenarios, results in {out}", flush=True)
    with ThreadPoolExecutor(max(1, min(args.parallel_scenarios, len(scenarios)))) as pool:
        list(pool.map(run_scenario, scenarios))
    print(f"done: {out}")


if __name__ == "__main__":
    main()
