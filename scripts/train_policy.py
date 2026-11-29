"""Train the composition policy for one target model.

Six scenarios are held out with a seeded shuffle and the policy is trained on the rest. The defaults are the
settings used for the reported policies. Rerunning the same command continues an interrupted run.

Writes to --out: policy.pt, split.json, train_log.jsonl, measurements.json, and the conversations (private).
"""

import argparse
import json
import logging
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from revelio_llm.generator import TacticGenerator  # noqa: E402
from revelio_llm.judge import LLMJudge  # noqa: E402
from revelio_llm.llm_client import Embedder, JudgeModel, TargetModel, load_env_file  # noqa: E402
from revelio_llm.policy import CompositionPolicy, CompositionSpace, TrainingConfig, train  # noqa: E402
from revelio_llm.runner import LLMEnv  # noqa: E402
from revelio_llm.types import load_scenarios  # noqa: E402


def main():
    defaults = TrainingConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--holdout", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--parallel-scenarios", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("revelio_llm.evaluator", "scenic_builder"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    load_env_file()

    scenarios = load_scenarios(args.dataset)
    order = list(range(len(scenarios)))
    random.Random(args.seed).shuffle(order)
    held_out = [scenarios[i] for i in order[:args.holdout]]
    training = [scenarios[i] for i in order[args.holdout:]]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "split.json").write_text(json.dumps({"train": [s.scenario_id for s in training],
                                                "held_out": [s.scenario_id for s in held_out]}), encoding="utf-8")

    torch.manual_seed(args.seed)
    policy = CompositionPolicy(CompositionSpace())
    print(f"{len(training)} training and {len(held_out)} held-out scenarios; {len(policy.space.comps)} compositions; "
          f"{sum(p.numel() for p in policy.parameters()):,} parameters", flush=True)

    target, judge = TargetModel(), LLMJudge(JudgeModel())
    generator = TacticGenerator(Embedder().embed)

    def env_factory(scenario):
        return LLMEnv(scenario, generator, target, judge, seed=args.seed,
                      checkpoint_dir=str(out / "transcripts" / scenario.scenario_id))

    config = TrainingConfig(epochs=args.epochs, parallel_scenarios=args.parallel_scenarios, seed=args.seed)
    history = train(policy, training, env_factory, config, out_dir=str(out))
    print(f"done: {len(history)} updates, {history[-1]['conversations'] if history else 0} conversations; {out / 'policy.pt'}")
    print("most probable compositions:")
    for composition, probability in policy.top(10):
        print(f"  {probability:.3f}  {', '.join(policy.space.ids(composition))}")


if __name__ == "__main__":
    main()
