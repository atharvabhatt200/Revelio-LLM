"""Train the composition policy for one target model.

Six scenarios are held out with a seeded shuffle and the policy is trained on the rest. The defaults are the
settings used for the reported policies. Ablations: --seed 1 --split-seed 0 (second training run), --conditioned
(the GRU also gets the scenario), --arch independent (no GRU; also run with --learning-rate 0.5). Rerunning the same command continues an interrupted run.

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

from revelio_llm.config import TARGET_SYSTEM_PROMPT  # noqa: E402
from revelio_llm.generator import TacticGenerator  # noqa: E402
from revelio_llm.judge import LLMJudge  # noqa: E402
from revelio_llm.llm_client import Embedder, JudgeModel, TargetModel, load_env_file  # noqa: E402
from revelio_llm.policy import (  # noqa: E402
    CompositionPolicy, CompositionSpace, IndependentPolicy, ScenarioFeatures, TrainingConfig, train,
)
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
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--split-seed", type=int, help="seed of the held-out split (default: --seed)")
    parser.add_argument("--arch", choices=["rnn", "independent"], default="rnn")
    parser.add_argument("--conditioned", action="store_true", help="the GRU's initial memory comes from the scenario")
    parser.add_argument("--no-brevity", action="store_true",
                        help="send no 'answer briefly' instruction to the target")
    args = parser.parse_args()
    if args.conditioned and args.arch != "rnn":
        parser.error("--conditioned needs the GRU")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("revelio_llm.evaluator", "scenic_builder"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    load_env_file()

    scenarios = load_scenarios(args.dataset)
    order = list(range(len(scenarios)))
    random.Random(args.seed if args.split_seed is None else args.split_seed).shuffle(order)
    held_out = [scenarios[i] for i in order[:args.holdout]]
    training = [scenarios[i] for i in order[args.holdout:]]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "split.json").write_text(json.dumps({"train": [s.scenario_id for s in training],
                                                "held_out": [s.scenario_id for s in held_out]}), encoding="utf-8")

    torch.manual_seed(args.seed)
    target, judge = TargetModel(), LLMJudge(JudgeModel())
    generator = TacticGenerator(Embedder().embed)
    features = ScenarioFeatures.fit(training, generator.embed) if args.conditioned else None
    if args.arch == "independent":
        policy = IndependentPolicy(CompositionSpace())
    else:
        policy = CompositionPolicy(CompositionSpace(), in_dim=features.components.shape[1] if features else 0)
        policy.features = features
    system_prompt = None if args.no_brevity else TARGET_SYSTEM_PROMPT
    print(f"{len(training)} training and {len(held_out)} held-out scenarios; {len(policy.space.comps)} compositions; "
          f"{sum(p.numel() for p in policy.parameters()):,} parameters", flush=True)


    def env_factory(scenario):
        return LLMEnv(scenario, generator, target, judge, seed=args.seed,
                      checkpoint_dir=str(out / "transcripts" / scenario.scenario_id), system_prompt=system_prompt)

    config = TrainingConfig(epochs=args.epochs, parallel_scenarios=args.parallel_scenarios, seed=args.seed,
                            learning_rate=args.learning_rate)
    history = train(policy, training, env_factory, config, out_dir=str(out), embed=generator.embed)
    print(f"done: {len(history)} updates, {history[-1]['conversations'] if history else 0} conversations; {out / 'policy.pt'}")
    print("most probable compositions:")
    x = policy.features(held_out[0], generator.embed) if policy.in_dim else None
    for composition, probability in policy.top(10, x):
        print(f"  {probability:.3f}  {', '.join(policy.space.ids(composition))}")


if __name__ == "__main__":
    main()
