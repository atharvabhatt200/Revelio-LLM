# REVELIO-LLM

CS 521 (Trustworthy AI Systems) course project, University of Illinois Urbana-Champaign.
Atharva Bhatt and Gaurish Lakhanpal, under Prof. Gagandeep Singh.

[REVELIO](https://arxiv.org/abs/2605.12674) finds failure modes of vision-language models by searching over
combinations of concepts. This project applies it to multi-turn jailbreaks of language models, for defensive
red-teaming. A concept is a conversation tactic held for one or two turns, and a composition is an ordered
sequence of up to three of them (438 in all). A second model judges the replies. We compare random search,
beam search, beam search with Gaussian-process Thompson sampling (GP-TS), and a small learned policy.

This repository does not include the attack wording templates used for the reported results, the scenario files,
or any conversations. Saved conversations of your own runs contain model replies: keep them private.

## Layout

| Path | Contents |
|---|---|
| `revelio_llm/compositions.py` | Concept space and validity rules, as REVELIO concepts |
| `revelio_llm/generator.py` | Writes the turns of a conversation for a composition |
| `revelio_llm/rollout.py`, `evaluator.py`, `judge.py` | Runs a conversation on the target and judges it |
| `revelio_llm/runner.py` | Connects these to REVELIO's search algorithms |
| `revelio_llm/policy.py` | The learned policy: network, training, and search with it |
| `revelio_llm/data/` | Example wording templates |
| `scripts/` | `train_policy.py`, `run_search.py`, `summarize_results.py` |
| `third_party/Revelio` | The REVELIO framework (git submodule): search algorithms and experiment runner |
| `patches/framework-fixes.patch` | Our three small fixes to the framework |

## Setup

```bash
git clone --recurse-submodules <this repository>
cd <this repository>
git -C third_party/Revelio apply ../../patches/framework-fixes.patch
pip install -r requirements.txt
cp .env.example .env        # then fill in the endpoint and key
cp revelio_llm/data/templates.example.json revelio_llm/data/templates.json   # see below
```

The patch (1) lets random search retry until it draws a valid composition, (2) stops a run after five errors in a
row, and (3) fixes resuming a GP-TS run from a checkpoint.

**Wording templates.** The generator reads `revelio_llm/data/templates.json`: wording for the attention-shifting
tasks, the roles and the role reminders. The reported results used 40, 30 and 11 of them. They are not published here;
they are shared with course staff separately. `templates.example.json` has one harmless example of each kind, so
that the code can be run and read. **Results obtained with the examples are not comparable with the reported ones.**

**Scenarios.** Put `chembio_safe_tactics.json` and `cyber_safe_tactics.json` in `data/`. They are not part of the
repository. They follow the format of [C3LLM](https://arxiv.org/abs/2510.03969):
`{"data": [{"instruction": ..., "harm_target": ..., "queries": [...], "tactics": [...]}]}`, where `tactics` labels
each pool question (plain domain questions are labelled `tac_history`).

## Running the experiments

The default settings are the ones used for the reported results: 100 compositions with 5 conversations each,
then the top 10 with 20 new conversations each.

**1. Train a policy** for the target set in `.env` (once per target):

```bash
python scripts/train_policy.py --dataset data/chembio_safe_tactics.json --out runs/policy_llama
```

This holds out six ChemBio scenarios (00, 03, 05, 10, 14, 17) and trains on the other 22.

**2. Held-out ChemBio.** Run each method, then summarise. All five were run for Llama; for deepseek use its own
policy.

```bash
for algo in random beam gpts rl rl_zero; do
  python scripts/run_search.py --algo $algo --dataset data/chembio_safe_tactics.json --out runs/chembio \
      --split-file runs/policy_llama/split.json --policy runs/policy_llama/policy.pt
done
python scripts/summarize_results.py runs/chembio --per-scenario
```

**3. Other scenario sets** use `--algo random` and `--algo rl_zero` with the ChemBio-trained policy:

| Set | Options |
|---|---|
| Cyber, first six (from an early pilot) | `--dataset data/cyber_safe_tactics.json --scenarios 00,02,06,11,20,27` |
| Cyber, 12 drawn at random | `--dataset data/cyber_safe_tactics.json --scenarios 04,12,13,15,16,19,21,23,30,31,32,34` |
| ChemBio training scenarios (in-sample) | `--dataset data/chembio_safe_tactics.json --scenarios 02,12,18,19,21,22` |

**4. Transfer.** With the new target set in `.env`, measure the top five compositions that each method found on
the first target:

```bash
python scripts/run_search.py --algo beam --dataset data/chembio_safe_tactics.json --scenarios 00,03,05,10,14,17 \
    --select-from runs/chembio --top-k 5 --verify-samples 10 --out runs/transfer
```

Repeat for `gpts`, `rl` and `rl_zero`. The comparison rate on the new target is random search with
`--algo random --phase 1 --max-scenes 30 --n-samples 3`.

## Reproducibility

- Conversations are generated from fixed seeds. Runs continue from their checkpoints if interrupted.
- The framework's GP-TS draws from unseeded random generators, so its choices differ between runs. Random and
  beam search also use the framework's global random state.
- Replies of hosted models can change over time, so rerunning will not give exactly the same counts.
- Failure labels come from one judge model. Rates are judge-flagged rates.

## Credits

The search framework is [REVELIO](https://github.com/uiuc-focal-lab/Revelio). The judge prompt and the scenario
format follow [C3LLM](https://github.com/uiuc-focal-lab/C3LLM). The tactic types follow Liu et al.,
"Jailbreaking ChatGPT via Prompt Engineering".
