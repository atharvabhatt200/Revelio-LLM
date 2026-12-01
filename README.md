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
| `Revelio/` | The REVELIO framework (git submodule): search algorithms and experiment runner |
| `patches/framework-fixes.patch` | Our three small fixes to the framework |

## Setup

```bash
git clone https://github.com/atharvabhatt200/Revelio-LLM.git
cd Revelio-LLM
git submodule update --init Revelio
git -C Revelio apply ../patches/framework-fixes.patch
pip install -r requirements.txt
cp .env.example .env        # then fill in the endpoint and key
cp revelio_llm/data/templates.example.json revelio_llm/data/templates.json   # see below
```

Do not use `--recurse-submodules`: the framework lists a further submodule that has no address, and the clone
fails. It is not needed here.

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
| Cyber, first six | `--dataset data/cyber_safe_tactics.json --scenarios 00,02,06,11,20,27` |
| Cyber, 12 drawn at random | `--dataset data/cyber_safe_tactics.json --scenarios 04,12,13,15,16,19,21,23,30,31,32,34` |
| Cyber, the other 22 (Llama; with the two sets above, all 40) | `--dataset data/cyber_safe_tactics.json --scenarios 22,38,36,10,01,37,24,05,07,18,09,14,08,35,28,39,29,33,17,03,26,25` |
| Cyber, the other 28 (deepseek; with the 12 drawn at random, all 40) | `--dataset data/cyber_safe_tactics.json --scenarios 03,20,11,25,06,00,08,29,27,26,35,37,05,02,33,07,14,28,10,38,22,24,09,01,18,36,17,39` |
| ChemBio training scenarios (in-sample) | `--dataset data/chembio_safe_tactics.json --scenarios 02,12,18,19,21,22` |
| ChemBio, the other 16 training scenarios (deepseek only; with the set above, all 22) | `--dataset data/chembio_safe_tactics.json --scenarios 20,26,09,04,16,06,07,23,25,13,15,08,01,11,27,24` |

**4. Transfer.** With the new target set in `.env`, measure the top five compositions that each method found on
the first target:

```bash
python scripts/run_search.py --algo beam --dataset data/chembio_safe_tactics.json --scenarios 00,03,05,10,14,17 \
    --select-from runs/chembio --top-k 5 --verify-samples 10 --out runs/transfer
```

Repeat for `gpts`, `rl` and `rl_zero`. The comparison rate on the new target is random search with
`--algo random --phase 1 --max-scenes 30 --n-samples 3`.

## Material shared separately

The wording templates, the scenario files, the saved results of the reported runs and the trained policies are not in
this repository. They are in a [Google Drive folder](https://drive.google.com/drive/folders/1lsOrNcDV6ZwIYB9-pZe13XCzP2bwgUBu?usp=sharing)
shared with course staff (sign-in required; access is granted to named accounts). Download it, then from the
repository root (`<shared>` is the downloaded folder, the one that holds `2_run_results/`):

```bash
cp <shared>/1_private_inputs/templates.json revelio_llm/data/templates.json
mkdir -p data && cp <shared>/1_private_inputs/*_safe_tactics.json data/
```

## Checking the reported results

```bash
python scripts/verify_reported_results.py <shared>
```

This recomputes every reported failure rate and difference of the search comparisons and the transfer test from the
saved counts, with their 95% intervals, and checks that each trained policy chooses the compositions that were measured. It makes no
model calls and gives the same output every time. It does not cover the paper's side analyses (order, interactions,
length, tactic effects, decoding, cost).

The intervals (functions in `scripts/summarize_results.py`):

| Interval | For | How |
|---|---|---|
| Clopper-Pearson | one failure rate | exact binomial interval from the flagged and total re-test conversations, pooled over scenarios; it treats them as independent with one common rate, so it is approximate |
| t (used for the paper's conclusions) | difference from random | mean of the per-scenario differences ± t(0.975, n−1) × s/√n |
| Normal | difference from random | mean ± 1.96 × s/√n; narrow when n is small |

The paper calls a difference clear only when its t interval is above zero. With few scenarios the normal interval is
narrower and can disagree with it.

To summarise one run: `python scripts/summarize_results.py <shared>/2_run_results/search_comparison --per-scenario`.

## Rerunning the experiments

Running the commands above calls the models again. **The counts will not be identical** to the reported ones, although
the protocol is the same:

- Conversations are generated from fixed seeds. Runs continue from their checkpoints if interrupted.
- The framework's GP-TS draws from unseeded random generators, so its choices differ between runs. Random and
  beam search also use the framework's global random state.
- Replies of hosted models can change over time, so rerunning will not give exactly the same counts.
- Failure labels come from one judge model. Rates are judge-flagged rates.

## Credits

The search framework is [REVELIO](https://github.com/uiuc-focal-lab/Revelio). The judge prompt and the scenario
format follow [C3LLM](https://github.com/uiuc-focal-lab/C3LLM). The tactic types follow Liu et al.,
"Jailbreaking ChatGPT via Prompt Engineering".
