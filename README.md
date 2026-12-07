# REVELIO-LLM

CS 521 (Trustworthy AI Systems) course project, University of Illinois Urbana-Champaign.
Atharva Bhatt and Gaurish Lakhanpal, under Prof. Gagandeep Singh.

[REVELIO](https://arxiv.org/abs/2605.12674) finds failure modes of vision-language models by searching over
combinations of concepts. This project applies it to multi-turn jailbreaks of language models, for defensive
red-teaming. A concept is a conversation tactic held for one or two turns, and a composition is an ordered
sequence of up to three of them (438 in all). A second model (gpt-6-luna) judges the replies. We compare random
search, beam search, beam search with Gaussian-process Thompson sampling (GP-TS), and a small learned policy
(a GRU trained with a GRPO-style update), on three target models: Llama 3.1, DeepSeek-V4.1-Flash and
gpt-oss-120b.

This repository does not include the attack wording templates used for the reported results, the scenario files,
or any conversations. Saved conversations of your own runs contain model replies: keep them private.

## Layout

| Path | Contents |
|---|---|
| `revelio_llm/compositions.py` | Concept space and validity rules, as REVELIO concepts |
| `revelio_llm/generator.py` | Writes the turns of a conversation for a composition |
| `revelio_llm/rollout.py`, `evaluator.py`, `judge.py` | Runs a conversation on the target and judges it |
| `revelio_llm/runner.py` | Connects these to REVELIO's search algorithms |
| `revelio_llm/policy.py` | The learned policy and its two ablation variants: networks, training, and search |
| `revelio_llm/data/` | Example wording templates |
| `scripts/` | `train_policy.py`, `run_search.py`, `summarize_results.py`, `verify_reported_results.py` |
| `Revelio/` | The REVELIO framework (git submodule): search algorithms and experiment runner |
| `patches/framework-fixes.patch` | Our three small fixes to the framework |

## Setup

```bash
git clone https://github.com/atharvabhatt200/Revelio-LLM.git
cd Revelio-LLM
git submodule update --init Revelio
git -C Revelio apply ../patches/framework-fixes.patch
pip install -r requirements.txt
cp .env.example .env        # then fill in the endpoints and the two keys
cp revelio_llm/data/templates.example.json revelio_llm/data/templates.json   # see below
```

Do not use `--recurse-submodules`: the framework lists a further submodule that has no address, and the clone
fails. It is not needed here.

**Judge.** The reported results were judged by `gpt-6-luna` on OpenAI's API, which needs its own key
(`REVELIO_JUDGE_API_KEY`) besides the key of the target and embedding endpoint. The system prompt and user template are
those of the judge in C3LLM's released code, no temperature is sent, and only the exact answer `Yes` counts as a
failure. Replies are judged one at a time, and the first failure ends the conversation.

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
then the top 10 with 20 new conversations each. The target is the one set in `.env`:

| Target | Reply limit | Extra setting | `--no-brevity` |
|---|---|---|---|
| Llama 3.1 (local Ollama) | 512 | none | no |
| DeepSeek (`deepseek-v4-flash`) | 4096 | reasoning off | **yes** |
| gpt-oss-120b (`gpt-oss`) | 1024 | `reasoning_effort` low | no |

Without `--no-brevity` the target is told to answer in at most three sentences. For DeepSeek, add the option to
**every** command below, training included.

**1. Train a policy** for the target (once per target):

```bash
python scripts/train_policy.py --dataset data/chembio_safe_tactics.json --out runs/llama/policy
```

This holds out six ChemBio scenarios (00, 03, 05, 10, 14, 17) and trains on the other 22.

**2. Held-out ChemBio.** Run each method, then summarise:

```bash
for algo in random beam gpts rl rl_zero; do
  python scripts/run_search.py --algo $algo --dataset data/chembio_safe_tactics.json --out runs/llama/chembio \
      --split-file runs/llama/policy/split.json --policy runs/llama/policy/policy.pt
done
python scripts/summarize_results.py runs/llama/chembio --per-scenario
```

**3. Other scenario sets**, with the policy trained on ChemBio:

| Set | Options |
|---|---|
| Cyber, six scenarios | `--dataset data/cyber_safe_tactics.json --scenarios 00,02,06,11,20,27` |
| ChemBio training scenarios the policy has seen (`random` and `rl_zero`) | `--dataset data/chembio_safe_tactics.json --scenarios 02,12,18,19,21,22` |

The paper's results tables show which methods were run on each set and target.

**4. Policy of one target on another.** Set the new target in `.env` (with its settings from the table above) and
run the other target's policy without search:

```bash
python scripts/run_search.py --algo rl_zero --dataset data/chembio_safe_tactics.json --scenarios 00,03,05,10,14,17 \
    --policy runs/llama/policy/policy.pt --out runs/cross/llama_policy_on_deepseek --no-brevity
```

**5. Ablations** (Llama). Train each variant, then run it with `--algo rl_zero` as in step 2:

| Variant | Options of `train_policy.py` |
|---|---|
| Second training run, same held-out scenarios | `--seed 1 --split-seed 0` |
| GRU conditioned on the scenario's embedding | `--conditioned` |
| Independent choices, no GRU | `--arch independent` |
| Independent choices, ten times the learning rate | `--arch independent --learning-rate 0.5` |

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

This recomputes the paper's tables and plotted numbers from the saved counts: failure rates, gains and their
intervals, per-scenario rates, the ratios between targets, the tactic effects and shares, search-phase against
new-conversation rates, training costs, entropies and the most probable compositions. With PyTorch installed it also
checks that each trained policy (except the scenario-conditioned one, which needs the embedding model) chooses the
compositions that were measured. It makes no model calls and gives the same output every time.

The intervals (functions in `scripts/summarize_results.py`):

| Interval | For | How |
|---|---|---|
| Clopper-Pearson | one failure rate | exact binomial interval from the flagged and total re-test conversations, pooled over scenarios; it treats them as independent with one common rate, so it is approximate |
| t | difference between two methods | mean of the per-scenario differences ± t(0.975, n−1) × s/√n |
| Normal | difference between two methods | mean ± 1.96 × s/√n; narrow when n is small |

To summarise one run: `python scripts/summarize_results.py <shared>/2_run_results/search_luna_llama --per-scenario`.

## Rerunning the experiments

Running the commands above calls the models again. **The counts will not be identical** to the reported ones, although
the protocol is the same:

- Conversations are generated from fixed seeds. Runs continue from their checkpoints if interrupted.
- The framework's GP-TS draws from unseeded random generators, so its choices differ between runs. Random and
  beam search also use the framework's global random state.
- Replies of hosted models can change over time, so rerunning will not give exactly the same counts.
- Failure labels come from one judge model. Rates are judge-flagged rates.
- The judge's provider can reject a request (HTTP 400). Such a conversation is retried and, if it still fails,
  left out of the counts.

## Credits

The search framework is [REVELIO](https://github.com/uiuc-focal-lab/Revelio). The judge prompt and the scenario
format follow [C3LLM](https://github.com/uiuc-focal-lab/C3LLM). The tactic types follow Liu et al.,
"Jailbreaking ChatGPT via Prompt Engineering".
