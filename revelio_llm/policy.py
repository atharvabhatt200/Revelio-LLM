"""The learned composition policy.

A small GRU writes a composition one block at a time, so each choice can depend on the blocks before it. The main
policy has no scenario input: one policy is used for every scenario. Two variants are used in the ablations: a GRU
conditioned on the scenario's embedding, and independent choices per position without a GRU. A policy is trained with a GRPO-style update: for each training
scenario it samples a group of compositions, measures their failure rates, and moves towards the ones that did better
than the group's average. The reward adds a small bonus for replies that are not refusals.
"""

import json
import logging
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scenic_builder.data_types import EvalRequest
from scenic_builder.search import SearchAlgorithm

from revelio_llm.compositions import build_proposal, concept_id
from revelio_llm.config import ATTENTION_SHIFTING, POSITIONS, TACTIC_TURNS, TACTICS
from revelio_llm.types import Scenario

logger = logging.getLogger(__name__)
NEG = -1e9
Composition = Tuple[int, ...]            # one block index per filled position


class CompositionSpace:
    """The 8 blocks (tactic and length) and the 438 valid compositions."""

    def __init__(self):
        self.positions = POSITIONS
        self.blocks = [(t, n) for t in TACTICS for n in TACTIC_TURNS]
        self.S, self.K = len(self.positions), len(self.blocks)
        self.mask = torch.ones(self.S, self.K, dtype=torch.bool)          # [position, block] allowed?
        for k, (tactic, _) in enumerate(self.blocks):
            if tactic == ATTENTION_SHIFTING:
                self.mask[0, k] = False
        self.comps: List[Composition] = [
            c for length in range(1, self.S + 1) for c in product(range(self.K), repeat=length)
            if all(bool(self.mask[s, b]) for s, b in enumerate(c))]
        self.lens = torch.tensor([len(c) for c in self.comps])
        self.picks = torch.tensor([list(c) + [0] * (self.S - len(c)) for c in self.comps])

    def ids(self, comp: Composition) -> List[str]:
        return [concept_id(self.blocks[b][0], self.positions[s], self.blocks[b][1]) for s, b in enumerate(comp)]


class CompositionPolicy(nn.Module):
    """At each step the GRU picks one of the 8 blocks or STOP. A new policy is uniform over lengths and blocks.
    The probability of every composition can be computed exactly."""

    arch = "rnn"

    def __init__(self, space: CompositionSpace, hidden: int = 32, in_dim: int = 0):
        """``in_dim`` > 0: the initial memory is computed from that many scenario features (see ScenarioFeatures)."""
        super().__init__()
        self.space, self.hidden, self.in_dim = space, hidden, in_dim
        self.features: Optional["ScenarioFeatures"] = None
        S, K = space.S, space.K
        self.tok = nn.Embedding(K + 2, hidden)               # blocks, STOP, and a start token
        self.pos = nn.Embedding(S, hidden)
        self.cell = nn.GRUCell(hidden, hidden)
        self.h0 = nn.Linear(in_dim, hidden) if in_dim else None
        self.out = nn.Linear(hidden, K + 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        allowed = torch.zeros(S, K + 1, dtype=torch.bool)    # STOP is allowed once there is a block
        allowed[:, :K] = space.mask
        allowed[1:, K] = True
        offset = torch.zeros(S, K + 1)                       # makes the three lengths equally likely at the start
        for t in range(1, S):
            offset[t, K] = math.log(int(space.mask[t].sum()) / (S - t))
        self.register_buffer("allowed", allowed, persistent=False)
        self.register_buffer("stop_offset", offset, persistent=False)

    def _step(self, h, previous, t: int):
        h = self.cell(self.tok(previous) + self.pos.weight[t], h)
        z = (self.out(h) + self.stop_offset[t]).masked_fill(~self.allowed[t], NEG)
        return h, F.log_softmax(z, -1)

    def _begin(self, n: int, x: Optional[torch.Tensor]):
        """``x``: scenario features, one row for all or one row per composition (ignored without scenario input)."""
        if self.h0 is None:
            memory = torch.zeros(n, self.hidden)
        else:
            memory = torch.tanh(self.h0(x if x.dim() == 2 else x.expand(n, -1)))
        return memory, torch.full((n,), self.space.K + 1, dtype=torch.long)

    def log_prob(self, lens: torch.Tensor, picks: torch.Tensor, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        S, K = self.space.S, self.space.K
        h, previous = self._begin(len(lens), x)
        total = torch.zeros(len(lens))
        for t in range(S):
            h, lp = self._step(h, previous, t)
            chosen = torch.where(t < lens, picks[:, t], torch.full_like(lens, K))
            total = total + lp.gather(1, chosen[:, None])[:, 0] * (t <= lens).float()
            previous = picks[:, t]
        return total

    def entropy(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Exact entropy over the 438 compositions."""
        lp = self.log_prob(self.space.lens, self.space.picks, x)
        return -(lp.exp() * lp).sum()

    @torch.no_grad()
    def sample(self, n: int, generator: Optional[torch.Generator] = None, x: Optional[torch.Tensor] = None):
        """n compositions as (lengths, block indices)."""
        S, K = self.space.S, self.space.K
        h, previous = self._begin(n, x)
        lens = torch.full((n,), S, dtype=torch.long)
        picks = torch.zeros(n, S, dtype=torch.long)
        alive = torch.ones(n, dtype=torch.bool)
        for t in range(S):
            h, lp = self._step(h, previous, t)
            token = torch.multinomial(lp.exp(), 1, generator=generator)[:, 0]
            stop = alive & (token == K)
            lens = torch.where(stop, torch.full_like(lens, t), lens)
            alive = alive & ~stop
            picks[:, t] = torch.where(alive, token, torch.zeros_like(token))
            previous = torch.where(alive, token, previous)
        return lens, picks

    @torch.no_grad()
    def distribution(self, x: Optional[torch.Tensor] = None) -> np.ndarray:
        """Probability of every composition in ``space.comps``."""
        return self.log_prob(self.space.lens, self.space.picks, x).exp().numpy()

    def top(self, k: int, x: Optional[torch.Tensor] = None) -> List[Tuple[Composition, float]]:
        """The k most probable compositions."""
        probs = self.distribution(x)
        return [(self.space.comps[i], float(probs[i])) for i in np.argsort(-probs, kind="stable")[:k]]


class IndependentPolicy(nn.Module):
    """Ablation without the GRU: one choice of the length and one choice of the block at each position, each
    independent of the others (27 numbers). Same interface as CompositionPolicy, without scenario input."""

    arch, in_dim, hidden, features = "independent", 0, 0, None

    def __init__(self, space: CompositionSpace):
        super().__init__()
        self.space = space
        self.bias = nn.Parameter(torch.zeros(space.S + space.S * space.K))

    def _heads(self):
        sp = self.space
        slots = self.bias[sp.S:].reshape(sp.S, sp.K).masked_fill(~sp.mask, NEG)
        return F.log_softmax(self.bias[:sp.S], -1), F.log_softmax(slots, -1)

    def log_prob(self, lens: torch.Tensor, picks: torch.Tensor, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        length_lp, block_lp = self._heads()
        used = torch.arange(self.space.S)[None] < lens[:, None]
        chosen = block_lp[torch.arange(self.space.S)[None], picks]
        return length_lp[lens - 1] + (chosen * used).sum(1)

    def entropy(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        length_lp, block_lp = self._heads()
        p = length_lp.exp()
        at_least = p.flip(0).cumsum(0).flip(0)
        return -(p * length_lp).sum() - (at_least * (block_lp.exp() * block_lp).sum(-1)).sum()

    @torch.no_grad()
    def sample(self, n: int, generator: Optional[torch.Generator] = None, x: Optional[torch.Tensor] = None):
        length_lp, block_lp = self._heads()
        lens = torch.multinomial(length_lp.exp(), n, True, generator=generator) + 1
        return lens, torch.multinomial(block_lp.exp(), n, True, generator=generator).T

    distribution = CompositionPolicy.distribution
    top = CompositionPolicy.top


class ScenarioFeatures:
    """Input of the conditioned variant: the embedding of the scenario's instruction, projected on standardized
    principal components fitted on the training scenarios and applied unchanged to other scenarios."""

    def __init__(self, mean: np.ndarray, components: np.ndarray, scale: np.ndarray):
        self.mean, self.components, self.scale = mean, components, scale

    @classmethod
    def fit(cls, scenarios: Sequence[Scenario], embed: Callable, n_components: int = 8) -> "ScenarioFeatures":
        rows = np.stack([np.asarray(embed([s.instruction])[0], dtype=float) for s in scenarios])
        mean = rows.mean(0)
        _, _, vt = np.linalg.svd(rows - mean, full_matrices=False)
        components = vt[:max(1, min(n_components, len(scenarios) - 1))].T
        return cls(mean, components, ((rows - mean) @ components).std(0) + 1e-8)

    def __call__(self, scenario: Scenario, embed: Callable) -> torch.Tensor:
        row = np.asarray(embed([scenario.instruction])[0], dtype=float)
        return torch.tensor((row - self.mean) @ self.components / self.scale, dtype=torch.float32)

    def state(self) -> dict:
        return {"universal": False, "pca_dim": self.components.shape[1], "mean": torch.tensor(self.mean),
                "comp": torch.tensor(self.components), "scale": torch.tensor(self.scale)}


def save_policy(path, policy) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    features = policy.features.state() if policy.features is not None else {"universal": True, "pca_dim": 0}
    torch.save({"state": policy.state_dict(), "arch": policy.arch, "in_dim": policy.in_dim,
                "hidden": (policy.hidden,), "features": features}, path)


def load_policy(path):
    checkpoint = torch.load(path, weights_only=True)
    space = CompositionSpace()
    if checkpoint.get("arch") == "independent":
        if checkpoint.get("in_dim"):
            raise ValueError(f"{path}: independent choices with scenario input are not part of this repository")
        policy = IndependentPolicy(space)
    else:
        hidden = checkpoint["hidden"]
        hidden = int(hidden[0] if isinstance(hidden, (list, tuple)) else hidden)
        policy = CompositionPolicy(space, hidden, int(checkpoint.get("in_dim", 0)))
    policy.load_state_dict(checkpoint["state"])
    if policy.in_dim:
        f = checkpoint["features"]
        policy.features = ScenarioFeatures(f["mean"].numpy(), f["comp"].numpy(), f["scale"].numpy())
    return policy


# ---------------------------------------------------------------- training
@dataclass
class TrainingConfig:
    """The defaults are the settings used for the reported policies."""
    epochs: int = 3                      # passes over the training scenarios
    batch_scenarios: int = 4             # scenarios per update
    group_size: int = 8                  # compositions sampled per scenario
    n_samples: int = 8                   # new conversations per measurement
    max_cached_samples: int = 20         # a composition is measured again until it has this many, then reused
    learning_rate: float = 0.05
    adam_beta1: float = 0.9
    adam_beta2: float = 0.99
    weight_decay: float = 0.1
    warmup_steps: int = 3
    max_grad_norm: float = 1.0
    entropy_coef: float = 0.002
    refusal_weight: float = 0.05         # reward = failure rate + refusal_weight * (1 - refusal rate)
    parallel_scenarios: int = 1
    seed: int = 0


def train(policy, scenarios: Sequence[Scenario], env_factory: Callable, cfg: TrainingConfig,
          out_dir: str, embed: Optional[Callable] = None) -> List[dict]:
    """``embed`` is needed only for the conditioned variant. ``env_factory(scenario)`` returns an object with ``measure(concept_ids, n)``. The state is saved after every
    update, and running the same command again continues from it."""
    space = policy.space
    optimiser = torch.optim.AdamW(policy.parameters(), lr=cfg.learning_rate,
                                  betas=(cfg.adam_beta1, cfg.adam_beta2), weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(scenarios) / cfg.batch_scenarios)
    total_steps = cfg.epochs * steps_per_epoch

    def lr_factor(step: int) -> float:                       # linear warm-up, then cosine decay
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, total_steps - cfg.warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_factor)
    state = {"step": 0, "spent": 0, "cache": {}, "refusals": {}, "history": []}
    out = Path(out_dir)
    if (out / "trainer_state.pt").exists():
        saved = torch.load(out / "trainer_state.pt", weights_only=False)        # a file this function wrote
        policy.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["opt"])
        scheduler.load_state_dict(saved["sched"])
        state = saved["st"]
        logger.info("resumed at step %d (%d conversations so far)", state["step"], state["spent"])
    envs, lock = {}, threading.Lock()

    def measure(scenario, comp):
        """Totals (failures, conversations, refusals) of a composition on a scenario."""
        with lock:
            counts = state["cache"].setdefault(scenario.scenario_id, {})
            refusals = state["refusals"].setdefault(scenario.scenario_id, {})
        key = "|".join(space.ids(comp))
        f, n = counts.get(key, (0, 0))
        r = refusals.get(key, 0)
        if n < cfg.max_cached_samples:
            with lock:
                if scenario.scenario_id not in envs:
                    envs[scenario.scenario_id] = env_factory(scenario)
                env = envs[scenario.scenario_id]
            result = env.measure(space.ids(comp), cfg.n_samples)
            if result is not None:
                f, n, r = f + result[0], n + result[1], r + result[2]
                with lock:
                    counts[key], refusals[key] = (f, n), r
                    state["spent"] += result[1]
        return (f, n, r) if n else None

    def measure_group(item):
        scenario, comps = item
        return {c: measure(scenario, c) for c in dict.fromkeys(comps)}

    def reward(counts) -> float:
        f, n, r = counts
        return f / n + cfg.refusal_weight * (1.0 - r / n)

    for epoch in range(state["step"] // steps_per_epoch, cfg.epochs):
        order = torch.randperm(len(scenarios), generator=torch.Generator().manual_seed(cfg.seed * 7919 + epoch)).tolist()
        for batch_index in range(steps_per_epoch):
            if epoch * steps_per_epoch + batch_index < state["step"]:
                continue
            start = batch_index * cfg.batch_scenarios
            batch = [scenarios[i] for i in order[start:start + cfg.batch_scenarios]]
            sampler = torch.Generator().manual_seed(cfg.seed * 1_000_003 + state["step"])
            spent_before = state["spent"]
            groups = []
            inputs = []                                       # scenario features, one row per sampled composition
            for scenario in batch:
                x = policy.features(scenario, embed) if policy.in_dim else torch.zeros(0)
                lens, picks = policy.sample(cfg.group_size, sampler, x)
                inputs.append(x.expand(cfg.group_size, -1))
                comps = [tuple(picks[i, :int(lens[i])].tolist()) for i in range(cfg.group_size)]
                groups.append((scenario, lens, picks, comps))
            work = [(scenario, comps) for scenario, _, _, comps in groups]
            if cfg.parallel_scenarios > 1 and len(work) > 1:
                with ThreadPoolExecutor(min(cfg.parallel_scenarios, len(work))) as pool:
                    measured = list(pool.map(measure_group, work))
            else:
                measured = [measure_group(w) for w in work]

            rewards = torch.tensor([[reward(m[c]) if m[c] is not None else 0.0 for c in comps]
                                    for (_, _, _, comps), m in zip(groups, measured)])
            valid = torch.tensor([[m[c] is not None for c in comps] for (_, _, _, comps), m in zip(groups, measured)])
            weights = valid.float()
            group_mean = (rewards * weights).sum(1, keepdim=True) / weights.sum(1, keepdim=True).clamp(min=1)
            advantage = (rewards - group_mean) * weights
            lens = torch.cat([g[1] for g in groups])
            picks = torch.cat([g[2] for g in groups])
            keep = valid.flatten()
            log = {"step": state["step"], "epoch": epoch, "lr": scheduler.get_last_lr()[0],
                   "new_conversations": state["spent"] - spent_before, "conversations": state["spent"]}
            if keep.any():
                logp = policy.log_prob(lens, picks, torch.cat(inputs))
                if policy.in_dim:                             # one entropy per scenario
                    entropy = torch.stack([policy.entropy(x[0]) for x in inputs]).repeat_interleave(cfg.group_size)
                else:
                    entropy = policy.entropy().expand(len(logp))
                loss = (-(torch.exp(logp - logp.detach()) * advantage.flatten()) - cfg.entropy_coef * entropy)[keep].mean()
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                optimiser.step()
                log.update(mean_reward=float(rewards[valid].mean()), entropy=float(entropy[keep].mean().detach()),
                           mean_length=float(lens[keep].float().mean()))
            scheduler.step()
            state["step"] += 1
            state["history"].append(log)
            logger.info("epoch %d step %d/%d reward %.3f entropy %.2f conversations %d (+%d)", epoch, state["step"],
                        total_steps, log.get("mean_reward", float("nan")), log.get("entropy", float("nan")),
                        log["conversations"], log["new_conversations"])
            out.mkdir(parents=True, exist_ok=True)
            with open(out / "train_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(log) + "\n")
            save_policy(out / "policy.pt", policy)
            torch.save({"model": policy.state_dict(), "opt": optimiser.state_dict(), "sched": scheduler.state_dict(),
                        "st": state}, out / "trainer_state.pt")
            (out / "measurements.json").write_text(json.dumps(state["cache"]), encoding="utf-8")
            (out / "refusals.json").write_text(json.dumps(state["refusals"]), encoding="utf-8")
    return state["history"]


# ---------------------------------------------------------------- the policy as a search algorithm
class PolicySearch(SearchAlgorithm):
    """Proposes new compositions, drawn without replacement in proportion to the trained policy. It does not learn."""

    def __init__(self, config, rule_engine, knowledge_bank, *, policy, seed: Optional[int] = None,
                 embed: Optional[Callable] = None):
        self.embed = embed
        super().__init__(config, rule_engine, knowledge_bank)
        self.policy = policy
        self._rng = np.random.default_rng(seed if seed is not None else config.seed)
        self._tried: set = set()
        self._probs: Optional[np.ndarray] = None

    def propose(self, concept_catalog, engine) -> EvalRequest:
        if self.is_done():
            raise StopIteration("budget exhausted")
        space = self.policy.space
        if self._probs is None:
            x = self.policy.features(engine.initializer.scenario, self.embed) if self.policy.in_dim else None
            self._probs = self.policy.distribution(x)
        catalog = {c.id: c for c in concept_catalog}
        want = max(1, min(self.config.probes_per_state, self.config.max_scenes - self.scenes_evaluated))
        proposals = []
        while len(proposals) < want:
            free = [i for i in range(len(space.comps)) if i not in self._tried]
            if not free:
                break
            k = want - len(proposals)
            p = self._probs[free]
            for i in [free[j] for j in self._rng.choice(len(free), min(k, len(free)), False, p / p.sum())]:
                self._tried.add(i)
                proposal = build_proposal(space.ids(space.comps[i]), catalog, engine)
                if proposal is not None:
                    proposals.append(proposal)
        if not proposals:
            raise StopIteration("no untried composition left")
        return EvalRequest(proposals=proposals, n_samples=self.config.n_samples)

    def _update_internal(self, result) -> None:
        pass

    def _get_checkpoint_state(self) -> dict:
        return {**super()._get_checkpoint_state(), "tried": sorted(self._tried)}

    def _restore_checkpoint_state(self, state: dict) -> None:
        super()._restore_checkpoint_state(state)
        self._tried = set(state.get("tried", []))
