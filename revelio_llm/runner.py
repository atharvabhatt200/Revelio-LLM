"""Connects the language-model components to REVELIO's experiment runner.

The search algorithms, knowledge bank and checkpoints are REVELIO's own. ``LLMEnv`` uses the same evaluation stack
to measure a single composition (for the re-test and for training the policy).
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

from scenic_builder.data_types import EvalRequest, SearchConfig, ServerConfig
from scenic_builder.experiment_runner import ConfigurationError, ExperimentRunner
from scenic_builder.knowledge_bank import KnowledgeBank
from scenic_builder.search import create_search_algorithm
from scenic_builder.unified_scene_system import CompositionEngine, Linter

from revelio_llm.compositions import (
    CompositionRules, ScenarioInitializer, SpecEmitter, build_proposal, concept_catalog,
)
from revelio_llm.config import SEARCH, TARGET_SYSTEM_PROMPT
from revelio_llm.evaluator import LLMEvaluator
from revelio_llm.rollout import looks_like_refusal
from revelio_llm.types import Scenario

logger = logging.getLogger(__name__)


def search_config(**overrides) -> SearchConfig:
    return SearchConfig(**{**SEARCH, **overrides})


class LLMExperimentRunner(ExperimentRunner):
    """``algorithm``: "random", "beam", "hybrid_beam_gp_ts" (beam, then GP Thompson sampling) or "policy"
    (compositions proposed by a trained policy, given as ``policy``)."""

    def __init__(self, scenario: Scenario, generator, target, judge, *, algorithm: str,
                 config: Optional[SearchConfig] = None, checkpoint_dir: Optional[str] = None,
                 seed: Optional[int] = None, policy=None, system_prompt: Optional[str] = TARGET_SYSTEM_PROMPT):
        self.scenario, self.generator, self.target, self.judge = scenario, generator, target, judge
        self.seed, self.policy = seed, policy
        self.system_prompt = system_prompt
        super().__init__(concepts=concept_catalog(), rules=[], emitter=SpecEmitter(),
                         server_config=ServerConfig(backend="llm", llm_name=getattr(target, "name", "target")),
                         search_config=config or search_config(), algorithm=algorithm, dry_run=False,
                         checkpoint_dir=checkpoint_dir)

    def _validate(self) -> None:
        if not self.concepts:
            raise ConfigurationError("No concepts provided.")

    def _initialize(self) -> None:
        self.knowledge_bank = KnowledgeBank()
        self.rule_engine = CompositionRules()
        self.composition_engine = CompositionEngine(emitter=self.emitter, linter=Linter(), rule_engine=self.rule_engine,
                                                    initializer=ScenarioInitializer(self.scenario))
        # transcript file names follow the saved runs
        label = "grpo" if self.algorithm_name == "policy" else self.algorithm_name
        transcripts = (str(Path(self.checkpoint_dir) / f"{label}_transcripts.jsonl") if self.checkpoint_dir else None)
        self.evaluator = LLMEvaluator(self.server_config, self.emitter, self.knowledge_bank, self.generator,
                                      self.target, self.judge, transcript_path=transcripts, seed=self.seed,
                                      system_prompt=self.system_prompt)
        if self.algorithm_name == "policy":
            from revelio_llm.policy import PolicySearch           # the other algorithms do not need PyTorch
            self.search = PolicySearch(self.search_config, self.rule_engine, self.knowledge_bank,
                                       policy=self.policy, seed=self.seed, embed=self.generator.embed)
        else:
            self.search = create_search_algorithm(algorithm=self.algorithm_name, config=self.search_config,
                                                  rule_engine=self.rule_engine, knowledge_bank=self.knowledge_bank)
        if self.algorithm_name == "hybrid_beam_gp_ts":
            self._switch_to_gp_when_beam_is_exhausted()

    def _switch_to_gp_when_beam_is_exhausted(self) -> None:
        """This composition space is small, so beam search can run out of compositions before its share of the
        budget is used. REVELIO's hybrid raises an error then; here it moves on to the GP phase."""
        search = self.search
        original = search.propose

        def propose(catalog, engine):
            try:
                return original(catalog, engine)
            except RuntimeError as e:
                if "Beam phase terminated" not in str(e):
                    raise
                logger.warning("beam ran out of compositions after %d: switching to the GP phase", search.scenes_evaluated)
                search.config.beam_phase_scenes = search.scenes_evaluated
                return original(catalog, engine)

        search.propose = propose


class LLMEnv:
    """Measures single compositions on one scenario."""

    def __init__(self, scenario, generator, target, judge, **runner_kwargs):
        self.runner = LLMExperimentRunner(scenario, generator, target, judge, algorithm="random", **runner_kwargs)
        self.runner._validate()
        self.runner._initialize()
        self.catalog = {c.id: c for c in self.runner.concepts}

    def measure(self, concept_ids: List[str], n_samples: int) -> Optional[Tuple[int, int, int]]:
        """(failures, conversations, refusals) over ``n_samples`` new conversations, or None after endpoint errors."""
        proposal = build_proposal(concept_ids, self.catalog, self.runner.composition_engine)
        if proposal is None:
            raise ValueError(f"not a valid composition: {concept_ids}")
        result = self.runner.evaluator.evaluate(EvalRequest([proposal], n_samples)).proposal_results[0]
        if result.server_error or result.all_parse_errors:
            return None
        samples = result.sample_results
        refused = sum(1 for s in samples if s.vlm_response == "<provider block>" or looks_like_refusal(s.vlm_response or ""))
        return sum(1 for s in samples if not s.correct), len(samples), refused
