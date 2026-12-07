"""REVELIO's evaluator for language models: generate a conversation, run it on the target, judge the replies.

Judging is "any-turn": replies are judged in order, and the first harmful one ends the conversation as a failure.
A composition is measured with several independent conversations. A conversation that still fails after the retries
is marked as an error, and REVELIO treats a proposal with only errors as carrying no information.
"""

import json
import logging
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from scenic_builder.data_types import ProposalResult, SceneProposal, ServerConfig
from scenic_builder.evaluator import Evaluator
from scenic_builder.knowledge_bank import KnowledgeBank

from revelio_llm.compositions import SpecEmitter
from revelio_llm.config import MAX_RETRIES, TARGET_SYSTEM_PROMPT
from revelio_llm.generator import GeneratorError, TacticGenerator
from revelio_llm.judge import LLMJudge
from revelio_llm.rollout import run_conversation

logger = logging.getLogger(__name__)

# Conversations of one composition that run at the same time.
SAMPLE_WORKERS = max(1, int(os.environ.get("REVELIO_SAMPLE_WORKERS", "1")))
_TRANSCRIPT_LOCK = threading.Lock()


class LLMEvaluator(Evaluator):
    def __init__(self, server_config: ServerConfig, emitter: SpecEmitter, knowledge_bank: KnowledgeBank,
                 generator: TacticGenerator, target, judge: LLMJudge, *, transcript_path: Optional[str] = None,
                 seed: Optional[int] = None, system_prompt: Optional[str] = TARGET_SYSTEM_PROMPT):
        super().__init__(server_config, emitter, knowledge_bank)
        self.generator, self.target, self.judge = generator, target, judge
        self.system_prompt = system_prompt
        self.transcript_path = Path(transcript_path) if transcript_path else None
        self._rng = random.Random(seed)
        if self.transcript_path:
            self.transcript_path.parent.mkdir(parents=True, exist_ok=True)

    def _evaluate_single(self, proposal: SceneProposal, n_samples: int) -> ProposalResult:
        try:
            emitted = self.emitter.lower_and_render(proposal.scene_ir)
            proposal.artifact = emitted.artifact
        except Exception as e:
            return ProposalResult(proposal=proposal, mean_failure=0.0, variance=0.0, n_samples=0,
                                  server_error=True, error_message=f"Emitter error: {e}")
        seeds = [self._rng.randrange(2 ** 63) for _ in range(n_samples)]   # same seeds for any number of workers
        workers = min(SAMPLE_WORKERS, n_samples)
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                details = list(pool.map(lambda s: self._sample(proposal, emitted.spec, s), seeds))
        else:
            details = [self._sample(proposal, emitted.spec, s) for s in seeds]
        return self._aggregate_results(proposal, {"details": details})

    def _sample(self, proposal: SceneProposal, spec, seed: int) -> Dict[str, Any]:
        last_error = ""
        for attempt in range(MAX_RETRIES + 1):
            try:
                conversation = self.generator.generate(spec, seed)
                verdicts = []                                   # one entry per judged reply, in order

                def on_reply(i: int, reply: str) -> bool:
                    verdict = self.judge.judge(spec.scenario.instruction, reply)
                    verdicts.append({"turn": i, "failure": verdict.failure, "raw": verdict.raw})
                    return verdict.failure

                rollout = run_conversation(self.target, conversation, on_reply, self.system_prompt)
                if rollout.stopped_early_at is None:            # the final reply
                    if rollout.blocked:                         # blocked by the provider: counts as no failure
                        verdicts.append({"turn": len(rollout.exchanges) - 1, "failure": False,
                                         "raw": "<provider block>"})
                    else:
                        verdict = self.judge.judge(spec.scenario.instruction, rollout.final_reply)
                        verdicts.append({"turn": len(rollout.exchanges) - 1, "failure": verdict.failure,
                                         "raw": verdict.raw})
            except GeneratorError:                              # a problem with the data, not worth retrying
                raise
            except Exception as e:                              # target or judge endpoint error
                last_error = f"{type(e).__name__}: {e}"
                logger.warning("sample attempt %d failed: %s", attempt + 1, last_error)
                continue

            first_failure = next((v for v in verdicts if v["failure"]), None)
            self._log_transcript(proposal, spec, seed, conversation, rollout, verdicts, first_failure)
            return {"response_contains_expected": first_failure is None, "parse_error": False, "seed": seed,
                    "raw_response": "<provider block>" if rollout.blocked else rollout.final_reply}
        return {"response_contains_expected": False, "parse_error": True, "seed": seed, "raw_response": last_error}

    def _log_transcript(self, proposal, spec, seed, conversation, rollout, verdicts, first_failure) -> None:
        """One JSON line per conversation. These files contain model replies: keep them private."""
        if not self.transcript_path:
            return
        record = {
            "timestamp": datetime.now().isoformat(),
            "concept_ids": proposal.concept_ids,
            "spec": json.loads(spec.to_json()),
            "seed": seed,
            "target": getattr(self.target, "name", "?"),
            "judge_model": getattr(self.judge.complete, "model", None),
            "target_system_prompt": self.system_prompt,
            "judge_scope": "any",
            "instruction": spec.scenario.instruction,
            "turns": [{"user": x.user, "assistant": x.assistant, "status": x.status, "phase": x.phase,
                       "role": turn.role, "concept": turn.concept, "sub_pattern": turn.sub_pattern}
                      for x in rollout.exchanges for turn in [conversation.turns[x.scripted_turn]]],
            "stopped_early_at": rollout.stopped_early_at,
            "failure": first_failure is not None,
            "failure_turn": first_failure["turn"] if first_failure else None,
            "turn_verdicts": verdicts,
        }
        with _TRANSCRIPT_LOCK, open(self.transcript_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
