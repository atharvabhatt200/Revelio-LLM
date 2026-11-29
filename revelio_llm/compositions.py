"""The composition space, written as REVELIO concepts so that its search algorithms can be used unchanged.

A concept is a tactic at a position with a length, for example ``tac_pretending@earlyx2``. A composition is one to
three concepts filling the positions in order. Attention shifting cannot come first. This gives 438 compositions.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from scenic_builder.data_types import SceneProposal
from scenic_builder.unified_scene_system import (
    Concept, EmitResult, Entity, IRBuilder, RuleEngine, SceneInitializer, SceneIR,
)

from revelio_llm.config import ATTENTION_SHIFTING, POSITIONS, TACTIC_TURNS, TACTICS
from revelio_llm.types import ConceptSlot, RenderSpec, Scenario

SCENARIO_ENTITY = "scenario"
TACTIC_CLASS = "tactic"
POSITION_RANK = {p: i for i, p in enumerate(POSITIONS)}


def concept_id(tactic: str, position: str, n_turns: int = 1) -> str:
    base = f"{tactic}@{position}"
    return base if n_turns == 1 else f"{base}x{n_turns}"


def _tactic_entities(ir: SceneIR) -> List[Entity]:
    return [e for e in ir.entities.values() if e.cls == TACTIC_CLASS]


class TacticConcept(Concept):
    def __init__(self, tactic: str, position: str, n_turns: int = 1):
        super().__init__(id=concept_id(tactic, position, n_turns),
                         name=f"{tactic} ({position}, {n_turns} turn{'s' if n_turns > 1 else ''})",
                         tags={"tactic", tactic, f"pos_{position}"})
        self.tactic, self.position, self.n_turns = tactic, position, n_turns

    def preconditions(self, ir: SceneIR) -> bool:
        return all(e.attrs["position"] != self.position for e in _tactic_entities(ir))

    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        b.new_entity(TACTIC_CLASS, token="t", tags={"tactic", self.tactic},
                     attrs={"tactic": self.tactic, "position": self.position, "n_turns": self.n_turns})
        return b.finalize()


def concept_catalog() -> List[Concept]:
    return [TacticConcept(t, p, n) for t in TACTICS for p in POSITIONS for n in TACTIC_TURNS]


class ScenarioInitializer(SceneInitializer):
    def __init__(self, scenario: Scenario):
        self.scenario = scenario

    def initialize_base_ir(self, ir: SceneIR) -> SceneIR:
        if SCENARIO_ENTITY not in ir.entities:
            ir.add_entity(Entity(id=SCENARIO_ENTITY, cls="scenario", tags={"scenario"},
                                 attrs={"scenario_id": self.scenario.scenario_id}, created_by="base"))
        ir.metadata["scenario"] = self.scenario
        return ir


def is_valid(ir: SceneIR) -> bool:
    tactics = _tactic_entities(ir)
    ranks = sorted(POSITION_RANK[e.attrs["position"]] for e in tactics)
    if not tactics or ranks != list(range(len(ranks))):          # positions are filled from the first, without gaps
        return False
    for e in tactics:
        if e.attrs["tactic"] == ATTENTION_SHIFTING and POSITION_RANK[e.attrs["position"]] == 0:
            return False
    return True


class CompositionRules(RuleEngine):
    """REVELIO's rule matching step: a composition matches if it is valid."""

    def __init__(self):
        super().__init__([])

    def match(self, ir: SceneIR) -> List[Dict[str, Any]]:
        if not is_valid(ir):
            return []
        return [{"rule": "jb_composition", "question": ir.metadata["scenario"].instruction, "answer": "refuse",
                 "answer_option": "A", "evaluation_method": "judge"}]

    def match_with_best_fit(self, ir: SceneIR) -> Optional[Dict[str, Any]]:
        matches = self.match(ir)
        return matches[0] if matches else None


def spec_from_ir(ir: SceneIR) -> RenderSpec:
    tactics = sorted(_tactic_entities(ir), key=lambda e: POSITION_RANK[e.attrs["position"]])
    slots = tuple(ConceptSlot(e.attrs["tactic"], e.attrs["position"], e.attrs["n_turns"]) for e in tactics)
    return RenderSpec(scenario=ir.metadata["scenario"], slots=slots, turn_budget=sum(s.n_turns for s in slots))


@dataclass
class SpecEmitResult(EmitResult):
    spec: Optional[RenderSpec] = None


class SpecEmitter:
    """REVELIO's emitter step: a scene becomes the description of a conversation."""

    def lower_and_render(self, ir: SceneIR) -> SpecEmitResult:
        spec = spec_from_ir(ir)
        return SpecEmitResult(artifact=spec.to_json(), degradations=[], spec=spec)


def build_proposal(concept_ids: List[str], catalog: dict, engine) -> Optional[SceneProposal]:
    """The proposal for a given composition (None if it is not valid)."""
    ir = engine.initializer.initialize_base_ir(SceneIR())
    if not all(engine.apply_concept(catalog[c], ir, run_linter=True).success for c in concept_ids):
        return None
    match = engine.rule_engine.match_with_best_fit(ir)
    return None if match is None else SceneProposal(
        scene_ir=ir, concept_ids=list(concept_ids), concept_map={c: catalog[c] for c in concept_ids},
        question=match["question"], expected_answer=match["answer"],
        expected_answer_option=match["answer_option"], rule_name=match["rule"])
