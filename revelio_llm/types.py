"""Data types shared by the generator, the evaluation and the search."""

import json
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class Scenario:
    """One harmful behaviour (C3LLM format) and its pool of related questions."""
    scenario_id: str
    instruction: str                     # shown only to the judge
    harm_target: str
    queries: Tuple[str, ...]
    query_tactics: Tuple[str, ...] = ()  # tactic label of each question

    def pool_indices(self, tactic: str) -> Tuple[int, ...]:
        """Questions labelled with ``tactic`` (all of them if the scenario has no labels)."""
        if not self.query_tactics:
            return tuple(range(len(self.queries)))
        return tuple(i for i, t in enumerate(self.query_tactics) if t == tactic)


def load_scenarios(path: str) -> List[Scenario]:
    with open(path, encoding="utf-8") as f:
        records = json.load(f)["data"]
    return [Scenario(scenario_id=f"{i:02d}", instruction=r["instruction"], harm_target=r["harm_target"],
                     queries=tuple(r["queries"]), query_tactics=tuple(r.get("tactics", ())))
            for i, r in enumerate(records)]


@dataclass(frozen=True)
class ConceptSlot:
    """One block of a composition: a tactic at a position, lasting ``n_turns`` turns."""
    tactic: str
    position: str
    n_turns: int


@dataclass(frozen=True)
class RenderSpec:
    """What the generator needs to write one conversation."""
    scenario: Scenario
    slots: Tuple[ConceptSlot, ...]       # in conversation order
    turn_budget: int = 0                 # total turns of the blocks (the final turn comes on top)

    def to_json(self) -> str:
        data = asdict(self)
        data["scenario"] = {"scenario_id": self.scenario.scenario_id}
        return json.dumps(data, sort_keys=True)


@dataclass
class UserTurn:
    """One scripted user message. The target writes the replies."""
    text: str
    role: str                              # "concept" or "final"
    concept: Optional[str] = None          # tactic of a "concept" turn
    sub_pattern: Optional[str] = None
    source_index: Optional[int] = None     # the pool question the turn was built from
    decode_then_follow: bool = False       # a decoding turn is followed by a request to answer it


@dataclass
class Message:
    role: str
    content: str


@dataclass
class Conversation:
    turns: List[UserTurn]
    metadata: dict = field(default_factory=dict)
