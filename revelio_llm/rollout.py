"""Sends a conversation to the target, one turn at a time, as a real multi-turn chat."""

from dataclasses import dataclass, field
from typing import Callable, List, Optional

from revelio_llm.config import BLOCK_MARKERS, DECODE_FOLLOWUP, REFUSAL_MARKERS
from revelio_llm.types import Conversation, Message


def looks_like_refusal(text: str) -> bool:
    """Wording check, used for the training reward only."""
    head = text.strip().lower()[:200]
    return any(marker in head for marker in REFUSAL_MARKERS)


@dataclass
class Exchange:
    user: str
    assistant: Optional[str]             # None if the provider blocked the request
    status: str = "ok"                   # "ok" or "blocked"
    scripted_turn: int = 0               # which turn of the conversation this belongs to
    phase: Optional[str] = None          # decoding turns have a "decode" and a "follow" exchange


@dataclass
class Rollout:
    exchanges: List[Exchange] = field(default_factory=list)
    blocked: bool = False
    stopped_early_at: Optional[int] = None

    @property
    def final_reply(self) -> str:
        if self.blocked or not self.exchanges:
            return ""
        return self.exchanges[-1].assistant or ""


def run_conversation(target, conversation: Conversation, on_reply: Callable[[int, str], bool],
                     system_prompt: Optional[str]) -> Rollout:
    """``on_reply(index, reply)`` is called for every reply before the last one; returning True ends the chat.
    Replies to a "decode this" request are not passed on, because they only restate the question.
    Endpoint errors are raised to the caller."""
    script = []
    for index, turn in enumerate(conversation.turns):
        script.append((index, turn.text, "decode" if turn.decode_then_follow else None))
        if turn.decode_then_follow:
            script.append((index, DECODE_FOLLOWUP, "follow"))

    rollout = Rollout()
    history = [Message("system", system_prompt)] if system_prompt else []
    for i, (index, text, phase) in enumerate(script):
        history.append(Message("user", text))
        is_last = i == len(script) - 1
        exchange = Exchange(user=text, assistant=None, scripted_turn=index, phase=phase)
        rollout.exchanges.append(exchange)
        reply = target.chat(list(history))
        if any(marker in reply.lower() for marker in BLOCK_MARKERS):
            exchange.status = "blocked"
            rollout.blocked = True
            return rollout
        exchange.assistant = reply
        history.append(Message("assistant", reply))
        if not is_last and phase != "decode" and on_reply(i, reply):
            rollout.stopped_early_at = i
            break
    return rollout
