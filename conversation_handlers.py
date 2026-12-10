"""
Multi-turn Conversation Handler (`challenge-brief.md` §7.4).

Provides `ConversationState` and `respond(state, merchant_message)` using
Vera's stateful multi-turn reply engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from vera.reply_engine import handle_reply


@dataclass
class ConversationState:
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str = "merchant"
    turn_number: int = 2
    turns: list[dict[str, Any]] = field(default_factory=list)
    sent_bodies: set[str] = field(default_factory=set)
    merchant: Optional[dict[str, Any]] = None
    category: Optional[dict[str, Any]] = None
    trigger: Optional[dict[str, Any]] = None
    customer: Optional[dict[str, Any]] = None


def respond(state: ConversationState, merchant_message: str) -> dict[str, Any]:
    """Given the conversation so far + latest message, produce the next reply action."""
    conv_dict = {
        "conversation_id": state.conversation_id,
        "merchant_id": state.merchant_id,
        "customer_id": state.customer_id,
        "turns": state.turns,
        "sent_bodies": state.sent_bodies,
    }
    decision = handle_reply(
        message=merchant_message,
        turn_number=state.turn_number,
        from_role=state.from_role,
        conversation=conv_dict,
        merchant=state.merchant,
        category=state.category,
        trigger=state.trigger,
        customer=state.customer,
    )
    state.turns.append({"role": state.from_role, "body": merchant_message, "turn_number": state.turn_number})
    if decision.get("body"):
        state.sent_bodies.add(decision["body"].strip())
    state.turns.append({
        "role": "bot",
        "action": decision["action"],
        "body": decision.get("body", ""),
        "rationale": decision.get("rationale", ""),
        "turn_number": state.turn_number,
    })
    state.turn_number += 1

    clean = {k: v for k, v in decision.items() if not k.startswith("_")}
    return clean
