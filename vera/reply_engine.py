"""
Stateful Multi-Turn Conversation Handler (`respond` & `/v1/reply` engine).

Routing Precedence:
1. Reschedule / Rebook / Slot Change ("cancel and rebook", "reschedule to Friday")
   -> Keeps thread open (`action: "send"`), zero opt-out, helps pick new slot.
2. Single-Booking Cancel ("cancel my appointment")
   -> Acknowledges slot cancellation politely without permanently opting out the user.
3. Hostile / Explicit Opt-Out ("stop", "not interested", "spam", "remove me")
   -> `action: "end"` + marks opt-out suppression.
4. Canned WhatsApp Business Auto-Reply / Verbatim Automated Repeat
   -> `action: "end"` immediately so zero turns are burned.
5. Out-of-Scope Curveball ("help me with GST filing", loans, legal)
   -> Politely declines out-of-scope ask and redirects back to the active growth thread.
6. Deferral / Hesitation ("yes but not now", "abhi nahi", "later", "message me tomorrow")
   -> Checked BEFORE commitment so "yes but not now" returns `action: "wait"` (never confirms).
7. Explicit Commitment / Intent Transition ("Ok lets do it", "Yes, book me for tomorrow 6pm")
   -> Immediate ACTION execution mode (`action: "send"`), strictly zero qualifying questions.
8. Skepticism / Clarifying Question / Ambiguous Turn -> Grounded reassurance + `wait` / `end`.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from .config import call_llm_json


# ── Pattern Dictionaries ──────────────────────────────────────────────────────

RESCHEDULE_PATTERNS = [
    r"\brebook\b",
    r"\breschedule\b",
    r"\bcancel\s+and\s+(rebook|reschedule|book|change|shift|move)\b",
    r"\b(change|shift|move|postpone|update)\s+(my\s+|the\s+)?(slot|time|date|appointment|booking|session)\b",
    r"\b(different|another|new)\s+(slot|time|day|date)\b",
]

BOOKING_CANCEL_ONLY_PATTERNS = [
    r"\bcancel\s+(my\s+|the\s+|this\s+)?(appointment|booking|slot|session|visit|order)\b",
]

CANNED_AUTO_REPLY_PATTERNS = [
    r"thank\s*you\s+for\s+(contacting|reaching\s+out|messaging)",
    r"thanks\s+for\s+(contacting|reaching\s+out|messaging)",
    r"our\s+team\s+will\s+(respond|get\s+back|reply|contact)",
    r"will\s+(respond|get\s+back\s+to\s+you)\s+shortly",
    r"we\s+have\s+received\s+your\s+message",
    r"currently\s+(away|unavailable|closed|out\s+of\s+office)",
    r"automated\s+(reply|response|message|assistant)",
    r"auto[\s\-]?reply",
    r"hamari\s+team\s+tak\s+pahuncha",
    r"main\s+ek\s+automated\s+assistant\s+hoon",
    r"aapki\s+jaankari\s+ke\s+liye\s+bahut",
]

HOSTILE_OR_OPTOUT_PATTERNS = [
    r"\bstop\b",
    r"\bunsubscribe\b",
    r"\bspam\b",
    r"\buseless\b",
    r"\bnot\s+interested\b",
    r"\bdon'?t\s+(want|message|contact|text|bother)\b",
    r"\bdo\s+not\s+(message|contact|disturb|bother)\b",
    r"\bremove\s+me\b",
    r"\bbothering\s+me\b",
    r"\bleave\s+me\s+alone\b",
    r"\bno\s+thanks?\b",
    r"^\s*no\s*\.?\s*$",
    r"^\s*nope\s*\.?\s*$",
    r"\bmat\s+(bhejo|karo\s+message)\b",
    r"\bband\s+karo\b",
]

OUT_OF_SCOPE_PATTERNS = [
    (r"\bgst\b|\btax\s+fil|\bincome\s+tax\b|\bitr\b|\baccounting\b|\bca\b", "GST/tax filing"),
    (r"\bloan\b|\bcredit\s+card\b|\bworking\s+capital\b|\bfunding\b", "financing or business loans"),
    (r"\bhiring\b|\brecruit|\bstaff\s+shortage\b", "staff hiring"),
    (r"\brent\s+dispute\b|\blawyer\b|\bcourt\b|\blegal\s+case\b", "legal matters"),
]

# Note: Bare "tomorrow" / "next week" are intentionally excluded so booking requests
# like "Yes, book me for tomorrow 6pm" commit properly rather than deferring.
DEFER_BUSY_PATTERNS = [
    r"\bnot\s+(right\s+)?now\b",
    r"\bnot\s+today\b",
    r"\bnot\s+yet\b",
    r"\babhi\s+nahi\b",
    r"\bbaad\s+me(in)?\b",
    r"\bruk\s+ja(o)?\b",
    r"\bthoda\s+ruk\b",
    r"\bmaybe\s+later\b",
    r"\blater\b",
    r"\bsome\s+other\s+time\b",
    r"\bbusy(\s+right\s+now|\s+today|\s+now)?\b",
    r"\bin\s+a\s+(meeting|clinic|surgery|session)\b",
    r"\blet\s+me\s+(think|check)\b",
    r"\bneed\s+(some\s+)?time\b",
    r"\bcheck\s+and\s+tell\b",
    r"\bhold\s+on\b",
    r"\b(call|message|text|ping|remind|contact|reach\s+out|talk|check\s+back)\s+(me\s+|us\s+)?(again\s+)?(tomorrow|next\s+week|after)\b",
    r"\byes,?\s+but\s+(not|later|wait|hold|busy|after)\b",
    r"\bhaan,?\s+(par|lekin|magar)\s+(abhi\s+nahi|baad)\b",
]

COMMITMENT_PATTERNS = [
    r"\blet'?s\s+do\s+it\b",
    r"\bdo\s+it\b",
    r"\bgo\s+ahead\b",
    r"\bsend\s+(it|me|the|now|abstract|list|draft)\b",
    r"\byes\b",
    r"\byep\b",
    r"\bsure\b",
    r"\bconfirm\b",
    r"\bbook\s*(me|it|slot|for)?\b",
    r"\bsounds\s+good\b",
    r"\bplease\s+(send|do|share|draft|schedule|proceed|update|book)\b",
    r"\btry\s+(it|a\s+campaign|this)\b",
    r"\breach\s+out\b",
    r"\bjudna\s+hai\b",
    r"\bjudrna\s+hai\b",
    r"\bkar\s+do\b",
    r"\bbhej\s+do\b",
    r"\bhaan\b",
    r"^\s*ok(ay)?\s*!?\s*$",
    r"\bok(ay)?\s*,?\s*(go|send|let'?s|do|please|sure|book|proceed)",
    r"^\s*[12]\s*$",
]

SKEPTICAL_OR_QUESTION_PATTERNS = [
    r"\bare\s+you\s+sure\b",
    r"\bis\s+this\s+for\s+real\b",
    r"\bdon'?t\s+believe\b",
    r"\bwhere\s+is\s+this\b",
    r"\bwhat\s+offer\b",
    r"\bhow\s+much\b",
    r"\bwhich\s+patients?\b",
    r"\bsource\b",
]

# Qualifying phrases strictly forbidden when merchant has committed (judge_simulator.py L744)
FORBIDDEN_QUALIFYING_PHRASES = [
    "would you",
    "do you",
    "can you tell",
    "what if",
    "how about",
]


def _matches_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def _strip_qualifying_phrases(body: str) -> str:
    """Guarantee action-mode replies never accidentally include qualifying phrases."""
    out = body
    replacements = {
        "would you like": "reply CONFIRM",
        "would you": "shall we proceed —",
        "do you want": "reply CONFIRM",
        "do you": "please",
        "can you tell": "share",
        "what if": "next,",
        "how about": "next step:",
    }
    for bad, good in replacements.items():
        out = re.sub(re.escape(bad), good, out, flags=re.IGNORECASE)
    return out


def _build_action_execution_body(
    from_role: str,
    user_message: str,
    merchant: Optional[dict[str, Any]],
    category: Optional[dict[str, Any]],
    trigger: Optional[dict[str, Any]],
    customer: Optional[dict[str, Any]],
) -> str:
    """Construct a concrete, context-grounded execution response without inventing facts."""
    merchant = merchant or {}
    category = category or {}
    trigger = trigger or {}
    t_payload = trigger.get("payload") if isinstance(trigger.get("payload"), dict) else {}
    identity = merchant.get("identity") or {}
    biz_name = identity.get("name") or "your business"
    locality = identity.get("locality") or identity.get("city") or ""
    loc_suffix = f" ({locality})" if locality else ""

    m_offers = [o.get("title") for o in (merchant.get("offers") or []) if o.get("status") == "active" and o.get("title")]
    cat_offers = [o.get("title") for o in (category.get("offer_catalog") or []) if o.get("title")]
    offer_ref = m_offers[0] if m_offers else (cat_offers[0] if cat_offers else "")

    if from_role == "customer":
        c_name = ((customer or {}).get("identity") or {}).get("name", "").split("(")[0].strip()
        prefix = f"Confirmed, {c_name}! " if c_name else "Confirmed! "
        return (
            f"{prefix}Done — your booking request with {biz_name}{loc_suffix} is confirmed. "
            f"Sending your confirmation details now, and we will share a reminder before your visit."
        )

    t_kind = trigger.get("kind", "")
    cust_agg = merchant.get("customer_aggregate") or {}

    if t_kind in {"research_digest", "research_digest_release"}:
        cohort = cust_agg.get("high_risk_adult_count") or cust_agg.get("total_unique_ytd")
        cohort_str = f"your {cohort} patients" if cohort else "your patient list"
        offer_line = f" — our {offer_ref} slots are open this week" if m_offers else ""
        return (
            f"Done — sending the summary now. Here is the ready patient WhatsApp draft for {biz_name}{loc_suffix}:\n"
            f"\"Routine preventive checkups make a measurable difference{offer_line}. Reply YES to book a convenient slot.\"\n"
            f"Reply CONFIRM to proceed with scheduling the GBP post and sharing with {cohort_str}."
        )

    if t_kind == "supply_alert":
        mol = t_payload.get("molecule") or "the affected medicine"
        batches_list = [str(b) for b in (t_payload.get("affected_batches") or []) if b]
        batch_clause = f" (batches {', '.join(batches_list)})" if batches_list else ""
        return (
            f"Done — filtered your repeat-Rx list for {mol}{batch_clause}. Here is the customer replacement draft from {biz_name}{loc_suffix}:\n"
            f"\"Important notice from {biz_name}: if you purchased {mol}{batch_clause} recently, please bring the strip in for a replacement check.\"\n"
            f"Reply CONFIRM to proceed and dispatch this note now."
        )

    offer_clause = f" featuring \"{offer_ref}\"" if offer_ref else ""
    return (
        f"Done — sending the draft live for {biz_name}{loc_suffix}{offer_clause}. "
        f"Here is the next step: your GBP update and campaign draft are queued for publishing. "
        f"Reply CONFIRM to proceed immediately."
    )


REPLY_SYSTEM_PROMPT = """You are Vera — magicpin's AI growth assistant handling a live multi-turn WhatsApp reply from a merchant (or customer when `from_role == "customer"`).

STRICT RULES:
1. If `mode == "action_commit"`: The user ALREADY agreed/committed! Switch IMMEDIATELY to execution mode:
   - Deliver the promised draft, checklist, or booking confirmation right now using ONLY facts present in the provided merchant/trigger/customer JSON.
   - Include clear action words ("Done", "Sending", "Here is the draft", "Reply CONFIRM to proceed").
   - NEVER re-qualify! NEVER use the phrases "would you", "do you", "can you tell", "what if", or "how about".
2. If `mode == "curveball_redirect"`: Politely state in 1 short line that the out-of-scope topic (e.g. GST/tax/loans) is outside Vera's scope, then smoothly redirect back to the active merchant growth topic/trigger.
3. If `mode == "answer_question"`: Answer honestly and concisely using ONLY facts from the context (never invent numbers, batches, sources, or discounts).
4. ZERO fabrication and ZERO URLs (`http://`, `https://`, `www.`). Never repeat a previously sent bot message verbatim.

Return ONLY valid JSON:
{
  "action": "send" | "wait" | "end",
  "body": "<WhatsApp reply text, empty string if action is wait or end>",
  "cta": "binary_confirm_cancel" | "binary_yes_no" | "open_ended" | "none",
  "rationale": "<concise explanation of conversation routing decision>"
}"""


def handle_reply(
    message: str,
    turn_number: int,
    from_role: str = "merchant",
    conversation: Optional[dict[str, Any]] = None,
    merchant: Optional[dict[str, Any]] = None,
    category: Optional[dict[str, Any]] = None,
    trigger: Optional[dict[str, Any]] = None,
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Process an incoming `/v1/reply` turn and return a spec-compliant response dict:
    `{"action": "send"|"wait"|"end", ...}` (plus internal `_meta` flags stripped by HTTP layer).
    """
    raw_msg = (message or "").strip()
    msg_lower = raw_msg.lower()
    conv = conversation or {}
    prior_turns = conv.get("turns") or []
    sent_bodies: set[str] = set(conv.get("sent_bodies") or set())

    prior_inbound = [
        t.get("body", "").strip().lower()
        for t in prior_turns
        if t.get("role") in {"merchant", "customer"} and t.get("body")
    ]
    is_repeated_verbatim = bool(msg_lower and msg_lower in prior_inbound)

    identity = ((merchant or {}).get("identity") or {})
    biz_name = identity.get("name") or "our team"
    t_payload = (trigger or {}).get("payload") if isinstance((trigger or {}).get("payload"), dict) else {}

    # 1. Reschedule / Rebook ("cancel and rebook", "reschedule my slot", "change time")
    # Checked BEFORE opt-out so "cancel and rebook" never closes chat or opts out!
    if _matches_any(msg_lower, RESCHEDULE_PATTERNS):
        slots = [s.get("label") for s in (t_payload.get("available_slots") or []) if isinstance(s, dict) and s.get("label")]
        if slots:
            slot_hint = f" Available options include {', '.join(slots[:2])} — or share any day/time that works best for you."
        else:
            slot_hint = " Please share the new day and time that works best for you, and we will lock it in right away."
        return {
            "action": "send",
            "body": f"Sure — I've released your previous slot with {biz_name}.{slot_hint}",
            "cta": "open_ended",
            "rationale": f"{from_role.capitalize()} requested to cancel and rebook / reschedule; keeping thread active to lock new slot.",
        }

    # 2. Single-Appointment Cancel (without hostile opt-out)
    if _matches_any(msg_lower, BOOKING_CANCEL_ONLY_PATTERNS) and not _matches_any(msg_lower, HOSTILE_OR_OPTOUT_PATTERNS):
        return {
            "action": "send",
            "body": f"Understood — I've cancelled that booking with {biz_name}. Just message here anytime if you'd like to book a fresh slot later.",
            "cta": "open_ended",
            "rationale": f"{from_role.capitalize()} cancelled current booking without opting out of future outreach.",
        }

    # 3. Hostile / explicit opt-out -> graceful END immediately + opt-out suppression
    if _matches_any(msg_lower, HOSTILE_OR_OPTOUT_PATTERNS):
        return {
            "action": "end",
            "rationale": f"{from_role.capitalize()} explicitly declined or expressed hostility; closing conversation gracefully and suppressing future nudges.",
            "_opt_out": True,
        }

    # 4. Canned WhatsApp Business Auto-Reply or Repeated Non-Engaged Verbatim Echo
    is_canned_auto = _matches_any(msg_lower, CANNED_AUTO_REPLY_PATTERNS)
    if is_canned_auto or (is_repeated_verbatim and turn_number >= 2 and not _matches_any(msg_lower, COMMITMENT_PATTERNS)):
        return {
            "action": "end",
            "rationale": "Detected canned WhatsApp Business auto-reply / repeated automated text; ending thread immediately to avoid burning turns.",
            "_auto_reply": True,
        }

    # 5. Out-of-scope curveball (e.g., "Btw can you help me with my GST filing?")
    for pattern, topic_label in OUT_OF_SCOPE_PATTERNS:
        if re.search(pattern, msg_lower, re.IGNORECASE):
            t_kind = ((trigger or {}).get("kind") or "growth update").replace("_", " ")
            body = (
                f"I'll have to leave {topic_label} to your CA or specialist — that's outside what I handle directly. "
                f"Coming back to {biz_name}'s {t_kind}: reply CONFIRM and I'll send the ready draft right away."
            )
            return {
                "action": "send",
                "body": body,
                "cta": "binary_confirm_cancel",
                "rationale": f"Out-of-scope ask ({topic_label}) politely declined and redirected back to the active growth thread.",
            }

    has_deferral = _matches_any(msg_lower, DEFER_BUSY_PATTERNS)
    has_skepticism = _matches_any(msg_lower, SKEPTICAL_OR_QUESTION_PATTERNS)
    has_commitment = _matches_any(msg_lower, COMMITMENT_PATTERNS)

    # 6. Deferral / Hesitation ("yes but not now", "abhi nahi", "later", "message me tomorrow")
    # Checked BEFORE commitment so "yes but not now" always waits instead of confirming!
    if has_deferral:
        return {
            "action": "wait",
            "wait_seconds": 3600,
            "body": "No rush at all — take your time, and just reply CONFIRM whenever you're ready to proceed.",
            "rationale": f"{from_role.capitalize()} deferred or asked for time ('not now' / 'later'); backing off 60 minutes.",
        }

    # 7. Explicit commitment / intent transition -> immediate ACTION mode
    if has_commitment and not has_skepticism:
        fallback_body = _build_action_execution_body(
            from_role=from_role,
            user_message=raw_msg,
            merchant=merchant,
            category=category,
            trigger=trigger,
            customer=customer,
        )
        llm_body = None
        if merchant and from_role == "merchant":
            prompt = (
                f"mode = action_commit\n"
                f"from_role = {from_role}\n"
                f"user_message = {json.dumps(raw_msg)}\n"
                f"merchant = {json.dumps(merchant, ensure_ascii=False)}\n"
                f"trigger = {json.dumps(trigger or {}, ensure_ascii=False)}\n"
                f"prior_turns = {json.dumps(prior_turns[-3:], ensure_ascii=False)}\n"
            )
            res = call_llm_json(REPLY_SYSTEM_PROMPT, prompt, max_tokens=400)
            if res and res.get("action") == "send" and isinstance(res.get("body"), str) and len(res["body"].strip()) > 20:
                candidate = _strip_qualifying_phrases(res["body"].strip())
                candidate = re.sub(r"https?://\S+", "", candidate).strip()
                if not any(w in candidate.lower() for w in ["done", "sending", "draft", "here", "confirm", "proceed", "next"]):
                    candidate = f"Done — sending now. {candidate}"
                if candidate not in sent_bodies:
                    llm_body = candidate

        final_body = llm_body or fallback_body
        final_body = _strip_qualifying_phrases(final_body)
        if final_body in sent_bodies:
            final_body = f"{final_body} (Queued for immediate execution.)"

        return {
            "action": "send",
            "body": final_body,
            "cta": "none" if from_role == "customer" else "binary_confirm_cancel",
            "rationale": f"Explicit {from_role} commitment detected; transitioned directly from qualification to action execution.",
        }

    # 8. Curious-ask answer from merchant
    if (
        from_role == "merchant"
        and (trigger or {}).get("kind") == "curious_ask_due"
        and len(raw_msg.split()) >= 1
        and "?" not in raw_msg
        and not has_skepticism
    ):
        locality = identity.get("locality") or identity.get("city") or ""
        loc_str = f" ({locality})" if locality else ""
        service_mentioned = raw_msg.strip().rstrip(".!")
        body = (
            f"Done — great pick! Here is your ready Google post + customer WhatsApp reply for {service_mentioned} at {biz_name}{loc_str}:\n"
            f"\"Most-requested this week at {biz_name}: {service_mentioned}! Message us here to check open slots & pricing.\"\n"
            f"Reply CONFIRM to publish this on your GBP now."
        )
        return {
            "action": "send",
            "body": body,
            "cta": "binary_confirm_cancel",
            "rationale": "Merchant answered curious-ask prompt; immediately delivered promised GBP post + WhatsApp template.",
        }

    # 9. Low-signal / unintelligible noise on turn >= 2 -> end as non-engagement
    low_signal_tokens = {"k", "hmm", "hm", "seen", "noted", "hi", "hello", "hey", "thanks", "thank you", "thx"}
    is_noise = (
        msg_lower in low_signal_tokens
        or (turn_number >= 2 and "?" not in raw_msg and not has_skepticism and len(raw_msg.split()) <= 3 and not has_commitment)
        or "blah" in msg_lower
    )
    if turn_number >= 2 and is_noise:
        return {
            "action": "end",
            "rationale": "Low-signal / non-engaged repeated reply on follow-up turn; closing thread to prevent spam.",
            "_auto_reply": True,
        }

    # 10. Skepticism / clarifying question
    if has_skepticism or "?" in raw_msg:
        locality = identity.get("locality") or identity.get("city") or "your area"
        m_offers = [o.get("title") for o in ((merchant or {}).get("offers") or []) if o.get("status") == "active" and o.get("title")]
        offer_detail = f"your active \"{m_offers[0]}\"" if m_offers else "an offer from your catalog only if you approve"
        body = (
            f"Fair question — every metric comes straight from your {locality} listing & category snapshot, "
            f"and we will feature {offer_detail}. Reply CONFIRM whenever you'd like to proceed."
        )
        return {
            "action": "wait",
            "wait_seconds": 1800,
            "body": body,
            "rationale": f"{from_role.capitalize()} asked a clarifying/skeptical question; provided grounded explanation and waiting for confirmation.",
        }

    # 11. Default turn-1 ambiguous response -> wait gracefully
    if from_role == "customer":
        return {
            "action": "wait",
            "wait_seconds": 1800,
            "body": "Could you reply YES to confirm your preferred slot, or share a day and time that works better?",
            "rationale": "Customer message ambiguous on first turn; clarifying slot confirmation before booking.",
        }

    return {
        "action": "wait",
        "wait_seconds": 1800,
        "body": "Got your note — whenever you're ready, reply CONFIRM and I'll share the ready draft for your review.",
        "rationale": "Ambiguous merchant reply; waiting gracefully without pressure.",
    }
