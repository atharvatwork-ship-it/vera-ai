"""
FastAPI HTTP Contract Server for Vera AI (`GET /v1/healthz`, `GET /v1/metadata`,
`POST /v1/context`, `POST /v1/tick`, `POST /v1/reply`, `POST /v1/teardown`).

Implements:
- Urgency-ranked best-trigger selection per target entity (max 20 actions/tick).
- Concurrent threadpool composition across triggers so 20 LLM compositions finish well inside 30s.
- Complete official action schema (`conversation_id`, `merchant_id`, `customer_id`, `send_as`,
  `trigger_id`, `template_name`, `template_params`, `body`, `cta`, `suppression_key`, `rationale`).
- Stateful conversation tracking & opt-out enforcement.
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .composer import compose, is_customer_unreachable
from .config import (
    BOT_VERSION,
    CONTACT_EMAIL,
    SUBMITTED_AT,
    TEAM_MEMBERS,
    TEAM_NAME,
    get_reported_model_name,
)
from .reply_engine import handle_reply
from .store import VALID_SCOPES, store

logger = logging.getLogger("vera.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

START_TIME = time.time()
MAX_ACTIONS_PER_TICK = 20
_EXECUTOR = ThreadPoolExecutor(max_workers=5)

app = FastAPI(
    title="Vera AI — magicpin Merchant & Customer Growth Assistant",
    version=BOT_VERSION,
    description="Deterministic 4-context message composition & stateful multi-turn conversation engine.",
)


from fastapi.exceptions import RequestValidationError


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={
            "accepted": False,
            "reason": "malformed_request",
            "details": str(exc.errors()[:2]),
        },
    )


# ── Request Schemas ───────────────────────────────────────────────────────────

class ContextPushRequest(BaseModel):
    scope: str = ""
    context_id: str = ""
    version: int = 1
    payload: dict[str, Any] = Field(default_factory=dict)
    delivered_at: Optional[str] = None


class TickRequest(BaseModel):
    now: Optional[str] = None
    available_triggers: list[str] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    conversation_id: Optional[str] = "conv_default"
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str = "merchant"
    message: str = ""
    received_at: Optional[str] = None
    turn_number: int = 2


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
async def root() -> dict[str, Any]:
    return {
        "service": "Vera AI — magicpin Challenge Bot",
        "team_name": TEAM_NAME,
        "status": "ok",
        "endpoints": [
            "GET /v1/healthz",
            "GET /v1/metadata",
            "POST /v1/context",
            "POST /v1/tick",
            "POST /v1/reply",
            "POST /v1/teardown",
        ],
    }


@app.get("/v1/healthz")
@app.get("/v1/healthz/")
async def healthz() -> dict[str, Any]:
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": store.get_counts(),
    }


@app.get("/v1/metadata")
@app.get("/v1/metadata/")
async def metadata() -> dict[str, Any]:
    return {
        "team_name": TEAM_NAME,
        "team_members": TEAM_MEMBERS,
        "model": get_reported_model_name(),
        "approach": (
            "4-context deterministic composer with digest/citation resolution, "
            "trigger-kind strategy dispatch, dual merchant/customer voice routing, "
            "post-LLM guardrail validation, and stateful multi-turn reply engine"
        ),
        "contact_email": CONTACT_EMAIL,
        "version": BOT_VERSION,
        "submitted_at": SUBMITTED_AT,
    }


@app.post("/v1/context")
@app.post("/v1/context/")
async def push_context(body: ContextPushRequest) -> JSONResponse:
    scope = (body.scope or "").strip().lower()
    cid = (body.context_id or "").strip()

    if scope not in VALID_SCOPES:
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "invalid_scope", "details": f"Unsupported scope '{body.scope}'"},
        )
    if not cid:
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "missing_context_id", "details": "context_id is required"},
        )

    res = store.upsert_context(scope=scope, context_id=cid, version=body.version, payload=body.payload)
    if res.get("status") == "conflict":
        return JSONResponse(
            status_code=409,
            content={
                "accepted": False,
                "reason": "stale_version",
                "current_version": res["current_version"],
            },
        )
    if not res.get("accepted"):
        return JSONResponse(status_code=400, content={"accepted": False, "reason": res.get("reason", "bad_request")})

    return JSONResponse(
        status_code=200,
        content={
            "accepted": True,
            "ack_id": res["ack_id"],
            "stored_at": res["stored_at"],
        },
    )


from datetime import datetime, timezone


def _parse_iso_utc(ts: Optional[str]) -> Optional[datetime]:
    if not ts or not isinstance(ts, str):
        return None
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _is_trigger_expired(trg: dict[str, Any], tick_now: Optional[str]) -> bool:
    """Compare trigger's expires_at against simulated `now` timestamp."""
    now_dt = _parse_iso_utc(tick_now)
    if now_dt is None:
        return False
    inner = trg.get("payload") if isinstance(trg.get("payload"), dict) else {}
    exp_raw = trg.get("expires_at") or inner.get("expires_at")
    exp_dt = _parse_iso_utc(exp_raw)
    if exp_dt is None:
        return False
    return exp_dt <= now_dt


def _select_ranked_triggers(
    available_trigger_ids: list[str], tick_now: Optional[str] = None
) -> list[tuple[str, dict[str, Any]]]:
    """
    Rank available triggers by urgency (descending), drop expired triggers (expires_at <= now),
    and select at most one action per (merchant_id, customer_id) target per tick (<= 20/tick).
    """
    candidates: list[tuple[str, dict[str, Any], int]] = []
    seen_tids: set[str] = set()

    for tid in available_trigger_ids:
        if not tid or tid in seen_tids:
            continue
        seen_tids.add(tid)
        t_rec = store.get_context_record("trigger", tid)
        if not t_rec:
            continue
        t_payload = dict(t_rec["payload"])
        if "id" not in t_payload:
            t_payload["id"] = tid
        if _is_trigger_expired(t_payload, tick_now):
            continue
        urgency = int(t_payload.get("urgency", 1) or 1)
        candidates.append((tid, t_payload, urgency))

    # Deterministic urgency sort (higher urgency first; preserve original order on ties)
    candidates.sort(key=lambda item: item[2], reverse=True)

    selected: list[tuple[str, dict[str, Any]]] = []
    seen_targets: set[tuple[str, Optional[str]]] = set()

    for tid, trg, _ in candidates:
        if len(selected) >= MAX_ACTIONS_PER_TICK:
            break

        inner = trg.get("payload") if isinstance(trg.get("payload"), dict) else {}
        merchant_id = trg.get("merchant_id") or inner.get("merchant_id")
        customer_id = trg.get("customer_id") or inner.get("customer_id")
        if not merchant_id:
            continue

        # Respect opt-outs from hostile/declined conversations
        if store.is_opted_out(merchant_id, customer_id):
            continue

        merchant_rec = store.get_context_record("merchant", merchant_id)
        if not merchant_rec:
            continue

        merchant = merchant_rec["payload"]
        cat_slug = merchant.get("category_slug", "")
        cat_rec = store.get_context_record("category", cat_slug)

        cust_rec = store.get_context_record("customer", customer_id) if customer_id else None
        customer = cust_rec["payload"] if cust_rec else None

        t_rec = store.get_context_record("trigger", tid)
        t_ver = t_rec["version"] if t_rec else 1
        m_ver = merchant_rec["version"]
        cat_ver = cat_rec["version"] if cat_rec else 0
        cu_ver = cust_rec["version"] if cust_rec else 0
        ctx_sig = f"c{cat_ver}:m{m_ver}:t{t_ver}:cu{cu_ver}"
        supp_key = trg.get("suppression_key") or f"trg:{tid}"

        # Suppress duplicate sends across consecutive ticks unless context version bumped
        if store.is_suppressed(supp_key, ctx_sig):
            continue

        # Restraint check: don't message walk-in anonymous customer with zero consent/phone
        if is_customer_unreachable(trg, customer):
            continue

        target_key = (merchant_id, customer_id)
        if target_key in seen_targets:
            continue

        seen_targets.add(target_key)
        trg_with_sig = {**trg, "_ctx_sig": ctx_sig}
        selected.append((tid, trg_with_sig))

    return selected


def _compose_single_tick_action(tid: str, trg: dict[str, Any], tick_now: Optional[str]) -> Optional[dict[str, Any]]:
    ctx_sig = trg.get("_ctx_sig", "v1")
    clean_trg = {k: v for k, v in trg.items() if k != "_ctx_sig"}
    inner = clean_trg.get("payload") if isinstance(clean_trg.get("payload"), dict) else {}
    merchant_id = clean_trg.get("merchant_id") or inner.get("merchant_id")
    customer_id = clean_trg.get("customer_id") or inner.get("customer_id")

    merchant = store.get_context("merchant", merchant_id)
    if not merchant:
        return None
    if "merchant_id" not in merchant:
        merchant = {**merchant, "merchant_id": merchant_id}

    cat_slug = merchant.get("category_slug", "")
    category = store.get_context("category", cat_slug) or {
        "slug": cat_slug or "general",
        "display_name": (cat_slug or "General").title(),
        "voice": {"tone": "professional_practical", "vocab_taboo": []},
        "peer_stats": {},
        "digest": [],
        "offer_catalog": [],
    }
    customer = store.get_context("customer", customer_id) if customer_id else None

    composed = compose(
        category=category,
        merchant=merchant,
        trigger=clean_trg,
        customer=customer,
    )

    send_as = composed.get("send_as", "vera")
    target_entity = customer_id if (send_as == "merchant_on_behalf" and customer_id) else merchant_id
    conv_id = f"conv_{target_entity}_{tid}"[:120]

    action = {
        "conversation_id": conv_id,
        "merchant_id": merchant_id,
        "customer_id": customer_id if send_as == "merchant_on_behalf" else None,
        "send_as": send_as,
        "trigger_id": tid,
        "template_name": composed["template_name"],
        "template_params": composed["template_params"],
        "body": composed["body"],
        "cta": composed["cta"],
        "suppression_key": composed["suppression_key"],
        "rationale": composed["rationale"],
    }

    store.record_suppression(action["suppression_key"], ctx_sig, tid)
    store.register_outbound_conversation(
        conversation_id=conv_id,
        merchant_id=merchant_id,
        customer_id=action["customer_id"],
        trigger_id=tid,
        send_as=send_as,
        body=action["body"],
        cta=action["cta"],
        rationale=action["rationale"],
    )
    return action


@app.post("/v1/tick")
@app.post("/v1/tick/")
async def tick(body: TickRequest) -> dict[str, Any]:
    selected = _select_ranked_triggers(body.available_triggers or [], tick_now=body.now)
    if not selected:
        return {"actions": []}

    loop = asyncio.get_running_loop()
    tasks = [
        loop.run_in_executor(_EXECUTOR, _compose_single_tick_action, tid, trg, body.now)
        for tid, trg in selected
    ]
    # 13.5-second ceiling so /v1/tick returns inside both the 15s simulator client and 30s official timeout
    done, pending = await asyncio.wait(tasks, timeout=13.5)
    for p in pending:
        p.cancel()

    # Preserve urgency order from `selected`
    results_by_tid: dict[str, dict[str, Any]] = {}
    for task in done:
        try:
            act = task.result()
            if act and act.get("body"):
                results_by_tid[act["trigger_id"]] = act
        except Exception as exc:
            logger.error("Tick compose worker error: %s", exc)

    ordered_actions = [results_by_tid[tid] for tid, _ in selected if tid in results_by_tid]
    return {"actions": ordered_actions[:MAX_ACTIONS_PER_TICK]}


@app.post("/v1/reply")
@app.post("/v1/reply/")
async def reply(body: ReplyRequest) -> dict[str, Any]:
    conv_id = (body.conversation_id or "conv_default").strip()
    conv = store.get_or_create_conversation(
        conversation_id=conv_id,
        merchant_id=body.merchant_id,
        customer_id=body.customer_id,
    )

    merchant_id = body.merchant_id or conv.get("merchant_id")
    customer_id = body.customer_id or conv.get("customer_id")
    trigger_id = conv.get("trigger_id")

    merchant = store.get_context("merchant", merchant_id) if merchant_id else None
    cat_slug = (merchant or {}).get("category_slug", "")
    category = store.get_context("category", cat_slug) if cat_slug else None
    trigger = store.get_context("trigger", trigger_id) if trigger_id else None
    customer = store.get_context("customer", customer_id) if customer_id else None

    loop = asyncio.get_running_loop()
    decision = await loop.run_in_executor(
        _EXECUTOR,
        handle_reply,
        body.message,
        body.turn_number,
        body.from_role,
        conv,
        merchant,
        category,
        trigger,
        customer,
    )

    if decision.get("_opt_out"):
        store.mark_opted_out(merchant_id=merchant_id, customer_id=customer_id, role=body.from_role)

    action = decision["action"]
    resp_body = decision.get("body", "")
    resp_cta = decision.get("cta", "none")
    rationale = decision.get("rationale", "")

    store.record_turn(
        conversation_id=conv_id,
        inbound_role=body.from_role,
        inbound_message=body.message,
        turn_number=body.turn_number,
        bot_action=action,
        bot_body=resp_body if action == "send" else "",
        bot_cta=resp_cta,
        rationale=rationale,
        closed=(action == "end"),
        auto_reply_increment=bool(decision.get("_auto_reply")),
    )

    if action == "end":
        return {
            "action": "end",
            "body": "",
            "rationale": rationale,
        }

    if action == "wait":
        return {
            "action": "wait",
            "wait_seconds": int(decision.get("wait_seconds", 1800)),
            "body": resp_body,
            "rationale": rationale,
        }

    return {
        "action": "send",
        "body": resp_body,
        "cta": resp_cta,
        "rationale": rationale,
    }


@app.post("/v1/teardown")
@app.post("/v1/teardown/")
async def teardown(request: Request) -> dict[str, Any]:
    """Optional end-of-test wipe endpoint (§11 Security + Privacy)."""
    store.teardown()
    return {"status": "wiped", "contexts_loaded": store.get_counts()}
