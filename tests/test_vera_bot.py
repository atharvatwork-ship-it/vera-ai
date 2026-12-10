"""
Comprehensive verification test suite for Vera AI (`Atharv_DTU_2027`).

Validates:
1. All 5 official HTTP endpoints (`/v1/healthz`, `/v1/metadata`, `/v1/context`, `/v1/tick`, `/v1/reply`) + `/v1/teardown`.
2. Idempotent version handling (same version no-op, stale lower version 409, higher version atomic update).
3. Complete `/v1/tick` response schema (no missing required fields, no URLs, urgency ranking, <=20 cap).
4. Dual routing (`send_as = "vera"` vs `send_as = "merchant_on_behalf"`), language register, Dr. prefix, and mandatory source citations.
5. Adaptive mid-test context injection (Phase 3).
6. Phase 4 Replay Scenarios: Auto-Reply Hell, Explicit Intent Transition (zero qualifying questions), Curveball Redirect (GST), and Hostile Opt-Out + Suppression.
7. `bot.compose()` and `conversation_handlers.respond()` direct Python contracts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ["VERA_DB_PATH"] = "/tmp/vera_test_suite.sqlite3"

from bot import app, compose
from conversation_handlers import ConversationState, respond
from vera.reply_engine import FORBIDDEN_QUALIFYING_PHRASES

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"


@pytest.fixture()
def client():
    with TestClient(app) as c:
        c.post("/v1/teardown")
        yield c
        c.post("/v1/teardown")


def _load_seeds():
    categories = {
        json.loads(f.read_text())["slug"]: json.loads(f.read_text())
        for f in (DATASET_DIR / "categories").glob("*.json")
    }
    merchants = {
        m["merchant_id"]: m
        for m in json.loads((DATASET_DIR / "merchants_seed.json").read_text())["merchants"]
    }
    customers = {
        c["customer_id"]: c
        for c in json.loads((DATASET_DIR / "customers_seed.json").read_text())["customers"]
    }
    triggers = {
        t["id"]: t
        for t in json.loads((DATASET_DIR / "triggers_seed.json").read_text())["triggers"]
    }
    return categories, merchants, customers, triggers


def test_healthz_and_metadata(client: TestClient):
    r = client.get("/v1/healthz")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["contexts_loaded"] == {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}

    m = client.get("/v1/metadata")
    assert m.status_code == 200
    mdata = m.json()
    assert mdata["team_name"] == "Atharv_DTU_2027"
    assert mdata["team_members"] == ["Atharv"]
    assert mdata["model"]
    assert mdata["approach"]


def test_context_idempotency_and_version_conflict(client: TestClient):
    payload_v2 = {"merchant_id": "m_test", "category_slug": "dentists", "identity": {"name": "Clinic V2"}}
    r1 = client.post("/v1/context", json={"scope": "merchant", "context_id": "m_test", "version": 2, "payload": payload_v2})
    assert r1.status_code == 200
    assert r1.json()["accepted"] is True

    # Re-posting same version is an idempotent no-op (200)
    r_same = client.post("/v1/context", json={"scope": "merchant", "context_id": "m_test", "version": 2, "payload": payload_v2})
    assert r_same.status_code == 200
    assert r_same.json()["accepted"] is True
    assert r_same.json()["stored_at"] == r1.json()["stored_at"]

    # Lower stale version returns 409 stale_version
    r_stale = client.post("/v1/context", json={"scope": "merchant", "context_id": "m_test", "version": 1, "payload": payload_v2})
    assert r_stale.status_code == 409
    assert r_stale.json()["accepted"] is False
    assert r_stale.json()["reason"] == "stale_version"
    assert r_stale.json()["current_version"] == 2

    # Higher version atomically updates
    payload_v3 = {"merchant_id": "m_test", "category_slug": "dentists", "identity": {"name": "Clinic V3"}}
    r_v3 = client.post("/v1/context", json={"scope": "merchant", "context_id": "m_test", "version": 3, "payload": payload_v3})
    assert r_v3.status_code == 200
    assert r_v3.json()["accepted"] is True

    # Invalid scope returns 400
    r_bad = client.post("/v1/context", json={"scope": "unknown_scope", "context_id": "x", "version": 1, "payload": {}})
    assert r_bad.status_code == 400


def test_tick_schema_citations_and_dual_scope_routing(client: TestClient):
    categories, merchants, customers, triggers = _load_seeds()

    for slug, cat in categories.items():
        assert client.post("/v1/context", json={"scope": "category", "context_id": slug, "version": 1, "payload": cat}).status_code == 200
    for mid, m in merchants.items():
        assert client.post("/v1/context", json={"scope": "merchant", "context_id": mid, "version": 1, "payload": m}).status_code == 200
    for cid, c in customers.items():
        assert client.post("/v1/context", json={"scope": "customer", "context_id": cid, "version": 1, "payload": c}).status_code == 200
    for tid, t in triggers.items():
        assert client.post("/v1/context", json={"scope": "trigger", "context_id": tid, "version": 1, "payload": t}).status_code == 200

    # 1. Merchant-facing Dentist Research Digest -> must cite JIDA + use Dr. Meera + send_as="vera"
    r_res = client.post("/v1/tick", json={"now": "2026-04-26T10:35:00Z", "available_triggers": ["trg_001_research_digest_dentists"]})
    assert r_res.status_code == 200
    actions = r_res.json()["actions"]
    assert len(actions) == 1
    act = actions[0]
    required_keys = {
        "conversation_id", "merchant_id", "customer_id", "send_as",
        "trigger_id", "template_name", "template_params", "body",
        "cta", "suppression_key", "rationale",
    }
    assert required_keys.issubset(act.keys())
    assert act["send_as"] == "vera"
    assert act["customer_id"] is None
    assert "Dr. Meera" in act["body"]
    assert "JIDA" in act["body"]
    assert "http" not in act["body"].lower()
    assert act["suppression_key"] == "research:dentists:2026-W17"

    # 2. Customer-facing Dental Recall -> send_as="merchant_on_behalf" + customer_id populated + slots
    r_cust = client.post("/v1/tick", json={"now": "2026-04-26T11:00:00Z", "available_triggers": ["trg_003_recall_due_priya"]})
    c_act = r_cust.json()["actions"][0]
    assert c_act["send_as"] == "merchant_on_behalf"
    assert c_act["customer_id"] == "c_001_priya_for_m001"
    assert "Priya" in c_act["body"]
    assert "vera" not in c_act["body"].lower()

    # 3. Saturday IPL Match Contrarian Nuance -> mentions 12% or delivery pivot
    r_ipl = client.post("/v1/tick", json={"now": "2026-04-26T15:00:00Z", "available_triggers": ["trg_010_ipl_match_delhi"]})
    ipl_body = r_ipl.json()["actions"][0]["body"].lower()
    assert "dc vs mi" in ipl_body
    assert "12%" in ipl_body or "delivery" in ipl_body

    # 4. Urgency Ranking when two triggers target the same merchant in one tick:
    # trg_002 (urgency 4) should beat trg_001 (urgency 2) for m_001_drmeera_dentist_delhi
    r_rank = client.post(
        "/v1/tick",
        json={
            "now": "2026-04-26T12:00:00Z",
            "available_triggers": ["trg_001_research_digest_dentists", "trg_002_compliance_dci_radiograph"],
        },
    )
    rank_actions = r_rank.json()["actions"]
    assert len(rank_actions) == 1
    assert rank_actions[0]["trigger_id"] == "trg_002_compliance_dci_radiograph"


def test_reply_replay_scenarios(client: TestClient):
    categories, merchants, customers, triggers = _load_seeds()
    client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": categories["dentists"]})
    client.post("/v1/context", json={"scope": "merchant", "context_id": "m_001_drmeera_dentist_delhi", "version": 1, "payload": merchants["m_001_drmeera_dentist_delhi"]})
    client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_001_research_digest_dentists", "version": 1, "payload": triggers["trg_001_research_digest_dentists"]})

    # Scenario A: Auto-reply hell (exact string from judge_simulator.py)
    auto_msg = "Thank you for contacting us! Our team will respond shortly."
    r_auto = client.post("/v1/reply", json={
        "conversation_id": "conv_auto_1",
        "merchant_id": "m_001_drmeera_dentist_delhi",
        "from_role": "merchant",
        "message": auto_msg,
        "turn_number": 2,
    })
    assert r_auto.status_code == 200
    assert r_auto.json()["action"] == "end"

    # Scenario B: Intent transition ("Ok lets do it. Whats next?" from judge_simulator.py)
    r_intent = client.post("/v1/reply", json={
        "conversation_id": "conv_intent_1",
        "merchant_id": "m_001_drmeera_dentist_delhi",
        "from_role": "merchant",
        "message": "Ok lets do it. Whats next?",
        "turn_number": 2,
    })
    assert r_intent.status_code == 200
    idata = r_intent.json()
    assert idata["action"] == "send"
    body_lower = idata["body"].lower()
    assert any(w in body_lower for w in ["done", "sending", "draft", "here", "confirm", "proceed", "next"])
    assert not any(q in body_lower for q in FORBIDDEN_QUALIFYING_PHRASES)

    # Scenario C: Out-of-scope Curveball ("Btw can you help me with my GST filing?")
    r_gst = client.post("/v1/reply", json={
        "conversation_id": "conv_gst_1",
        "merchant_id": "m_001_drmeera_dentist_delhi",
        "from_role": "merchant",
        "message": "Btw can you also help me with my GST filing this month?",
        "turn_number": 2,
    })
    assert r_gst.status_code == 200
    assert r_gst.json()["action"] == "send"
    assert "outside" in r_gst.json()["body"].lower() or "ca" in r_gst.json()["body"].lower()

    # Scenario D: Hostile merchant -> ends conversation AND suppresses future ticks for that merchant
    r_hostile = client.post("/v1/reply", json={
        "conversation_id": "conv_hostile_1",
        "merchant_id": "m_001_drmeera_dentist_delhi",
        "from_role": "merchant",
        "message": "Stop messaging me. This is useless spam.",
        "turn_number": 2,
    })
    assert r_hostile.status_code == 200
    assert r_hostile.json()["action"] == "end"

    r_post_optout = client.post("/v1/tick", json={"now": "2026-04-26T13:00:00Z", "available_triggers": ["trg_001_research_digest_dentists"]})
    assert r_post_optout.json()["actions"] == []


def test_python_module_contracts():
    categories, merchants, customers, triggers = _load_seeds()
    out = compose(
        category=categories["pharmacies"],
        merchant=merchants["m_009_apollo_pharmacy_jaipur"],
        trigger=triggers["trg_018_supply_atorvastatin_recall"],
        customer=None,
    )
    assert set(out.keys()) == {"body", "cta", "send_as", "suppression_key", "rationale"}
    assert out["send_as"] == "vera"
    assert "AT2024-1102" in out["body"]

    state = ConversationState(
        conversation_id="conv_py_1",
        merchant_id="m_009_apollo_pharmacy_jaipur",
        merchant=merchants["m_009_apollo_pharmacy_jaipur"],
        trigger=triggers["trg_018_supply_atorvastatin_recall"],
    )
    rep = respond(state, "Yes send me the list please")
    assert rep["action"] == "send"
    assert state.turn_number == 3


def test_suppression_dedup_adaptive_injection_and_400_validation(client: TestClient):
    categories, merchants, _, triggers = _load_seeds()
    client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": categories["dentists"]})
    client.post("/v1/context", json={"scope": "merchant", "context_id": "m_001_drmeera_dentist_delhi", "version": 1, "payload": merchants["m_001_drmeera_dentist_delhi"]})
    client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_001_research_digest_dentists", "version": 1, "payload": triggers["trg_001_research_digest_dentists"]})

    # Malformed request returns HTTP 400 (not 422)
    r_bad = client.post("/v1/context", json={"scope": "merchant", "context_id": "m_x", "version": "not_an_int", "payload": {}})
    assert r_bad.status_code == 400
    assert r_bad.json()["accepted"] is False

    # Tick 1 sends action
    t1 = client.post("/v1/tick", json={"now": "2026-04-26T10:35:00Z", "available_triggers": ["trg_001_research_digest_dentists"]})
    assert len(t1.json()["actions"]) == 1

    # Tick 2 (5 min later, same context versions) suppresses duplicate spam -> returns []
    t2 = client.post("/v1/tick", json={"now": "2026-04-26T10:40:00Z", "available_triggers": ["trg_001_research_digest_dentists"]})
    assert t2.json()["actions"] == []

    # Phase 3 Adaptive Injection: Merchant context bumped to version 2 -> recomposes cleanly!
    updated_m = {**merchants["m_001_drmeera_dentist_delhi"], "performance": {**merchants["m_001_drmeera_dentist_delhi"]["performance"], "views": 3100}}
    assert client.post("/v1/context", json={"scope": "merchant", "context_id": "m_001_drmeera_dentist_delhi", "version": 2, "payload": updated_m}).status_code == 200
    t3 = client.post("/v1/tick", json={"now": "2026-04-26T10:45:00Z", "available_triggers": ["trg_001_research_digest_dentists"]})
    assert len(t3.json()["actions"]) == 1

    # Fresh simulator run re-pushes trigger -> clears suppression lock so repeat run works
    client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_001_research_digest_dentists", "version": 1, "payload": triggers["trg_001_research_digest_dentists"]})
    t4 = client.post("/v1/tick", json={"now": "2026-04-26T10:50:00Z", "available_triggers": ["trg_001_research_digest_dentists"]})
    assert len(t4.json()["actions"]) == 1


def test_model_config_and_llm_only_cache(monkeypatch):
    import vera.composer as comp_mod
    from vera.config import get_active_provider_config

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_dummy_test_key")

    cfg = get_active_provider_config()
    assert cfg["models"][0] == "openai/gpt-oss-120b"
    assert len(cfg["models"]) >= 2  # Backup list preserved even when LLM_MODEL is set
    assert "llama-3.3-70b-versatile" not in cfg["models"]
    assert "meta-llama/llama-4-scout-17b-16e-instruct" not in cfg["models"]

    # Verify fallback outputs are NEVER cached in _COMPOSE_CACHE
    comp_mod.clear_compose_cache()
    monkeypatch.setattr(comp_mod, "call_llm_json", lambda *a, **kw: None)
    cat = {"slug": "salons", "voice": {"tone": "warm"}}
    merch = {"merchant_id": "m_cache_1", "identity": {"name": "Glow Salon", "owner_first_name": "Renu", "locality": "Baner"}}
    trg = {"id": "trg_cache_1", "kind": "perf_dip", "merchant_id": "m_cache_1", "suppression_key": "dip:m_cache_1"}

    res_fallback = comp_mod.compose(cat, merch, trg)
    assert len(comp_mod._COMPOSE_CACHE) == 0  # Fallback was NOT cached

    # Once LLM recovers, next call invokes LLM and caches the real LLM result
    monkeypatch.setattr(
        comp_mod,
        "call_llm_json",
        lambda *a, **kw: {
            "body": "Renu, Glow Salon in Baner had a dip this week — shall I publish a fresh Haircut @ ₹99 update today?",
            "cta": "binary_yes_no",
            "rationale": "Recovered LLM call",
        },
    )
    res_llm = comp_mod.compose(cat, merch, trg)
    assert "Haircut @ ₹99" in res_llm["body"]
    assert res_llm["body"] != res_fallback["body"]
    assert len(comp_mod._COMPOSE_CACHE) == 1


def test_reply_deferral_tomorrow_booking_and_rebook(client: TestClient):
    merch = {"merchant_id": "m_rep_1", "category_slug": "dentists", "identity": {"name": "Smile Clinic", "locality": "Saket"}}
    client.post("/v1/context", json={"scope": "merchant", "context_id": "m_rep_1", "version": 1, "payload": merch})

    # 1. "yes but not now" / "abhi nahi" MUST wait, NOT confirm booking
    r_not_now = client.post("/v1/reply", json={
        "conversation_id": "conv_r1", "merchant_id": "m_rep_1",
        "from_role": "customer", "message": "yes but not now", "turn_number": 2,
    })
    assert r_not_now.json()["action"] == "wait"

    r_abhi_nahi = client.post("/v1/reply", json={
        "conversation_id": "conv_r2", "merchant_id": "m_rep_1",
        "from_role": "merchant", "message": "haan, par abhi nahi", "turn_number": 2,
    })
    assert r_abhi_nahi.json()["action"] == "wait"

    # 2. "Yes, book me for tomorrow 6pm" MUST confirm (send), NOT wait
    r_tmrw = client.post("/v1/reply", json={
        "conversation_id": "conv_r3", "merchant_id": "m_rep_1",
        "from_role": "customer", "message": "Yes, book me for tomorrow 6pm", "turn_number": 2,
    })
    assert r_tmrw.json()["action"] == "send"
    assert "confirmed" in r_tmrw.json()["body"].lower()

    # 3. "cancel and rebook" MUST keep chat open (send) and NOT opt-out the merchant/customer
    r_rebook = client.post("/v1/reply", json={
        "conversation_id": "conv_r4", "merchant_id": "m_rep_1",
        "from_role": "customer", "message": "cancel and rebook", "turn_number": 2,
    })
    assert r_rebook.json()["action"] == "send"

    # Verify merchant/customer was NOT opted out after "cancel and rebook"
    trg = {"id": "trg_rep_1", "kind": "perf_dip", "merchant_id": "m_rep_1", "expires_at": "2026-06-01T00:00:00Z"}
    client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_rep_1", "version": 1, "payload": trg})
    t_after = client.post("/v1/tick", json={"now": "2026-04-26T10:35:00Z", "available_triggers": ["trg_rep_1"]})
    assert len(t_after.json()["actions"]) == 1


def test_no_fabricated_facts_and_dynamic_category_values():
    # 1. 0.5% CTR vs 4.5% peer avg must NEVER claim "beats" or "above"
    cat_gym = {
        "slug": "gyms",
        "peer_stats": {"avg_ctr": 0.045},
        "seasonal_beats": [{"month_range": "Nov-Dec", "note": "winter marathon training demand rises 40%"}],
    }
    merch_low_ctr = {
        "merchant_id": "m_low_ctr",
        "category_slug": "gyms",
        "identity": {"name": "Iron Gym", "owner_first_name": "Karan", "locality": "Powai"},
        "performance": {"views": 900, "ctr": 0.005, "delta_7d": {"views_pct": -0.20}},
    }
    trg_seasonal = {"id": "trg_s1", "kind": "seasonal_perf_dip", "merchant_id": "m_low_ctr", "payload": {"metric": "views", "delta_pct": -0.20}}
    out_gym = compose(cat_gym, merch_low_ctr, trg_seasonal)
    body_gym = out_gym["body"].lower()
    assert "beats" not in body_gym
    assert "above 4.5%" not in body_gym
    assert "below 4.5% peer avg" in body_gym
    assert "apr-jun" not in body_gym  # No hardcoded Apr-Jun lull
    assert "winter marathon" in body_gym  # Dynamically pulled from CategoryContext

    # 2. Supply alert with empty batches & no category digest source must NOT produce "()" or "CDSCO alert Apr 2026"
    cat_pharma_empty = {"slug": "pharmacies", "digest": []}
    merch_pharma = {"merchant_id": "m_p1", "identity": {"name": "Care Medicos", "owner_first_name": "Anil", "locality": "Aundh"}}
    trg_supply = {"id": "trg_sup_empty", "kind": "supply_alert", "merchant_id": "m_p1", "payload": {"molecule": "metformin"}}
    out_sup = compose(cat_pharma_empty, merch_pharma, trg_supply)
    assert "()" not in out_sup["body"]
    assert "CDSCO" not in out_sup["body"]

    # 3. Active planning intent must NOT invent "10% bundle value"
    trg_plan = {"id": "trg_plan_1", "kind": "active_planning_intent", "merchant_id": "m_p1", "payload": {"intent_topic": "diabetic_care_pack"}}
    out_plan = compose(cat_pharma_empty, merch_pharma, trg_plan)
    assert "10% bundle" not in out_plan["body"].lower()


def test_expired_trigger_skipped(client: TestClient):
    merch = {"merchant_id": "m_exp_1", "category_slug": "salons", "identity": {"name": "Studio Cuts", "locality": "Adyar"}}
    trg_expired = {
        "id": "trg_exp_1", "kind": "perf_dip", "merchant_id": "m_exp_1",
        "expires_at": "2026-04-25T23:59:59Z",
    }
    trg_active = {
        "id": "trg_act_1", "kind": "perf_dip", "merchant_id": "m_exp_1",
        "expires_at": "2026-04-27T00:00:00Z",
    }
    client.post("/v1/context", json={"scope": "merchant", "context_id": "m_exp_1", "version": 1, "payload": merch})
    client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_exp_1", "version": 1, "payload": trg_expired})
    client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_act_1", "version": 1, "payload": trg_active})

    r_exp = client.post("/v1/tick", json={"now": "2026-04-26T10:00:00Z", "available_triggers": ["trg_exp_1"]})
    assert r_exp.json()["actions"] == []

    r_act = client.post("/v1/tick", json={"now": "2026-04-26T10:00:00Z", "available_triggers": ["trg_act_1"]})
    assert len(r_act.json()["actions"]) == 1


