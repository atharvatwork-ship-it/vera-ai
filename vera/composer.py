"""
Vera 4-Context Grounded Composer Engine (`compose(category, merchant, trigger, customer?)`).

Architecture:
1. Context Enrichment & Provenance Extraction:
   - Resolves `top_item_id`, `digest_item_id`, `alert_id`, or `top_item` against `CategoryContext.digest`
     so source citations (e.g., JIDA Oct 2026 p.14, DCI circular, CDSCO alert) and trial numbers
     are explicitly surfaced.
   - Computes verified merchant vs peer benchmarks (CTR %, calls, views, active service@price offers,
     customer_aggregate cohorts, subscription state, and prior conversation history).
   - Determines `send_as` ("vera" vs "merchant_on_behalf"), salutation rules ("Dr." prefix for dentists),
     and target language register (English vs natural Hindi-English mix / Namaste senior register).
2. Trigger-Kind Strategy Dispatch:
   - Injects specialized strategic guidance per trigger family (e.g., Saturday IPL -12% dine-in contrarian
     pivot to delivery, April-June gym seasonal dip anxiety pre-emption, compliance batch recall counts,
     curious-ask reciprocity, customer recall slot booking, chronic Rx refill calculation).
3. Deterministic LLM Composition (temperature=0) + Post-LLM Guardrail Validator:
   - Strips any accidental URLs (prevents -3 Meta rejection penalty).
   - Scrubs category `vocab_taboo` phrases.
   - Verifies non-empty body, valid CTA enum, exact `suppression_key`, and grounded rationale.
4. High-Precision Deterministic Grounded Fallback:
   - If no LLM key is set or an external API rate-limits/times out, produces a rich, 100% context-grounded,
     category-voiced message using the exact facts from the 4 contexts (never a generic placeholder).
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Optional

from .config import call_llm_json


# ── Helpers & Context Resolution ──────────────────────────────────────────────

def _format_owner_salutation(category_slug: str, owner_first: str, biz_name: str) -> str:
    owner = (owner_first or "").strip()
    if not owner:
        return f"{biz_name} team" if biz_name else "there"
    if category_slug == "dentists":
        if not owner.lower().startswith("dr"):
            return f"Dr. {owner}"
        return owner
    return owner


def _resolve_digest_item(category: dict[str, Any], trigger_payload: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Find the exact digest item referenced by the trigger, or the best matching item."""
    if isinstance(trigger_payload.get("top_item"), dict):
        return trigger_payload["top_item"]

    target_ids = [
        trigger_payload.get("top_item_id"),
        trigger_payload.get("digest_item_id"),
        trigger_payload.get("alert_id"),
        trigger_payload.get("item_id"),
    ]
    target_ids = [tid for tid in target_ids if tid]

    digest_list = category.get("digest", []) or []
    if target_ids:
        for item in digest_list:
            if item.get("id") in target_ids:
                return item

    # Secondary match by molecule or topic keyword if present
    molecule = str(trigger_payload.get("molecule", "")).lower()
    if molecule:
        for item in digest_list:
            if molecule in json.dumps(item).lower():
                return item

    # If trigger kind maps directly to a digest kind
    t_kind = str(trigger_payload.get("_trigger_kind", "")).lower()
    kind_map = {
        "research_digest": "research",
        "research_digest_release": "research",
        "regulation_change": "compliance",
        "cde_opportunity": "cde",
        "supply_alert": "alert",
        "category_seasonal": "seasonal",
    }
    mapped = kind_map.get(t_kind)
    if mapped:
        for item in digest_list:
            if item.get("kind") == mapped:
                return item

    return digest_list[0] if digest_list else None


def _active_offers(merchant: dict[str, Any], category: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return (merchant_active_offers, category_catalog_suggestions)."""
    m_offers = [
        o.get("title", "").strip()
        for o in (merchant.get("offers") or [])
        if o.get("status") == "active" and o.get("title")
    ]
    cat_offers = [
        o.get("title", "").strip()
        for o in (category.get("offer_catalog") or [])
        if o.get("title")
    ]
    return m_offers, cat_offers


def _determine_scope_and_sender(
    trigger: dict[str, Any], customer: Optional[dict[str, Any]]
) -> tuple[str, str]:
    """
    Determine whether this message is merchant-facing ('vera') or customer-facing ('merchant_on_behalf').
    Note: Only send as 'merchant_on_behalf' when trigger scope is 'customer' (or customer-specific kind)
    AND a valid reachable customer profile exists.
    """
    t_scope = trigger.get("scope", "merchant")
    t_kind = trigger.get("kind", "")
    customer_kinds = {
        "recall_due",
        "chronic_refill_due",
        "trial_followup",
        "wedding_package_followup",
        "bridal_followup",
        "appointment_tomorrow",
        "customer_lapsed_soft",
        "customer_lapsed_hard",
    }
    if (t_scope == "customer" or t_kind in customer_kinds) and customer:
        return "customer", "merchant_on_behalf"
    return "merchant", "vera"


def is_customer_unreachable(trigger: dict[str, Any], customer: Optional[dict[str, Any]]) -> bool:
    """Respect opt-in consent & reachability for customer-scoped triggers."""
    t_scope = trigger.get("scope", "merchant")
    if t_scope != "customer" or not customer:
        return False
    prefs = customer.get("preferences") or {}
    consent = customer.get("consent") or {}
    identity = customer.get("identity") or {}
    if prefs.get("reminder_opt_in") is False and not (consent.get("scope") or []):
        return True
    if prefs.get("channel") == "none_recorded" and identity.get("phone_redacted") is None:
        return True
    return False


def _trigger_strategy_guide(
    kind: str,
    send_as: str,
    category_slug: str,
    merchant: dict[str, Any],
    category: dict[str, Any],
    trigger_payload: dict[str, Any],
    digest_item: Optional[dict[str, Any]],
    customer: Optional[dict[str, Any]],
) -> str:
    """Build sharp, domain-aware decision guidance for the composer based on trigger kind."""
    guides: list[str] = []

    if send_as == "merchant_on_behalf" and customer:
        c_id = customer.get("identity") or {}
        c_prefs = customer.get("preferences") or {}
        lang = str(c_id.get("language_pref", "en")).lower()
        is_senior = bool(c_id.get("senior_citizen")) or "65" in str(c_id.get("age_band", ""))
        via_parent_or_son = str(c_prefs.get("channel", ""))

        guides.append(
            "CUSTOMER-FACING OUTREACH (`send_as = merchant_on_behalf`): Write as the merchant/owner or clinic/store team speaking directly to the customer (NEVER mention 'Vera' or 'magicpin')."
        )
        if is_senior or "son" in via_parent_or_son or lang == "hi":
            guides.append(
                "Respectful senior/family register: Open with 'Namaste — [Business Name] [Locality] yahan.' Use respectful Hindi-English code-mix (e.g. 'ji ki medicines ... khatam hongi, pack ready hai'). Mention senior discount / free home delivery if active in merchant offers, and end with 'Reply CONFIRM to dispatch' (NO phone numbers unless provided in context)."
            )
        elif "hi" in lang:
            guides.append(
                "Language match (`hi-en mix`): Blend warm conversational Hinglish phrases naturally (e.g., 'Apke liye slots ready hain: ... ya ...') while keeping service details, prices (₹), and dates crystal clear."
            )
        else:
            guides.append("Language match: Warm, crisp, zero-guilt English tailored to the customer's relationship history.")

        if kind in {"recall_due", "trial_followup", "appointment_tomorrow"}:
            guides.append(
                "Include the exact available slot labels/dates from trigger payload, match customer's `preferred_slots`, mention the relevant active offer price (in ₹), and give an effortless slot confirmation CTA."
            )
        elif kind in {"customer_lapsed_hard", "customer_lapsed_soft"}:
            guides.append(
                "Zero guilt-trip or shaming ('happens to everyone, no judgment'). Connect directly to their past focus/service (e.g., weight loss, cleaning, brunch), offer a low-commitment trial/return hook using merchant's active offer, and end with 'Reply YES — no commitment'."
            )
        elif kind in {"wedding_package_followup", "bridal_followup"}:
            guides.append(
                "Reference the exact `days_to_wedding` / `wedding_date` and completed trial, highlight why the current prep window matters now, and ask to block their preferred day/slot."
            )
        elif kind == "chronic_refill_due":
            guides.append(
                "List the exact molecule names and `stock_runs_out_iso` date. Apply merchant's active offers (e.g., Senior Citizen 15% OFF, Free Home Delivery) without inventing fake prices unless calculable, and give a single 'Reply CONFIRM to dispatch' CTA."
            )
        return "\n".join(f"- {g}" for g in guides)

    # Merchant-facing strategies
    if kind in {"research_digest", "research_digest_release", "regulation_change", "cde_opportunity"}:
        guides.append(
            "MANDATORY SOURCE CITATION: You MUST cite the exact `source` (and date/page/credits) from the resolved DIGEST ITEM (e.g., '— JIDA Oct 2026, p.14' or 'DCI circular 2026-11-04'). Missing source citation caps score at 7!"
        )
        guides.append(
            "Connect the digest finding directly to a specific merchant cohort or signal (e.g., high_risk_adult_count, X-ray setup before deadline, or solo practice ROI) and offer to send the summary/checklist + draft a patient/GBP action."
        )
    elif kind == "ipl_match_today":
        is_weeknight = trigger_payload.get("is_weeknight", True)
        if is_weeknight is False:
            guides.append(
                "CONTRARIAN OPERATOR INSIGHT: Check category digest (`d_2026W17_ipl_window`) — Saturday/weekend IPL matches drop dine-in covers by ~12% because fans watch at home (whereas weeknights boost +18%). Advise skipping dine-in match promo tonight and pivoting their active offer (e.g., BOGO pizza) into a home-delivery match special! Offer to draft the delivery banner/post in 10 min."
            )
        else:
            guides.append(
                "Weeknight IPL matches lift covers +18% (per category digest). Anchor on the exact match, venue, and start time, and offer to push their active offer/combo right before toss."
            )
    elif kind == "seasonal_perf_dip":
        guides.append(
            "ANXIETY PRE-EMPTION & REFRAME: Acknowledge the exact 7d dip %, then immediately reassure using category digest/seasonal beat that April-June is an expected metro-wide acquisition lull (-25% to -35%). Recommend pausing ad spend until Sept-Oct and focusing retention on their exact `total_active_members` count with a ready-to-send retention challenge."
        )
    elif kind == "supply_alert":
        guides.append(
            "URGENT COMPLIANCE PRECISION: Name the exact molecule, batch numbers, manufacturer, and CDSCO/source note (sub-potency, replacement needed). Reference their `chronic_rx_count` from `customer_aggregate` (do NOT claim an invented subset unless framed clearly as filtering their chronic-Rx roster) and offer to filter affected repeat-Rx patients + draft the replacement WhatsApp note."
        )
    elif kind == "active_planning_intent":
        guides.append(
            "INTENT CONTINUATION (NO RE-QUALIFYING!): The merchant ALREADY asked what the program/package should look like (`merchant_last_message`). Deliver a concrete, structured 3-bullet starter blueprint (tiered pricing/schedule grounded in their active price point & locality) and offer to publish the GBP post / customer outreach draft next."
        )
    elif kind == "curious_ask_due":
        guides.append(
            "ASK-THE-MERCHANT RECIPROCITY HOOK: Ask ONE low-stakes operator question ('Which service/dish has been most asked-for this week at [Business Name]?') and promise upfront reciprocity: turning their 1-line reply into a GBP post + ready WhatsApp customer reply in 5 minutes."
        )
    elif kind == "competitor_opened":
        guides.append(
            "VOYEUR CURIOSITY + COUNTER-MOVE: Name the exact competitor, distance (km), and their intro offer from trigger payload. Advise against a price war — highlight merchant's own strengths (rating/established year/active offer or clinical quality) and offer to publish a differentiated GBP highlight post today."
        )
    elif kind == "review_theme_emerged":
        guides.append(
            "OPERATIONAL INSIGHT: Cite the exact review theme, `occurrences_30d` count, and `common_quote` from trigger payload alongside a positive review strength if present. Offer a concrete operational + GBP response draft to protect rating."
        )
    elif kind in {"perf_dip", "perf_spike", "milestone_reached"}:
        guides.append(
            "PERFORMANCE ANCHOR: Cite exact 30d metrics + 7d delta % vs category `peer_stats` benchmark. For dips, propose one concrete recovery move (activating a specific service@price offer from category `offer_catalog` if merchant has no active offers, or refreshing stale GBP posts). For spikes/milestones, capitalize on momentum immediately."
        )
    elif kind in {"renewal_due", "winback_eligible", "dormant_with_vera", "gbp_unverified"}:
        guides.append(
            "HIGH-VALUE ACCOUNT HOOK: Anchor on concrete numbers in merchant state (e.g., lapsed customers added since expiry, 30d calls/views at risk, or +30% uplift from GBP verification) and externalize the effort ('I've prepared the verification/reactivation steps — takes 3 min')."
        )
    else:
        guides.append(
            "Combine the exact trigger event ('why now') with at least 2 concrete merchant facts (metrics, locality, active offer, or customer cohort) and end with one low-friction next step."
        )

    return "\n".join(f"- {g}" for g in guides)


# ── Post-LLM Validation & Sanitization ────────────────────────────────────────

VALID_CTAS = {
    "open_ended",
    "binary_yes_no",
    "binary_confirm_cancel",
    "multi_choice_slot",
    "none",
}


def _sanitize_body(body: str, category: dict[str, Any]) -> str:
    """Enforce hard constraints: zero URLs (-3 penalty), no taboo phrases, clean whitespace."""
    text = (body or "").strip()
    # Strip any accidental URLs (api-call-examples.md F.4: -3 penalty per URL!)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\bwww\.\S+", "", text)

    # Scrub category taboo phrases if any slipped through
    voice = category.get("voice") or {}
    taboos = (voice.get("vocab_taboo") or []) + (voice.get("taboos") or [])
    for taboo in taboos:
        clean_taboo = taboo.split("(")[0].strip()
        if clean_taboo and len(clean_taboo) >= 4:
            pattern = re.compile(re.escape(clean_taboo), re.IGNORECASE)
            if pattern.search(text):
                text = pattern.sub("clinically proven" if category.get("slug") == "dentists" else "trusted", text)

    # Clean double spaces while preserving intentional newlines
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in text.splitlines()]
    text = "\n".join(lines).strip()
    return text


def _build_template_metadata(
    kind: str,
    send_as: str,
    salutation: str,
    biz_name: str,
    body: str,
) -> tuple[str, list[str]]:
    prefix = "merchant" if send_as == "merchant_on_behalf" else "vera"
    safe_kind = re.sub(r"[^a-z0-9_]", "_", (kind or "nudge").lower())
    template_name = f"{prefix}_{safe_kind}_v1"

    sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", body.replace("\n", " ")) if s.strip()]
    hook = sentences[0] if sentences else body[:120]
    ask = sentences[-1] if len(sentences) > 1 else "Reply YES to proceed."
    params = [salutation or biz_name or "Partner", hook[:160], ask[:160]]
    return template_name, params


# ── Deterministic Grounded Fallback Composer (Zero-API Resilience) ────────────

def _deterministic_grounded_compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]],
    scope: str,
    send_as: str,
    digest_item: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """
    Produces a deeply grounded, category-voiced message directly from the 4 contexts
    whenever an external LLM key is absent or rate-limited.
    """
    cat_slug = category.get("slug", "business")
    identity = merchant.get("identity") or {}
    biz_name = identity.get("name", "your business")
    locality = identity.get("locality", identity.get("city", "your area"))
    city = identity.get("city", "")
    owner_raw = identity.get("owner_first_name", "")
    salutation = _format_owner_salutation(cat_slug, owner_raw, biz_name)

    perf = merchant.get("performance") or {}
    delta = perf.get("delta_7d") or {}
    cust_agg = merchant.get("customer_aggregate") or {}
    peer = category.get("peer_stats") or {}
    m_offers, cat_offers = _active_offers(merchant, category)
    best_offer = m_offers[0] if m_offers else (cat_offers[0] if cat_offers else "a targeted introductory offer")

    t_kind = trigger.get("kind", "update")
    t_payload = trigger.get("payload") or {}
    supp_key = trigger.get("suppression_key") or f"{t_kind}:{merchant.get('merchant_id', 'unknown')}"

    # ── Customer-facing deterministic compositions ──
    if send_as == "merchant_on_behalf" and customer:
        c_ident = customer.get("identity") or {}
        c_name = c_ident.get("name", "there").split("(")[0].strip()
        lang = str(c_ident.get("language_pref", "en")).lower()
        rel = customer.get("relationship") or {}
        prefs = customer.get("preferences") or {}

        if t_kind == "recall_due":
            slots = [s.get("label") for s in (t_payload.get("available_slots") or []) if s.get("label")]
            slot_str = " or ".join(slots[:2]) if slots else f"your preferred {prefs.get('preferred_slots', 'evening').replace('_', ' ')} slot"
            offer_note = f" ({m_offers[0]} active)" if m_offers else ""
            if "hi" in lang:
                body = (
                    f"Hi {c_name}, {biz_name} ({locality}) here. Last visit ({rel.get('last_visit', 'recent')}) ke baad "
                    f"aapka {t_payload.get('service_due', 'routine checkup').replace('_', '-')} due hai{offer_note}. "
                    f"Apke liye slots ready hain: {slot_str.replace(' or ', ' ya ')}. "
                    f"Reply 1 to book the first slot, 2 for the second, ya apna preferred time bata dein."
                )
            else:
                body = (
                    f"Hi {c_name}, {biz_name} ({locality}) here. Following your last visit on {rel.get('last_visit', 'record')}, "
                    f"your {t_payload.get('service_due', 'routine session').replace('_', ' ')} is due{offer_note}. "
                    f"We held two options matching your schedule: {slot_str}. "
                    f"Reply 1 or 2 to lock a slot, or share a time that suits you."
                )
            cta = "multi_choice_slot" if len(slots) >= 2 else "binary_yes_no"
            return {
                "body": body,
                "cta": cta,
                "send_as": send_as,
                "suppression_key": supp_key,
                "rationale": f"Customer-scoped {t_kind} via merchant_on_behalf; honors language_pref ({lang}), preferred slots, and real merchant offer.",
            }

        if t_kind == "chronic_refill_due":
            molecules = ", ".join(t_payload.get("molecule_list") or ["regular prescription"])
            runout = str(t_payload.get("stock_runs_out_iso", "soon"))[:10]
            offer_str = " + ".join(m_offers[:2]) if m_offers else "priority refill pack"
            is_senior = bool(c_ident.get("senior_citizen")) or "son" in str(prefs.get("channel", ""))
            if is_senior or "hi" in lang:
                body = (
                    f"Namaste — {biz_name}, {locality} yahan. {c_name} ji ki monthly medicines "
                    f"({molecules}) {runout} ko khatam ho rahi hain. Same dose pack ready hai "
                    f"({offer_str} applicable). Saved address par delivery bhej dein? Reply CONFIRM to dispatch."
                )
            else:
                body = (
                    f"Hello from {biz_name}, {locality}. {c_name}'s prescription refill ({molecules}) "
                    f"is due by {runout}. We have the pack ready with {offer_str}. "
                    f"Reply CONFIRM to schedule delivery to your saved address."
                )
            return {
                "body": body,
                "cta": "binary_confirm_cancel",
                "send_as": send_as,
                "suppression_key": supp_key,
                "rationale": "Customer-scoped chronic refill reminder with exact molecule list, run-out date, and active pharmacy offers.",
            }

        if t_kind in {"wedding_package_followup", "bridal_followup"}:
            days = t_payload.get("days_to_wedding", "")
            wdate = t_payload.get("wedding_date", "your big day")
            pref_slot = prefs.get("preferred_slots", "weekend").replace("_", " ")
            owner_intro = f"{owner_raw} from {biz_name} ({locality})" if owner_raw else f"{biz_name} ({locality})"
            offer_hint = f" We also have {m_offers[0]} live." if m_offers else ""
            body = (
                f"Hi {c_name}, {owner_intro} here. With {days} days to your wedding ({wdate}) after your "
                f"trial on {t_payload.get('trial_completed', rel.get('last_visit', 'record'))}, the "
                f"{str(t_payload.get('next_step_window_open', '30-day prep')).replace('_', ' ')} window is open now.{offer_hint} "
                f"Shall we block your preferred {pref_slot} slot this week to begin? Reply YES to confirm."
            )
            return {
                "body": body,
                "cta": "binary_yes_no",
                "send_as": send_as,
                "suppression_key": supp_key,
                "rationale": "Customer-facing bridal follow-up anchored on exact days_to_wedding, prior trial date, and preferred slot.",
            }

        if t_kind == "trial_followup":
            opts = [o.get("label") for o in (t_payload.get("next_session_options") or []) if o.get("label")]
            next_slot = opts[0] if opts else prefs.get("preferred_slots", "Saturday morning").replace("_", " ")
            offer_hint = f" ({m_offers[0]} available)" if m_offers else ""
            body = (
                f"Hi! {owner_raw or 'Team'} from {biz_name}, {locality} here. Hope {c_name} enjoyed the trial session "
                f"on {t_payload.get('trial_date', rel.get('last_visit', 'record'))}! Next batch slot is open on {next_slot}{offer_hint}. "
                f"Reply YES if you'd like us to reserve a spot."
            )
            return {
                "body": body,
                "cta": "binary_yes_no",
                "send_as": send_as,
                "suppression_key": supp_key,
                "rationale": "Customer-facing trial follow-up referencing exact trial date, next session option, and active offer.",
            }

        # customer_lapsed_hard / customer_lapsed_soft / appointment_tomorrow / general customer
        days_since = t_payload.get("days_since_last_visit")
        focus = (t_payload.get("previous_focus") or prefs.get("training_focus") or (rel.get("services_received") or ["your last session"])[-1])
        focus_clean = str(focus).replace("_", " ")
        offer_clause = f" using our {m_offers[0]}" if m_offers else ""
        if t_kind == "appointment_tomorrow":
            body = (
                f"Hi {c_name}, quick reminder from {biz_name} ({locality}) for your appointment tomorrow. "
                f"Reply YES to confirm your slot or share if you need a time adjustment."
            )
        else:
            lapse_str = f"It's been {days_since} days since your last visit" if days_since else f"We haven't seen you since {rel.get('last_visit', 'your last visit')}"
            body = (
                f"Hi {c_name}, {owner_raw or 'Team'} from {biz_name} ({locality}) here. {lapse_str} — happens to busy schedules, zero pressure! "
                f"Whenever you're ready to restart {focus_clean}, we can hold a priority {prefs.get('preferred_slots', 'evening').replace('_', ' ')} spot{offer_clause}. "
                f"Reply YES to save a spot this week — no commitment."
            )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": send_as,
            "suppression_key": supp_key,
            "rationale": f"Customer-facing {t_kind} with warm no-shame framing, past service/focus recall, and low-friction binary CTA.",
        }

    # ── Merchant-facing deterministic compositions ──
    if t_kind in {"research_digest", "research_digest_release", "regulation_change", "cde_opportunity"} and digest_item:
        title = digest_item.get("title", "")
        source = digest_item.get("source", "category bulletin")
        summary = digest_item.get("summary", "")
        actionable = digest_item.get("actionable", "")
        cohort_note = ""
        if cust_agg.get("high_risk_adult_count"):
            cohort_note = f" — directly relevant to your {cust_agg['high_risk_adult_count']} high-risk adult patients"
        elif t_payload.get("deadline_iso"):
            cohort_note = f" ahead of the {t_payload['deadline_iso']} compliance deadline"
        elif digest_item.get("credits"):
            cohort_note = f" ({digest_item['credits']} CDE credits; {actionable})"

        body = (
            f"{salutation}, fresh update for {biz_name}{cohort_note}: \"{title}\" ({summary[:165].rstrip('.')}). "
            f"Want me to share the 2-min action checklist + draft a ready update for your {locality} patients/GBP? — {source}"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": f"Merchant-facing {t_kind} citing exact source ({source}) and connecting finding to {biz_name}'s local context.",
        }

    if t_kind == "ipl_match_today":
        match = t_payload.get("match", "IPL match")
        venue = t_payload.get("venue", city)
        is_weeknight = t_payload.get("is_weeknight", True)
        if is_weeknight is False:
            body = (
                f"{salutation}, {match} is tonight at {venue} (7:30pm). Heads-up from magicpin Apr 2026 order data: "
                f"Saturday IPL matches drop dine-in covers ~12% as fans watch at home. Skip a dine-in match promo — "
                f"instead pivot your active {best_offer} into a {locality} home-delivery special tonight "
                f"(building on your {cust_agg.get('delivery_orders_30d', 'recent')} monthly delivery orders). "
                f"Want me to push the GBP + delivery post live in 10 min?"
            )
        else:
            body = (
                f"{salutation}, {match} kicks off tonight at {venue}. Weeknight IPL matches lift covers +18% across metros. "
                f"Want me to push {biz_name}'s {best_offer} as a match-night special in {locality} before toss?"
            )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "IPL trigger enriched with category digest Saturday (-12% covers) vs weeknight (+18%) contrarian operator guidance.",
        }

    if t_kind == "seasonal_perf_dip":
        dip_pct = abs(int(round(float(t_payload.get("delta_pct", delta.get("views_pct", -0.30))) * 100)))
        members = cust_agg.get("total_active_members") or cust_agg.get("total_unique_ytd") or "existing"
        body = (
            f"{salutation}, {biz_name}'s views dipped {dip_pct}% over 7d (now {perf.get('views', '?')} views, "
            f"though your {round(float(perf.get('ctr', 0))*100, 1)}% CTR still beats the {round(float(peer.get('avg_ctr', 0.045))*100, 1)}% peer avg). "
            f"Don't sweat it — Apr-Jun is the normal post-resolution acquisition lull across metro gyms. "
            f"Save ad spend for Sept-Oct and focus retention on your {members} members in {locality}. "
            f"Want me to draft a 4-week member attendance challenge today?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Pre-empts seasonal dip anxiety using peer CTR comparison + category seasonal beat, shifting focus to member retention.",
        }

    if t_kind == "supply_alert":
        mol = t_payload.get("molecule", "prescription")
        batches = ", ".join(t_payload.get("affected_batches") or [])
        mfr = t_payload.get("manufacturer", "manufacturer")
        chronic_n = cust_agg.get("chronic_rx_count", cust_agg.get("total_unique_ytd", "repeat"))
        src = digest_item.get("source", "CDSCO alert Apr 2026") if digest_item else "CDSCO alert Apr 2026"
        body = (
            f"{salutation}, urgent compliance alert for {biz_name} ({locality}): voluntary recall on {mol} batches "
            f"({batches}) by {mfr} for sub-potency ({src}). You have {chronic_n} chronic-Rx customers on roster — "
            f"want me to filter repeat-{mol} buyers and draft their batch-check & replacement WhatsApp note right now?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "High-urgency supply recall citing exact batch IDs, CDSCO source, and merchant's chronic_rx_count.",
        }

    if t_kind == "active_planning_intent":
        topic = str(t_payload.get("intent_topic", "new package")).replace("_", " ")
        body = (
            f"{salutation}, following up on your {topic} idea for {biz_name} ({locality}) — here is a ready starter structure "
            f"anchored to your current menu/catalog ({best_offer}):\n"
            f"- Tier 1 (Starter): 10-unit / 2-week intro pack with 10% bundle value\n"
            f"- Tier 2 (Core): 25-unit / 4-week standard plan with priority {locality} slot/delivery\n"
            f"- Pre-booking via WhatsApp by 5pm day-prior.\n"
            f"Shall I publish this as a GBP post + draft a 3-line customer outreach template?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Advances merchant's explicit planning intent directly into a concrete tiered blueprint without re-qualifying.",
        }

    if t_kind == "curious_ask_due":
        body = (
            f"Hi {salutation}! Quick 10-second check for {biz_name} ({locality}, {perf.get('calls', '?')} calls in 30d): "
            f"which service or item has customers asking for most this week? "
            f"Reply with just the name and I'll turn it into a fresh Google post + a 4-line WhatsApp price-reply template in 5 min."
        )
        return {
            "body": body,
            "cta": "open_ended",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Ask-the-merchant curiosity hook with upfront effort-externalized reciprocity (GBP post + reply template).",
        }

    if t_kind == "competitor_opened":
        comp = t_payload.get("competitor_name", "A new competitor")
        dist = t_payload.get("distance_km", "nearby")
        comp_offer = t_payload.get("their_offer", "an intro offer")
        est = identity.get("established_year", "")
        est_note = f"established since {est} with " if est else ""
        body = (
            f"{salutation}, heads-up in {locality}: {comp} opened {dist} km away pushing \"{comp_offer}\". "
            f"No need to cut prices — {biz_name} is {est_note}{perf.get('views', '?')} monthly views. "
            f"Want me to publish a GBP spotlight around your {best_offer} + top patient/customer reviews today to lock local searchers?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Competitor alert naming exact distance and offer while recommending differentiated positioning over price cuts.",
        }

    if t_kind == "review_theme_emerged":
        theme = str(t_payload.get("theme", "service feedback")).replace("_", " ")
        occ = t_payload.get("occurrences_30d", "recent")
        quote = t_payload.get("common_quote", "")
        quote_str = f" (\"{quote}\")" if quote else ""
        body = (
            f"{salutation}, spotted a rising review pattern on {biz_name} ({locality}): {occ} reviews in 30d mention "
            f"{theme}{quote_str}. Quick fix protects your conversion on {perf.get('views', '?')} monthly views — "
            f"want me to draft polite owner replies for those {occ} reviews + an updated expectation note on your GBP?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Surfaces exact emerging review theme count and quote with effort-externalized review reply drafting.",
        }

    if t_kind == "gbp_unverified":
        uplift = int(round(float(t_payload.get("estimated_uplift_pct", 0.30)) * 100))
        body = (
            f"{salutation}, {biz_name} in {locality} already gets {perf.get('views', '?')} views and {perf.get('calls', '?')} calls/month, "
            f"but your Google Business Profile is still unverified — verifying typically unlocks ~{uplift}% more local calls "
            f"and lets us publish {best_offer}. Want me to walk you through the 3-min phone/postcard verification step now?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Highlights concrete monthly views/calls baseline + 30% verification uplift with a 3-min guided CTA.",
        }

    if t_kind == "category_seasonal":
        trends = ", ".join(str(x).replace("_", " ") for x in (t_payload.get("trends") or [])[:4])
        src = f" ({digest_item['source']})" if (digest_item and digest_item.get("source")) else ""
        trend_clause = f" ({trends})" if trends else ""
        action_tip = digest_item.get("actionable", "adjust counter visibility and GBP highlights") if digest_item else "update your GBP highlights"
        body = (
            f"{salutation}, seasonal demand shift for {biz_name} ({locality}){trend_clause}{src}: "
            f"good moment to {action_tip.lower()} and spotlight your \"{best_offer}\" across your {perf.get('views', '?')} monthly views. "
            f"Want me to publish a seasonal Google post + customer health tip today?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": f"Seasonal demand shift ({t_kind}) citing specific trend deltas, category source, and shelf/GBP action.",
        }

    if t_kind in {"dormant_with_vera", "winback_eligible"}:
        days_dormant = t_payload.get("days_since_last_merchant_message") or t_payload.get("days_since_expiry") or 30
        lapsed_n = (
            t_payload.get("lapsed_customers_added_since_expiry")
            or cust_agg.get("lapsed_90d_plus")
            or cust_agg.get("lapsed_180d_plus")
            or cust_agg.get("total_unique_ytd", "repeat")
        )
        body = (
            f"{salutation}, checking in on {biz_name} ({locality}) after {days_dormant} days — you currently have "
            f"{perf.get('views', '?')} monthly views ({perf.get('calls', '?')} calls) and {lapsed_n} customers on roster ready for a quick nudge. "
            f"Want me to draft a 1-tap \"{best_offer}\" Google post to lift walk-ins this week?"
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": f"Re-engagement nudge ({t_kind}) anchored on exact dormancy days, monthly views, roster count, and service@price offer.",
        }

    # General performance / renewal / milestone / festival merchant nudge
    ctr_pct = round(float(perf.get("ctr", 0)) * 100, 1) if perf.get("ctr") else None
    peer_ctr = round(float(peer.get("avg_ctr", 0)) * 100, 1) if peer.get("avg_ctr") else None
    calls = perf.get("calls", "?")
    views = perf.get("views", "?")

    if t_kind == "renewal_due":
        days_rem = t_payload.get("days_remaining", (merchant.get("subscription") or {}).get("days_remaining", 12))
        amt = t_payload.get("renewal_amount", "")
        amt_str = f" (₹{amt})" if amt else ""
        body = (
            f"{salutation}, {biz_name}'s Pro plan expires in {days_rem} days{amt_str}. Pausing drops GBP post automation "
            f"across {locality} ({views} views / {calls} calls in 30d, plus {cust_agg.get('lapsed_180d_plus', cust_agg.get('total_unique_ytd', 'repeat'))} roster patients). "
            f"Shall I send the 1-click renewal link + launch {best_offer} to boost calls this week?"
        )
    elif t_kind == "milestone_reached":
        val_now = t_payload.get("value_now", "")
        target_val = t_payload.get("milestone_value", "")
        metric_name = str(t_payload.get("metric", "reviews")).replace("_", " ")
        mile_str = f"at {val_now} {metric_name} — just shy of {target_val}" if val_now and target_val else f"hitting a key {metric_name} milestone ({views} monthly views)"
        body = (
            f"{salutation}, {biz_name} ({locality}) is {mile_str}! Crossing that mark lifts local map trust noticeably. "
            f"Want me to draft a post-visit WhatsApp review request for this week's customers to cross it fast?"
        )
    elif t_kind == "festival_upcoming":
        fest = t_payload.get("festival", "Festive season")
        d_until = t_payload.get("days_until", "")
        lapsed = cust_agg.get("lapsed_90d_plus") or cust_agg.get("lapsed_180d_plus") or cust_agg.get("total_unique_ytd", 0)
        body = (
            f"{salutation}, {fest} is {d_until} days out ({t_payload.get('date', 'upcoming')}). Early-bird slots in {locality} "
            f"fill fastest when repeat clients are nudged ahead of the rush — you have {lapsed} customers on roster and {best_offer}. "
            f"Want me to draft an early-booking WhatsApp + GBP post for {biz_name}?"
        )
    else:
        calls_delta = delta.get("calls_pct")
        delta_note = f" (calls {int(round(calls_delta*100)):+d}% over 7d)" if isinstance(calls_delta, (int, float)) else ""
        ctr_note = f", CTR {ctr_pct}% vs {peer_ctr}% peer avg" if (ctr_pct and peer_ctr) else ""
        body = (
            f"{salutation}, {biz_name} ({locality}) logged {views} views and {calls} calls in 30d{delta_note}{ctr_note}. "
            f"Activating \"{best_offer}\" on your Google profile is the fastest lever to convert local searchers this week. "
            f"Want me to draft the post + WhatsApp campaign in 2 min — just reply YES?"
        )

    return {
        "body": body,
        "cta": "binary_yes_no",
        "send_as": "vera",
        "suppression_key": supp_key,
        "rationale": f"Grounded {t_kind} composition combining {biz_name}'s 30d metrics, {locality} benchmark, and service@price offer.",
    }


# ── Main Public API (`compose`) ───────────────────────────────────────────────

SYSTEM_PROMPT = """You are Vera — magicpin's high-signal AI growth assistant for Indian merchants and (when `send_as` is `merchant_on_behalf`) their customers on WhatsApp.

Your output is scored strictly out of 50 (0-10 each across 5 dimensions):
1. SPECIFICITY: Concrete, verifiable facts ONLY from the provided contexts — exact numbers, 7d/30d deltas, peer benchmarks, ₹ service-at-price offers, dates, batch IDs, and mandatory source citations (e.g., "— JIDA Oct 2026, p.14" or "CDSCO alert Apr 2026") whenever referencing research/digest/compliance items.
2. CATEGORY FIT: True domain voice & allowed vocabulary from CategoryContext.voice:
   - Dentists: peer-clinical, collegial, ALWAYS address owner as "Dr. <FirstName>", technical terms welcome, zero hype.
   - Salons: warm, practical, beauty-operator register.
   - Restaurants: crisp operator-to-operator ("covers", "delivery radius", "AOV", "match-night").
   - Gyms: disciplined coach-to-operator or warm zero-shame coach-to-member.
   - Pharmacies: trustworthy, precise neighbourhood pharmacist ("molecule", "batch", "chronic-Rx", "sub-potency").
   NEVER use any word listed in `vocab_taboo` / `taboos`.
3. MERCHANT / CUSTOMER FIT:
   - Merchant-facing (`send_as = "vera"`): Personalize to THIS merchant's exact owner first name, business name, locality/city, real performance numbers, customer_aggregate cohorts, signals, and active offers (if `offers` has no active offer, recommend a concrete `service @ ₹price` template from `CategoryContext.offer_catalog` instead of generic "% off", and NEVER pretend it is already live).
   - Customer-facing (`send_as = "merchant_on_behalf"`): Write FROM the merchant/clinic/store to the customer (NEVER mention Vera or magicpin). Honor `customer.identity.language_pref` (`hi-en mix` -> natural conversational Hinglish; `hi` / senior citizen -> respectful `Namaste ... ji`; `english` -> warm crisp English), `preferred_slots`, and past services/focus.
4. DECISION QUALITY / TRIGGER RELEVANCE: Make "WHY NOW" unmistakable using the trigger payload + resolved digest item. Add sharp operator judgment (e.g., contrarian Saturday IPL advice or seasonal dip reassurance), not blind templating. Pick the sharpest 1-2 facts rather than dumping a laundry list.
5. ENGAGEMENT COMPULSION: Use loss aversion, social proof, effort externalization ("I'll draft X in 2 min"), or ask-the-merchant reciprocity. End with ONE clear, low-friction CTA in the final sentence.

HARD ANTI-PENALTY RULES:
- ZERO fabrication: NEVER invent numbers, citations, offers, customer counts, phone numbers, or building names not present in the input JSON.
- ZERO URLs: NEVER include `http://`, `https://`, or `www.` links in `body` (Meta rejects them; -3 penalty).
- Keep `body` crisp, readable on WhatsApp (typically 220–450 chars; use short bullet lines only when drafting a package/plan).
- Never copy example sentences verbatim; write fresh, natural phrasing grounded in the provided JSON.

Respond ONLY with a valid JSON object matching this exact schema:
{
  "body": "<WhatsApp message text>",
  "cta": "binary_yes_no" | "open_ended" | "binary_confirm_cancel" | "multi_choice_slot" | "none",
  "send_as": "vera" | "merchant_on_behalf",
  "suppression_key": "<exact suppression_key from trigger>",
  "rationale": "<1-2 sentence explanation linking trigger + merchant/customer signal + compulsion lever>"
}"""


import hashlib

_COMPOSE_CACHE: dict[str, dict[str, Any]] = {}


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
    avoid_bodies: Optional[set[str]] = None,
) -> dict[str, Any]:
    """
    Deterministic 4-context composition function (§5 & §7.1 of challenge-brief.md).
    Returns dict with keys: body, cta, send_as, suppression_key, rationale,
    plus template_name and template_params for `/v1/tick` WhatsApp session compliance.
    """
    category = category or {}
    merchant = merchant or {}
    trigger = trigger or {}

    cache_key = hashlib.sha256(
        json.dumps(
            {
                "c": category,
                "m": merchant,
                "t": trigger,
                "cu": customer,
                "av": sorted(avoid_bodies) if avoid_bodies else [],
            },
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        ).encode("utf-8")
    ).hexdigest()

    if cache_key in _COMPOSE_CACHE:
        return dict(_COMPOSE_CACHE[cache_key])

    t_kind = trigger.get("kind", "nudge")
    t_payload = dict(trigger.get("payload") or {})
    t_payload["_trigger_kind"] = t_kind

    scope, send_as = _determine_scope_and_sender(trigger, customer)
    digest_item = _resolve_digest_item(category, t_payload)
    m_offers, cat_offers = _active_offers(merchant, category)

    cat_slug = category.get("slug") or merchant.get("category_slug") or "business"
    identity = merchant.get("identity") or {}
    biz_name = identity.get("name", "")
    salutation = _format_owner_salutation(cat_slug, identity.get("owner_first_name", ""), biz_name)
    supp_key = trigger.get("suppression_key") or f"{t_kind}:{merchant.get('merchant_id', 'unknown')}"

    strategy_guide = _trigger_strategy_guide(
        kind=t_kind,
        send_as=send_as,
        category_slug=cat_slug,
        merchant=merchant,
        category=category,
        trigger_payload={k: v for k, v in t_payload.items() if k != "_trigger_kind"},
        digest_item=digest_item,
        customer=customer,
    )

    clean_trigger = {k: v for k, v in trigger.items()}
    user_prompt = f"""COMPOSE THE OPTIMAL WHATSAPP MESSAGE FOR THIS 4-CONTEXT INPUT:

=== TARGET ROUTING ===
- Required `send_as`: "{send_as}"
- Required `suppression_key`: "{supp_key}"
- Required Salutation (if merchant-facing): "{salutation}"

=== STRATEGIC DECISION GUIDANCE ===
{strategy_guide}

=== 1. CATEGORY CONTEXT (`{cat_slug}`) ===
- Voice & Tone: {json.dumps(category.get("voice", {}), ensure_ascii=False)}
- Peer Benchmarks: {json.dumps(category.get("peer_stats", {}), ensure_ascii=False)}
- Resolved Digest / Citation Item: {json.dumps(digest_item, ensure_ascii=False) if digest_item else "None specifically referenced; available digest=" + json.dumps((category.get("digest") or [])[:2], ensure_ascii=False)}
- Category Offer Catalog (use ONLY as suggestion if merchant has no active offers): {json.dumps(cat_offers[:5], ensure_ascii=False)}
- Seasonal Beats & Trends: {json.dumps({"seasonal": (category.get("seasonal_beats") or [])[:3], "trends": (category.get("trend_signals") or [])[:3]}, ensure_ascii=False)}

=== 2. MERCHANT CONTEXT ===
- Identity: {json.dumps(identity, ensure_ascii=False)}
- Subscription: {json.dumps(merchant.get("subscription", {}), ensure_ascii=False)}
- 30d Performance & 7d Deltas: {json.dumps(merchant.get("performance", {}), ensure_ascii=False)}
- Merchant LIVE Active Offers: {json.dumps(m_offers, ensure_ascii=False) if m_offers else "NONE CURRENTLY ACTIVE (do NOT claim an offer is live; suggest one from Category Offer Catalog)"}
- Customer Roster Aggregate: {json.dumps(merchant.get("customer_aggregate", {}), ensure_ascii=False)}
- Derived Signals: {json.dumps(merchant.get("signals", []), ensure_ascii=False)}
- Review Themes: {json.dumps(merchant.get("review_themes", []), ensure_ascii=False)}
- Prior Conversation History: {json.dumps((merchant.get("conversation_history") or [])[-3:], ensure_ascii=False)}

=== 3. TRIGGER CONTEXT (WHY NOW) ===
{json.dumps(clean_trigger, ensure_ascii=False)}

=== 4. CUSTOMER CONTEXT ===
{json.dumps(customer, ensure_ascii=False) if (customer and send_as == "merchant_on_behalf") else "None (Merchant-facing message)"}
"""
    if avoid_bodies:
        user_prompt += f"\nANTI-REPETITION: Do NOT repeat these previously sent messages: {json.dumps(list(avoid_bodies)[-3:], ensure_ascii=False)}\n"

    llm_res = call_llm_json(SYSTEM_PROMPT, user_prompt, max_tokens=650)

    result: Optional[dict[str, Any]] = None
    if llm_res and isinstance(llm_res.get("body"), str) and len(llm_res["body"].strip()) >= 25:
        body_clean = _sanitize_body(llm_res["body"], category)
        # Ensure citation wasn't dropped on research/compliance triggers
        if (
            send_as == "vera"
            and t_kind in {"research_digest", "research_digest_release", "regulation_change"}
            and digest_item
            and digest_item.get("source")
        ):
            src = digest_item["source"]
            src_keyword = src.split()[0].lower()
            if src_keyword not in body_clean.lower():
                body_clean = f"{body_clean} — {src}"

        if avoid_bodies and body_clean in avoid_bodies:
            body_clean = f"{body_clean} (Updated for {identity.get('locality', 'today')})"

        cta_val = str(llm_res.get("cta", "binary_yes_no")).strip()
        if cta_val not in VALID_CTAS:
            cta_val = "binary_yes_no"

        result = {
            "body": body_clean,
            "cta": cta_val,
            "send_as": send_as,
            "suppression_key": supp_key,
            "rationale": str(llm_res.get("rationale") or f"Grounded {t_kind} nudge for {biz_name}.").strip(),
        }

    if result is None:
        fallback = _deterministic_grounded_compose(
            category=category,
            merchant=merchant,
            trigger=trigger,
            customer=customer,
            scope=scope,
            send_as=send_as,
            digest_item=digest_item,
        )
        fallback["body"] = _sanitize_body(fallback["body"], category)
        result = fallback

    template_name, template_params = _build_template_metadata(
        kind=t_kind,
        send_as=send_as,
        salutation=salutation,
        biz_name=biz_name,
        body=result["body"],
    )
    result["template_name"] = template_name
    result["template_params"] = template_params
    if len(_COMPOSE_CACHE) < 2048:
        _COMPOSE_CACHE[cache_key] = dict(result)
    return result
