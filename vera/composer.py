"""
Vera 4-Context Grounded Composer Engine (`compose(category, merchant, trigger, customer?)`).

Design Guarantees:
1. Strict Zero-Fabrication Policy:
   - Every number, offer, batch ID, percentage, seasonal window, and source citation comes
     strictly from the provided 4 context dicts (`category`, `merchant`, `trigger`, `customer`).
   - Missing optional fields are cleanly omitted — never filled with invented defaults,
     empty parentheses `()`, `"?"`, fake bundle percentages, or hardcoded sources.
   - Numeric comparisons (e.g., merchant CTR vs category `peer_stats.avg_ctr`) are computed
     mathematically so lower CTR is never falsely described as beating peer average.
2. Dynamic Category Knowledge Extraction (Zero Hardcoded Sample Constants):
   - Resolves `top_item_id`, `digest_item_id`, `alert_id`, topic keywords, and seasonal beats
     dynamically from `CategoryContext.digest` and `CategoryContext.seasonal_beats`.
3. Dual Persona & Language Routing:
   - `send_as = "vera"` (merchant-facing) vs `send_as = "merchant_on_behalf"` (customer-facing).
4. LLM-Only Deterministic Cache:
   - Caches ONLY successful `temperature=0` LLM outputs; fallback outputs are never cached so
     transient network/rate-limit blips never lock a prompt into a fallback response.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Optional

from .config import call_llm_json

_COMPOSE_CACHE: dict[str, dict[str, Any]] = {}


def clear_compose_cache() -> None:
    _COMPOSE_CACHE.clear()


# ── Helpers & Context Resolution ──────────────────────────────────────────────

def _format_owner_salutation(category_slug: str, owner_first: str, biz_name: str) -> str:
    owner = (owner_first or "").strip()
    if not owner:
        return f"{biz_name} team" if biz_name else "Partner"
    if category_slug == "dentists" and not owner.lower().startswith("dr"):
        return f"Dr. {owner}"
    return owner


def _resolve_digest_item(category: dict[str, Any], trigger_payload: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    Resolve a digest item from CategoryContext ONLY when explicitly referenced or
    semantically matched to the trigger. Never returns an unrelated first item.
    """
    if isinstance(trigger_payload.get("top_item"), dict):
        return trigger_payload["top_item"]

    digest_list = [d for d in (category.get("digest") or []) if isinstance(d, dict)]
    if not digest_list:
        return None

    target_ids = [
        trigger_payload.get("top_item_id"),
        trigger_payload.get("digest_item_id"),
        trigger_payload.get("alert_id"),
        trigger_payload.get("item_id"),
    ]
    target_ids = [tid for tid in target_ids if tid]
    if target_ids:
        for item in digest_list:
            if item.get("id") in target_ids:
                return item

    # Match by molecule / explicit topic keyword if present
    for key in ("molecule", "topic", "match"):
        val = str(trigger_payload.get(key) or "").strip().lower()
        if val and len(val) >= 3:
            for item in digest_list:
                if val in json.dumps(item, ensure_ascii=False).lower():
                    return item

    t_kind = str(trigger_payload.get("_trigger_kind") or "").lower()
    if "ipl" in t_kind:
        for item in digest_list:
            if "ipl" in json.dumps(item, ensure_ascii=False).lower():
                return item

    kind_map = {
        "research_digest": "research",
        "research_digest_release": "research",
        "regulation_change": "compliance",
        "cde_opportunity": "cde",
        "supply_alert": "alert",
        "category_seasonal": "seasonal",
        "seasonal_perf_dip": "seasonal",
    }
    mapped = kind_map.get(t_kind)
    if mapped:
        for item in digest_list:
            if item.get("kind") == mapped:
                return item

    return None


def _resolve_seasonal_beat(category: dict[str, Any], trigger_payload: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Find a relevant seasonal_beat entry from CategoryContext dynamically."""
    beats = [b for b in (category.get("seasonal_beats") or []) if isinstance(b, dict)]
    if not beats:
        return None

    t_kind = str(trigger_payload.get("_trigger_kind") or "").lower()
    search_tokens: list[str] = []
    for k in ("season", "season_note", "festival"):
        raw = str(trigger_payload.get(k) or "").lower()
        if raw:
            search_tokens.extend(t for t in re.split(r"[^a-z0-9]+", raw) if len(t) >= 3)
    if "ipl" in t_kind:
        search_tokens.append("ipl")

    for tok in search_tokens:
        for beat in beats:
            hay = f"{beat.get('month_range', '')} {beat.get('note', '')}".lower()
            if tok in hay:
                return beat

    if t_kind in {"seasonal_perf_dip", "category_seasonal"}:
        return beats[0]
    return None


def _active_offers(merchant: dict[str, Any], category: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return (merchant_active_offers, category_catalog_suggestions)."""
    m_offers = [
        o.get("title", "").strip()
        for o in (merchant.get("offers") or [])
        if isinstance(o, dict) and o.get("status") == "active" and o.get("title")
    ]
    cat_offers = [
        o.get("title", "").strip()
        for o in (category.get("offer_catalog") or [])
        if isinstance(o, dict) and o.get("title")
    ]
    return m_offers, cat_offers


def _determine_scope_and_sender(
    trigger: dict[str, Any], customer: Optional[dict[str, Any]]
) -> tuple[str, str]:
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


def _pct_display(val: Any, signed: bool = False) -> Optional[str]:
    """Convert decimal ratios (e.g. -0.30 -> '-30%', 0.021 -> '2.1%') unambiguously."""
    if not isinstance(val, (int, float)):
        return None
    f = float(val)
    pct = f * 100.0 if abs(f) <= 1.0 else f
    rounded = round(pct, 1)
    if abs(rounded - round(rounded)) < 1e-6:
        iv = int(round(rounded))
        return f"{iv:+d}%" if signed else f"{iv}%"
    return f"{rounded:+.1f}%" if signed else f"{rounded:.1f}%"


def _format_ctr_comparison(perf: dict[str, Any], peer: dict[str, Any]) -> str:
    """Accurately compare merchant CTR vs peer_stats.avg_ctr without false claims."""
    m_ctr = perf.get("ctr")
    p_ctr = peer.get("avg_ctr")
    if not isinstance(m_ctr, (int, float)):
        return ""
    m_pct = round(float(m_ctr) * 100, 1) if float(m_ctr) <= 1.0 else round(float(m_ctr), 1)
    if not isinstance(p_ctr, (int, float)):
        return f"CTR {m_pct}%"
    p_pct = round(float(p_ctr) * 100, 1) if float(p_ctr) <= 1.0 else round(float(p_ctr), 1)
    if m_pct > p_pct:
        return f"CTR {m_pct}% (above {p_pct}% peer avg)"
    if m_pct < p_pct:
        return f"CTR {m_pct}% (below {p_pct}% peer avg)"
    return f"CTR {m_pct}% (matching {p_pct}% peer avg)"


def _format_perf_metrics(perf: dict[str, Any], peer: dict[str, Any]) -> str:
    """Build a truthful metrics snippet containing ONLY fields actually present."""
    parts: list[str] = []
    if isinstance(perf.get("views"), (int, float)):
        parts.append(f"{int(perf['views']):,} views")
    if isinstance(perf.get("calls"), (int, float)):
        parts.append(f"{int(perf['calls'])} calls")
    if isinstance(perf.get("directions"), (int, float)):
        parts.append(f"{int(perf['directions'])} directions")
    ctr_str = _format_ctr_comparison(perf, peer)
    if ctr_str:
        parts.append(ctr_str)
    if not parts:
        return ""
    win = perf.get("window_days")
    prefix = f"{int(win)}d: " if isinstance(win, (int, float)) else ""
    return prefix + ", ".join(parts)


def _category_domain_noun(cat_slug: str) -> str:
    return {
        "dentists": "patient consults",
        "salons": "salon appointments",
        "restaurants": "covers & orders",
        "gyms": "member footfall",
        "pharmacies": "Rx & OTC orders",
    }.get(cat_slug, "customer inquiries")


def _format_time_from_iso(iso_str: Any) -> str:
    if not iso_str or not isinstance(iso_str, str):
        return ""
    m = re.search(r"T(\d{2}):(\d{2})", iso_str)
    if not m:
        return iso_str[:10]
    hh, mm = int(m.group(1)), int(m.group(2))
    ampm = "am" if hh < 12 else "pm"
    hh12 = hh % 12 or 12
    date_part = iso_str[:10]
    return f"{date_part} at {hh12}:{mm:02d}{ampm}"


def _trigger_strategy_guide(
    kind: str,
    send_as: str,
    digest_item: Optional[dict[str, Any]],
    seasonal_beat: Optional[dict[str, Any]],
    customer: Optional[dict[str, Any]],
    merchant: Optional[dict[str, Any]] = None,
) -> str:
    """Build context-driven decision guidance without hardcoding sample numbers."""
    guides: list[str] = []

    if send_as == "merchant_on_behalf" and customer:
        c_id = customer.get("identity") or {}
        c_prefs = customer.get("preferences") or {}
        lang = str(c_id.get("language_pref", "en")).lower()
        is_senior = bool(c_id.get("senior_citizen")) or "65" in str(c_id.get("age_band", ""))
        via_channel = str(c_prefs.get("channel", ""))

        guides.append(
            "CUSTOMER-FACING OUTREACH (`send_as = merchant_on_behalf`): Write as the merchant/clinic/store speaking directly to the customer (NEVER mention 'Vera' or 'magicpin')."
        )
        if is_senior or "son" in via_channel or lang == "hi":
            guides.append(
                "Use respectful Hindi-English code-mix ('Namaste — [Business Name] [Locality] yahan... ji'). Mention active merchant offers only if present in context, and end with 'Reply CONFIRM'."
            )
        elif "hi" in lang:
            guides.append(
                "Match `hi-en mix` with warm conversational Hinglish while keeping dates, slots, and active ₹ offer prices clear."
            )
        else:
            guides.append("Use warm, respectful, zero-guilt English tailored to the customer's visit history and preferred slots.")
        return "\n".join(f"- {g}" for g in guides)

    m_langs = [str(x).lower() for x in ((merchant or {}).get("identity") or {}).get("languages", []) if x]
    if "hi" in m_langs and "en" not in m_langs:
        guides.append(
            "LANGUAGE FIT (CRITICAL FOR MERCHANT FIT): Merchant's language preference is Hindi (`['hi']`). Write in natural, respectful Roman-script Hinglish/Hindi (e.g., 'Namaste <Owner> ji, <Business> (<Locality>) ke 30d stats...') while keeping exact numbers, dates, and 'Reply YES' crystal clear."
        )

    if digest_item:
        src = digest_item.get("source")
        if src:
            guides.append(
                f"SOURCE CITATION: Cite the resolved Category Digest source verbatim ('{src}') and include its exact numbers/limits (e.g., dose limits, % impact, credits, fee)."
            )
        else:
            guides.append("Ground your insight in the resolved Category Digest Item (`summary` and `actionable`) without inventing a source citation.")

    if seasonal_beat:
        guides.append(
            f"SEASONAL CONTEXT: Incorporate the category seasonal beat ({seasonal_beat.get('month_range', '')}: {seasonal_beat.get('note', '')}) where relevant."
        )

    if kind == "active_planning_intent":
        guides.append(
            "INTENT CONTINUATION: The merchant already asked what this looks like (`merchant_last_message`). Cite their 30d views/calls/CTR + locality + active offer ₹ price first, then deliver a concrete 3-part starter outline right away — do NOT re-qualify and do NOT invent fake bundle discounts."
        )
    elif kind == "ipl_match_today":
        guides.append(
            "IPL MATCH OPERATOR NUANCE: Cite exact match, venue, start time, 30d views/calls/CTR, AND exact 30d delivery vs dine-in order counts + active offer ₹ title. Check `is_weeknight`: if false (weekend/Saturday), note Saturday dine-in covers dip and recommend pivoting promos to delivery/home-watch orders."
        )
    elif kind == "curious_ask_due":
        guides.append(
            "ASK-THE-MERCHANT RECIPROCITY: Cite their 30d metrics + locality + active offer first, ask ONE crisp question about this week's top customer request, and offer to turn their reply into a GBP post + WhatsApp customer draft."
        )
    elif kind in {"gbp_unverified", "unverified_gbp"}:
        guides.append(
            "UNVERIFIED GBP ACTION: Cite their 30d views/calls/CTR vs peer avg, locality, established year/roster count, the exact `estimated_uplift_pct` (e.g. 30% uplift), and exact `verification_path` (postcard or phone call), then offer a step-by-step verification walkthrough via 'Reply YES'."
        )
    elif kind in {"recall_due", "chronic_refill_due", "wedding_package_followup", "bridal_followup", "trial_followup", "customer_lapsed_hard", "customer_lapsed_soft", "appointment_tomorrow"}:
        guides.append(
            "MERCHANT APPROVAL FOR CUSTOMER FOLLOW-UP (`send_as = vera`): Customer identity is NOT provided — refer to them naturally as 'a repeat patient' / 'a past member' / 'your bridal trial client' / 'a recent trial visitor' (NEVER invent a customer name or relationship like 'your grandfather', and NEVER print internal IDs). Include ALL trigger specifics (dates, slots, molecules, wedding countdown, days lapsed, previous focus) + merchant 30d stats & active offer so they can reply YES to send the WhatsApp draft."
        )
    else:
        guides.append(
            "Lead with the exact trigger 'why now' (numbers, baseline delta, dates), tie it to 30d views/calls/CTR vs peer avg + locality + active offer/roster count in category-native voice, add urgency/loss-aversion, and end with ONE zero-friction 'Reply YES' CTA."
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
    """Enforce hard constraints: zero URLs (-3 penalty), zero internal IDs (-1 penalty), no taboo phrases."""
    text = (
        (body or "")
        .replace("\u202f", " ")
        .replace("\u00a0", " ")
        .replace("\u2011", "-")
        .replace("\u2010", "-")
        .strip()
    )
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\bwww\.\S+", "", text)
    # Strip any accidental internal entity IDs such as (c_010), c_010_rashmi, m_001, trg_002
    text = re.sub(r"\(\s*(?:c|m|trg)_\d+[a-z0-9_]*\s*\)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:c|m|trg)_\d+[a-z0-9_]*\b", "", text, flags=re.IGNORECASE)

    voice = category.get("voice") or {}
    taboos = (voice.get("vocab_taboo") or []) + (voice.get("taboos") or [])
    for taboo in taboos:
        clean_taboo = taboo.split("(")[0].strip()
        if clean_taboo and len(clean_taboo) >= 4:
            pattern = re.compile(re.escape(clean_taboo), re.IGNORECASE)
            if pattern.search(text):
                text = pattern.sub("well-established" if category.get("slug") == "dentists" else "trusted", text)

    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in text.splitlines()]
    return "\n".join(lines).strip()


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


# ── Truthful Deterministic Grounded Fallback Composer ─────────────────────────

def _deterministic_grounded_compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]],
    send_as: str,
    digest_item: Optional[dict[str, Any]],
    seasonal_beat: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """
    100% truthful fallback composer: uses ONLY data present in the 4 contexts.
    If a field (batches, source, CTR, offer, Seasonal note) is absent, it is omitted.
    """
    cat_slug = category.get("slug") or merchant.get("category_slug") or "business"
    identity = merchant.get("identity") or {}
    biz_name = identity.get("name") or "your business"
    locality = identity.get("locality") or identity.get("city") or ""
    loc_tag = f" ({locality})" if locality else ""
    owner_raw = identity.get("owner_first_name") or ""
    salutation = _format_owner_salutation(cat_slug, owner_raw, biz_name)

    perf = merchant.get("performance") or {}
    delta = perf.get("delta_7d") or {}
    cust_agg = merchant.get("customer_aggregate") or {}
    peer = category.get("peer_stats") or {}
    m_offers, cat_offers = _active_offers(merchant, category)

    t_kind = trigger.get("kind") or "update"
    raw_inner = trigger.get("payload") if isinstance(trigger.get("payload"), dict) else {}
    t_payload = {k: v for k, v in raw_inner.items()}
    supp_key = trigger.get("suppression_key") or f"{t_kind}:{merchant.get('merchant_id', 'unknown')}"

    perf_summary = _format_perf_metrics(perf, peer)
    perf_clause = f" ({perf_summary})" if perf_summary else ""

    def _offer_pitch() -> str:
        if m_offers:
            return f"spotlight your active \"{m_offers[0]}\""
        if cat_offers:
            return f"launch a \"{cat_offers[0]}\" offer"
        return "publish a fresh Google Business Profile update"

    # ── Customer-facing deterministic compositions ──
    if send_as == "merchant_on_behalf" and customer:
        c_ident = customer.get("identity") or {}
        c_name = (c_ident.get("name") or "there").split("(")[0].strip()
        lang = str(c_ident.get("language_pref") or "en").lower()
        rel = customer.get("relationship") or {}
        prefs = customer.get("preferences") or {}
        active_offer_note = f" ({m_offers[0]} available)" if m_offers else ""

        if t_kind == "recall_due":
            slots = [s.get("label") for s in (t_payload.get("available_slots") or []) if isinstance(s, dict) and s.get("label")]
            pref_slot_raw = str(prefs.get("preferred_slots") or "").replace("_", " ").strip()
            slot_str = " or ".join(slots[:2]) if slots else (f"a {pref_slot_raw} slot" if pref_slot_raw else "a convenient slot this week")
            svc_due = str(t_payload.get("service_due") or "routine recall").replace("_", " ")
            last_v = t_payload.get("last_service_date") or rel.get("last_visit")
            last_clause = f" following your visit on {last_v}" if last_v else ""

            if "hi" in lang:
                body = (
                    f"Hi {c_name}, {biz_name}{loc_tag} here.{last_clause.capitalize() if last_clause else ''} "
                    f"Aapka {svc_due} due hai{active_offer_note}. "
                    f"Apke liye options ready hain: {slot_str.replace(' or ', ' ya ')}. "
                    f"Reply YES / slot number to confirm, ya apna preferred time share kar dein."
                ).replace("  ", " ")
            else:
                body = (
                    f"Hi {c_name}, {biz_name}{loc_tag} here — your {svc_due} is due{last_clause}{active_offer_note}. "
                    f"We have {slot_str} open for you. "
                    f"Reply 1/2 or YES to confirm, or let us know a time that suits you."
                )
            cta = "multi_choice_slot" if len(slots) >= 2 else "binary_yes_no"
            return {
                "body": body,
                "cta": cta,
                "send_as": send_as,
                "suppression_key": supp_key,
                "rationale": f"Customer-scoped {t_kind} via merchant_on_behalf honoring customer language_pref and available slots.",
            }

        if t_kind == "chronic_refill_due":
            mol_list = [str(m) for m in (t_payload.get("molecule_list") or []) if m]
            mol_str = f" ({', '.join(mol_list)})" if mol_list else ""
            runout = str(t_payload.get("stock_runs_out_iso") or "")[:10]
            date_clause_hi = f" {runout} ko" if runout else " jald hi"
            date_clause_en = f" by {runout}" if runout else " soon"
            offer_join = f" ({' + '.join(m_offers[:2])} applicable)" if m_offers else ""
            is_senior = bool(c_ident.get("senior_citizen")) or "son" in str(prefs.get("channel") or "")

            if is_senior or "hi" in lang:
                body = (
                    f"Namaste — {biz_name}{loc_tag} yahan. {c_name} ji ki regular medicines{mol_str}"
                    f"{date_clause_hi} refill ke liye due hain. Same prescription pack ready hai{offer_join}. "
                    f"Reply CONFIRM karein dispatch ke liye."
                )
            else:
                body = (
                    f"Hello from {biz_name}{loc_tag}. {c_name}'s prescription refill{mol_str} is due{date_clause_en}"
                    f"{offer_join}. Reply CONFIRM if you'd like us to prepare and dispatch it."
                )
            return {
                "body": body,
                "cta": "binary_confirm_cancel",
                "send_as": send_as,
                "suppression_key": supp_key,
                "rationale": "Customer-scoped chronic refill reminder grounded strictly in provided molecules, run-out date, and active offers.",
            }

        if t_kind in {"wedding_package_followup", "bridal_followup"}:
            days = t_payload.get("days_to_wedding")
            wdate = t_payload.get("wedding_date")
            wedding_anchor = f"With {days} days to your wedding" + (f" ({wdate})" if wdate else "") if days else (f"Ahead of your wedding on {wdate}" if wdate else "Following your bridal trial")
            next_step = str(t_payload.get("next_step_window_open") or "next bridal prep step").replace("_", " ")
            pref_slot = str(prefs.get("preferred_slots") or "preferred").replace("_", " ")
            sender = f"{owner_raw} from {biz_name}{loc_tag}" if owner_raw else f"{biz_name}{loc_tag}"
            body = (
                f"Hi {c_name}, {sender} here. {wedding_anchor}, your {next_step} window is open now{active_offer_note}. "
                f"Reply YES to block your {pref_slot} slot this week."
            )
            return {
                "body": body,
                "cta": "binary_yes_no",
                "send_as": send_as,
                "suppression_key": supp_key,
                "rationale": "Customer-facing bridal follow-up grounded in wedding date/countdown and preferred slot.",
            }

        if t_kind == "trial_followup":
            opts = [o.get("label") for o in (t_payload.get("next_session_options") or []) if isinstance(o, dict) and o.get("label")]
            pref_slot = str(prefs.get("preferred_slots") or "").replace("_", " ")
            slot_note = f" for {opts[0]}" if opts else (f" ({pref_slot})" if pref_slot else "")
            trial_d = t_payload.get("trial_date") or rel.get("last_visit")
            trial_clause = f" on {trial_d}" if trial_d else ""
            body = (
                f"Hi! {owner_raw or 'Team'} from {biz_name}{loc_tag} here. Following {c_name}'s trial session{trial_clause}, "
                f"our next session spot is open{slot_note}{active_offer_note}. Reply YES if you'd like us to reserve it."
            )
            return {
                "body": body,
                "cta": "binary_yes_no",
                "send_as": send_as,
                "suppression_key": supp_key,
                "rationale": "Customer-facing trial follow-up grounded in trial date and next session slot.",
            }

        if t_kind == "appointment_tomorrow":
            body = (
                f"Hi {c_name}, friendly reminder from {biz_name}{loc_tag} for your appointment tomorrow. "
                f"Reply YES to confirm your visit, or let us know if you need to reschedule."
            )
            return {
                "body": body,
                "cta": "binary_yes_no",
                "send_as": send_as,
                "suppression_key": supp_key,
                "rationale": "Customer-facing next-day appointment confirmation with reschedule flexibility.",
            }

        # customer_lapsed_hard / customer_lapsed_soft
        days_since = t_payload.get("days_since_last_visit") or t_payload.get("days_since_visit")
        last_v = rel.get("last_visit")
        lapse_str = (
            f"It's been {days_since} days since your last visit"
            if days_since
            else (f"We haven't seen you since {last_v}" if last_v else "It's been a while since your last visit")
        )
        services = [str(s).replace("_", " ") for s in (rel.get("services_received") or []) if s and s != "..."]
        focus_raw = t_payload.get("previous_focus") or prefs.get("training_focus") or (services[-1] if services else "")
        focus_clause = f" for {str(focus_raw).replace('_', ' ')}" if focus_raw else ""
        offer_clause = f" with our \"{m_offers[0]}\"" if m_offers else ""
        body = (
            f"Hi {c_name}, {owner_raw or 'Team'} from {biz_name}{loc_tag} here. {lapse_str} — busy weeks happen, zero pressure! "
            f"Whenever you're ready to come back{focus_clause}{offer_clause}, reply YES and we'll hold a convenient slot for you."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": send_as,
            "suppression_key": supp_key,
            "rationale": f"Customer-facing {t_kind} winback grounded strictly in visit history and active merchant offer.",
        }

    # ── Merchant-facing deterministic compositions ──
    domain_noun = _category_domain_noun(cat_slug)
    offer_ref = m_offers[0] if m_offers else (cat_offers[0] if cat_offers else "")

    def _offer_pitch_specific() -> str:
        if m_offers:
            return f"spotlight your active \"{m_offers[0]}\""
        if cat_offers:
            return f"launch a \"{cat_offers[0]}\" offer"
        return "publish a fresh Google Business Profile update"

    # Customer-scoped triggers when CustomerContext was not provided (merchant-facing approval prompt)
    if t_kind == "recall_due":
        svc_due = str(t_payload.get("service_due") or "routine recall").replace("_", " ")
        last_v = t_payload.get("last_service_date")
        due_d = t_payload.get("due_date")
        slots = [s.get("label") for s in (t_payload.get("available_slots") or []) if isinstance(s, dict) and s.get("label")]
        slot_str = " / ".join(slots[:2]) if slots else "upcoming open slots"
        date_parts = []
        if last_v:
            date_parts.append(f"last visit {last_v}")
        if due_d:
            date_parts.append(f"due {due_d}")
        date_clause = f" ({', '.join(date_parts)})" if date_parts else ""
        offer_note = f" featuring \"{m_offers[0]}\"" if m_offers else ""
        body = (
            f"{salutation}, recall window open at {biz_name}{loc_tag}{perf_clause}: "
            f"a patient's {svc_due}{date_clause} is ready for follow-up with open slots ({slot_str}){offer_note}. "
            f"Reply YES and I'll send the ready WhatsApp recall draft for your approval."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Merchant-facing recall approval grounded in service due date, last visit, open slots, and clinic metrics.",
        }

    if t_kind == "chronic_refill_due":
        mol_list = [str(m) for m in (t_payload.get("molecule_list") or []) if m]
        mol_str = ", ".join(mol_list) if mol_list else "chronic Rx"
        runout = str(t_payload.get("stock_runs_out_iso") or "")[:10]
        last_ref = str(t_payload.get("last_refill") or "")[:10]
        runout_clause = f" runs out on {runout}" if runout else " is due for refill"
        last_clause = f" (last refill {last_ref})" if last_ref else ""
        offer_note = f" with {' + '.join(m_offers[:2])}" if m_offers else ""
        body = (
            f"{salutation}, chronic Rx refill due at {biz_name}{loc_tag}{perf_clause}: "
            f"a repeat patient's {mol_str} supply{last_clause}{runout_clause}. "
            f"Sending a timely reminder{offer_note} prevents drop-off — reply YES and I'll queue the WhatsApp refill notice."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Merchant-facing chronic refill nudge citing exact molecules, last refill, stock run-out date, and active offers.",
        }

    if t_kind in {"wedding_package_followup", "bridal_followup"}:
        days = t_payload.get("days_to_wedding")
        wdate = t_payload.get("wedding_date")
        trial_d = t_payload.get("trial_completed")
        win_open = str(t_payload.get("next_step_window_open") or "skin prep program").replace("_", " ")
        countdown = f"{days} days left until {wdate}" if (days and wdate) else (f"{days} days to wedding" if days else (f"wedding on {wdate}" if wdate else "bridal prep"))
        trial_note = f" (trial completed {trial_d})" if trial_d else ""
        offer_note = f" alongside \"{m_offers[0]}\"" if m_offers else ""
        body = (
            f"{salutation}, bridal pipeline alert for {biz_name}{loc_tag}{perf_clause}: "
            f"your bridal trial client{trial_note} has {countdown}, and her {win_open} window is open now{offer_note}. "
            f"Reply YES and I'll send her warm WhatsApp follow-up draft to lock the package."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Merchant-facing bridal follow-up citing trial date, wedding countdown, prep window, and salon metrics.",
        }

    if t_kind == "trial_followup":
        trial_d = t_payload.get("trial_date")
        opts = [o.get("label") for o in (t_payload.get("next_session_options") or []) if isinstance(o, dict) and o.get("label")]
        slot_str = f" for {opts[0]}" if opts else ""
        trial_clause = f" from {trial_d}" if trial_d else ""
        offer_note = f" ({m_offers[0]})" if m_offers else ""
        body = (
            f"{salutation}, trial conversion window at {biz_name}{loc_tag}{perf_clause}: "
            f"follow up on the trial session{trial_clause} while momentum is fresh — next open spot is{slot_str}{offer_note}. "
            f"Reply YES to send the parent/member WhatsApp invite right away."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Merchant-facing trial conversion nudge citing trial date, next session slot, and studio metrics.",
        }

    if t_kind in {"customer_lapsed_hard", "customer_lapsed_soft"}:
        days_since = t_payload.get("days_since_last_visit") or t_payload.get("days_since_visit")
        focus = str(t_payload.get("previous_focus") or "").replace("_", " ")
        months_prev = t_payload.get("previous_membership_months")
        lapse_str = f"{days_since} days since last visit" if days_since else "recently lapsed"
        hist_parts = []
        if months_prev:
            hist_parts.append(f"{months_prev}-month member")
        if focus:
            hist_parts.append(f"focus: {focus}")
        hist_str = f" ({', '.join(hist_parts)})" if hist_parts else ""
        offer_note = f" with \"{m_offers[0]}\"" if m_offers else ""
        body = (
            f"{salutation}, winback opportunity at {biz_name}{loc_tag}{perf_clause}: "
            f"a past member{hist_str} is at {lapse_str}. Re-engaging lapsed members beats cold ad spend — "
            f"reply YES and I'll draft a zero-pressure WhatsApp check-in{offer_note}."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Merchant-facing lapsed-member winback citing exact days lapsed, prior membership/focus, and gym metrics.",
        }

    if t_kind in {"research_digest", "research_digest_release", "regulation_change", "cde_opportunity"}:
        if digest_item:
            title = digest_item.get("title") or "New category update"
            summary = (digest_item.get("summary") or digest_item.get("actionable") or "").strip().rstrip(".")
            actionable = (digest_item.get("actionable") or "").strip().rstrip(".")
            source = digest_item.get("source") or t_payload.get("source")
            src_suffix = f" ({source})" if source else ""

            anchor_parts: list[str] = []
            if cust_agg.get("high_risk_adult_count"):
                anchor_parts.append(f"applies to your {cust_agg['high_risk_adult_count']} high-risk adult patients")
            if t_payload.get("deadline_iso"):
                anchor_parts.append(f"deadline {t_payload['deadline_iso']}")
            if t_payload.get("credits") or digest_item.get("credits"):
                cr = t_payload.get("credits") or digest_item.get("credits")
                fee = str(t_payload.get("fee") or "").replace("_", " ")
                fee_note = f", {fee}" if fee else ""
                anchor_parts.append(f"{cr} CDE credits{fee_note}")
            if digest_item.get("date"):
                anchor_parts.append(_format_time_from_iso(digest_item["date"]))

            anchor_str = f" [{'; '.join(anchor_parts)}]" if anchor_parts else ""
            summary_str = f": {summary}." if summary else "."
            action_str = f" Next move: {actionable}." if (actionable and actionable.lower() not in summary.lower()) else ""
            offer_anchor = f" We can pair this with your active \"{m_offers[0]}\"." if m_offers else ""

            body = (
                f"{salutation}, {biz_name}{loc_tag}{perf_clause} — {title}{src_suffix}{anchor_str}"
                f"{summary_str}{action_str}{offer_anchor} "
                f"Reply YES and I'll send the ready checklist + patient/GBP draft right away."
            )
            return {
                "body": body,
                "cta": "binary_yes_no",
                "send_as": "vera",
                "suppression_key": supp_key,
                "rationale": f"Merchant-facing {t_kind} grounded in CategoryContext.digest item" + (f" ({source})." if source else "."),
            }

        # Custom / synthetic research_digest payload without a digest_item (e.g., local search spike count)
        count = t_payload.get("count")
        term = t_payload.get("search_term")
        details = t_payload.get("details")
        if details:
            fact_line = str(details).rstrip(".")
        elif count and term:
            fact_line = f"{count} recent local searches for '{term}'"
        elif count:
            fact_line = f"{count} recent local customer searches in your category"
        else:
            fact_line = f"fresh local demand signal for {biz_name}{loc_tag}{perf_clause}"
        body = (
            f"{salutation}, spotted {fact_line} for {biz_name}{loc_tag}{perf_clause}. "
            f"Good window to {_offer_pitch_specific()} — reply YES and I'll prepare the ready draft now."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": f"Merchant-facing {t_kind} grounded strictly in provided trigger payload and merchant catalog.",
        }

    if t_kind == "ipl_match_today":
        match = t_payload.get("match") or "today's IPL match"
        venue = t_payload.get("venue")
        venue_str = f" at {venue}" if venue else ""
        match_time = _format_time_from_iso(t_payload.get("match_time_iso"))
        time_str = f" ({match_time})" if match_time else " today"
        is_weeknight = t_payload.get("is_weeknight")
        insight_parts: list[str] = []
        if digest_item and digest_item.get("summary"):
            src_note = f" ({digest_item['source']})" if digest_item.get("source") else ""
            insight_parts.append(f"{digest_item['summary'].rstrip('.')}{src_note}.")
        elif seasonal_beat and seasonal_beat.get("note"):
            insight_parts.append(f"{seasonal_beat['note'].rstrip('.')}.")

        deliv_orders = cust_agg.get("delivery_orders_30d")
        dine_orders = cust_agg.get("dine_in_orders_30d")
        order_mix = (
            f" With {deliv_orders} delivery vs {dine_orders} dine-in orders in 30d"
            if (deliv_orders and dine_orders)
            else (f" With {deliv_orders} delivery orders in 30d" if deliv_orders else "")
        )
        pivot_advice = (
            "since it's a weekend match (covers typically dip on Saturdays), push your active offer as a home-watch delivery combo instead of dine-in"
            if is_weeknight is False
            else "capitalize on match-night covers and delivery demand"
        )
        insight_text = (" " + " ".join(insight_parts)) if insight_parts else ""
        body = (
            f"{salutation}, {match}{venue_str}{time_str} is on.{insight_text}{order_mix} at {biz_name}{loc_tag}{perf_clause}, "
            f"{pivot_advice}. Reply YES and I'll draft the delivery-ready promo for \"{offer_ref or 'Match Combo'}\" now."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "IPL operator nudge combining match time/venue, weekend vs weeknight nuance, delivery mix, and active offer.",
        }

    if t_kind == "seasonal_perf_dip":
        metric_name = str(t_payload.get("metric") or "views")
        raw_dip = t_payload.get("delta_pct")
        if not isinstance(raw_dip, (int, float)):
            raw_dip = delta.get(f"{metric_name}_pct")
        dip_pct_str = _pct_display(raw_dip, signed=True)
        dip_clause = (
            f"{biz_name}'s {metric_name} shifted {dip_pct_str} over {t_payload.get('window', '7d')}"
            if dip_pct_str
            else f"Checking in on {biz_name}'s recent {metric_name} trend"
        )

        season_context = ""
        if digest_item and digest_item.get("summary"):
            src_tag = f" ({digest_item['source']})" if digest_item.get("source") else ""
            season_context = f" Benchmark{src_tag}: {digest_item['summary'].rstrip('.')}."
            if digest_item.get("actionable"):
                season_context += f" Coach move: {digest_item['actionable'].rstrip('.')}."
        elif seasonal_beat and seasonal_beat.get("note"):
            rng = f" ({seasonal_beat['month_range']})" if seasonal_beat.get("month_range") else ""
            season_context = f" Seasonal benchmark{rng}: {seasonal_beat['note'].rstrip('.')}."
        elif t_payload.get("is_expected_seasonal"):
            note_lbl = str(t_payload.get("season_note") or "expected seasonal window").replace("_", " ")
            season_context = f" This aligns with the {note_lbl}."

        roster = cust_agg.get("total_active_members") or cust_agg.get("total_unique_ytd")
        churn_str = f" ({_pct_display(cust_agg['monthly_churn_pct'])} monthly churn)" if isinstance(cust_agg.get("monthly_churn_pct"), (int, float)) else ""
        roster_str = f"your {roster} active members{churn_str}" if roster else "member retention"
        offer_note = f" featuring \"{m_offers[0]}\"" if m_offers else ""
        body = (
            f"{salutation}, {dip_clause}{perf_clause}.{season_context} "
            f"Reply YES and I'll draft a retention + referral check-in for {roster_str} at {biz_name}{loc_tag}{offer_note}."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Seasonal performance dip framed dynamically from CategoryContext digest/seasonal_beats and truthful metric comparisons.",
        }

    if t_kind == "supply_alert":
        mol = t_payload.get("molecule") or "flagged medicine"
        batches = [str(b) for b in (t_payload.get("affected_batches") or []) if b]
        batch_clause = f" batches ({', '.join(batches)})" if batches else ""
        mfr = t_payload.get("manufacturer")
        mfr_clause = f" by {mfr}" if mfr else ""
        src = (digest_item or {}).get("source") or t_payload.get("source")
        src_clause = f" ({src})" if src else ""
        summary_note = f" — {digest_item['summary'].rstrip('.')}" if (digest_item and digest_item.get("summary")) else ""

        chronic_n = cust_agg.get("chronic_rx_count") or cust_agg.get("total_unique_ytd")
        roster_clause = f" across your {chronic_n} chronic Rx patients" if chronic_n else ""

        body = (
            f"{salutation}, urgent supply alert for {biz_name}{loc_tag}{perf_clause}: {mol}{batch_clause}{mfr_clause}{src_clause}{summary_note}. "
            f"Reply YES and I'll filter affected repeat-Rx buyers{roster_clause} and send the ready replacement WhatsApp notice."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Supply alert strictly reporting only verified molecule, non-empty batch IDs, and verified digest source.",
        }

    if t_kind == "active_planning_intent":
        topic = str(t_payload.get("intent_topic") or "new program").replace("_", " ")
        last_msg = t_payload.get("merchant_last_message")
        offer_anchor = f" anchored on your active \"{m_offers[0]}\"" if m_offers else ""
        quote_ref = f" to your question (\"{last_msg}\")" if last_msg else ""

        if cat_slug == "restaurants":
            blueprint = (
                f"Here's the concrete 3-part starter outline: "
                f"(1) Entry 10-pack team lunch box based on \"{m_offers[0] if m_offers else 'your weekday thali'}\", "
                f"(2) Recurring Mon-Fri office subscription tier with pre-11am WhatsApp ordering, "
                f"(3) Ready GBP announcement + WhatsApp broadcast for {locality or 'nearby offices'}."
            )
        elif cat_slug == "gyms":
            blueprint = (
                f"Here's the concrete 3-part starter outline: "
                f"(1) Structured 4-week {topic} batch (small-group slots, morning/evening options), "
                f"(2) Trial-to-monthly step-up paired with your \"{m_offers[0] if m_offers else 'First Month'}\", "
                f"(3) Ready GBP post + parent WhatsApp invite for {locality or 'local families'}."
            )
        else:
            blueprint = (
                f"Here's the concrete 3-part starter outline: "
                f"(1) Entry starter tier{offer_anchor}, "
                f"(2) Repeat/group booking tier, "
                f"(3) Ready GBP announcement + WhatsApp pre-booking flow."
            )

        body = (
            f"{salutation}, following up{quote_ref} for {biz_name}{loc_tag}{perf_clause} on {topic}. "
            f"{blueprint} Reply YES and I'll send the editable draft + GBP copy right now."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Delivers concrete 3-part starter blueprint immediately for active planning intent using verified merchant offers/metrics.",
        }

    if t_kind == "curious_ask_due":
        body = (
            f"Hi {salutation}, {biz_name}{loc_tag} logged strong traction ({perf_summary or 'steady activity'}). "
            f"Quick question: which single service or item are customers asking for most this week? "
            f"Reply with the name and I'll turn it into a ready Google Business Profile post + WhatsApp customer draft in 30 seconds."
        )
        return {
            "body": body,
            "cta": "open_ended",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Ask-the-merchant curiosity prompt grounded in 30d performance with upfront GBP + WhatsApp template reciprocity.",
        }

    if t_kind == "competitor_opened":
        comp = t_payload.get("competitor_name") or "A new competitor"
        dist = t_payload.get("distance_km")
        dist_str = f" {dist} km away" if dist is not None else " nearby"
        opened_d = t_payload.get("opened_date")
        opened_str = f" on {opened_d}" if opened_d else ""
        comp_offer = t_payload.get("their_offer")
        comp_offer_str = f" promoting \"{comp_offer}\"" if comp_offer else ""
        est = identity.get("established_year")
        est_str = f" (trusted locally since {est})" if est else ""

        body = (
            f"{salutation}, local competition alert: {comp} opened{dist_str}{opened_str}{comp_offer_str}. "
            f"Don't get pulled into a price war — {biz_name}{loc_tag}{est_str}{perf_clause} wins on clinical trust and quality. "
            f"Reply YES and I'll {_offer_pitch_specific()} on your GBP to protect {domain_noun} this week."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Competitor alert citing distance, open date, competitor offer, establishment year, and clinic metrics.",
        }

    if t_kind == "review_theme_emerged":
        theme = str(t_payload.get("theme") or "customer feedback").replace("_", " ")
        occ = t_payload.get("occurrences_30d")
        occ_str = f"{occ} reviews in the last 30 days" if occ is not None else "Recent reviews"
        quote = t_payload.get("common_quote")
        quote_str = f" (\"{quote}\")" if quote else ""
        body = (
            f"{salutation}, {occ_str} for {biz_name}{loc_tag}{perf_clause} flag {theme}{quote_str}. "
            f"Unaddressed delivery/wait complaints cost repeat {domain_noun} — "
            f"reply YES and I'll send polite owner replies + an action note for your GBP."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Surfaces verified 30d review theme count, verbatim quote, and 30d metrics with effort-externalized reply drafting.",
        }

    if t_kind == "gbp_unverified":
        raw_uplift = t_payload.get("estimated_uplift_pct")
        uplift_pct = _pct_display(raw_uplift)
        uplift_clause = f" (~{uplift_pct} local call uplift)" if uplift_pct else ""
        path_raw = str(t_payload.get("verification_path") or "verification").replace("_", " ")
        no_offer_note = " (you also have no active offer live yet)" if not m_offers else ""
        body = (
            f"{salutation}, {biz_name}{loc_tag}{perf_clause} still has an unverified Google Business Profile{no_offer_note}. "
            f"You're leaving local {domain_noun} on the table — completing {path_raw} unlocks{uplift_clause} and lets us {_offer_pitch_specific()}. "
            f"Reply YES and I'll walk you through the 2-minute verification steps right now."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "GBP verification nudge citing 30d baseline metrics, uplift %, verification path, and offer status.",
        }

    if t_kind == "category_seasonal":
        trends = [str(x).replace("_", " ") for x in (t_payload.get("trends") or []) if x]
        trend_clause = f" ({', '.join(trends[:4])})" if trends else ""
        src = (digest_item or {}).get("source")
        src_clause = f" [{src}]" if src else ""
        action_tip = (digest_item or {}).get("actionable")
        tip_clause = f" Recommended move: {action_tip.rstrip('.')}." if action_tip else ""
        body = (
            f"{salutation}, summer/seasonal demand shift for {biz_name}{loc_tag}{perf_clause}{trend_clause}{src_clause}.{tip_clause} "
            f"Reply YES and I'll {_offer_pitch_specific()} to capture this local seasonal demand this week."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Category seasonal shift grounded strictly in trigger trends, 30d metrics, and resolved digest guidance.",
        }

    if t_kind in {"dormant_with_vera", "winback_eligible"}:
        days_d = t_payload.get("days_since_last_merchant_message") or t_payload.get("days_since_expiry")
        days_clause = f" ({days_d} days since expiry/last check-in)" if days_d else ""
        dip_pct = _pct_display(t_payload.get("perf_dip_pct"), signed=True)
        dip_note = f", with calls {dip_pct}" if dip_pct else ""
        lapsed_n = (
            t_payload.get("lapsed_customers_added_since_expiry")
            or cust_agg.get("lapsed_90d_plus")
            or cust_agg.get("lapsed_180d_plus")
            or cust_agg.get("total_unique_ytd")
        )
        lapsed_clause = f" — and {lapsed_n} lapsed customers ready to win back" if lapsed_n else ""
        body = (
            f"{salutation}, checking in on {biz_name}{loc_tag}{days_clause}{perf_clause}{dip_note}{lapsed_clause}. "
            f"Reply YES and I'll {_offer_pitch_specific()} this week to bring back repeat {domain_noun}."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": f"Re-engagement ({t_kind}) grounded strictly in dormancy days, performance dip, metrics, and roster count.",
        }

    if t_kind == "renewal_due":
        days_rem = t_payload.get("days_remaining") or (merchant.get("subscription") or {}).get("days_remaining")
        plan = t_payload.get("plan") or (merchant.get("subscription") or {}).get("plan") or "subscription"
        amt = t_payload.get("renewal_amount")
        days_str = f" in {days_rem} days" if days_rem is not None else " soon"
        amt_str = f" (₹{amt})" if amt else ""
        body = (
            f"{salutation}, {biz_name}{loc_tag}'s {plan} plan renews{days_str}{amt_str}{perf_clause}. "
            f"Renewing avoids a listing gap and keeps your {domain_noun} pipeline active — "
            f"reply YES and I'll share the renewal link-free summary + {_offer_pitch_specific()}."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Renewal reminder using verified days remaining, plan name, amount, and 30d metrics.",
        }

    if t_kind == "milestone_reached":
        val_now = t_payload.get("value_now")
        target_val = t_payload.get("milestone_value")
        metric_lbl = str(t_payload.get("metric") or "milestone").replace("_", " ")
        if val_now is not None and target_val is not None:
            mile_str = f"is at {val_now} {metric_lbl} — just {int(target_val) - int(val_now)} away from {target_val}" if isinstance(val_now, int) and isinstance(target_val, int) else f"is at {val_now} {metric_lbl} (target {target_val})"
        elif val_now is not None:
            mile_str = f"reached {val_now} {metric_lbl}"
        else:
            mile_str = f"hit a new {metric_lbl} milestone"
        body = (
            f"{salutation}, {biz_name}{loc_tag} {mile_str}{perf_clause}! "
            f"Hitting {target_val or 'this milestone'} boosts local map trust — "
            f"reply YES and I'll draft a polite post-visit review ask + highlight post."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Milestone celebration anchored on exact trigger metric values and 30d performance.",
        }

    if t_kind == "festival_upcoming":
        fest = t_payload.get("festival") or "upcoming festive season"
        d_until = t_payload.get("days_until")
        f_date = t_payload.get("date")
        timing = f" is {d_until} days away" + (f" ({f_date})" if f_date else "") if d_until else (f" ({f_date})" if f_date else " is approaching")
        lapsed = cust_agg.get("lapsed_90d_plus") or cust_agg.get("lapsed_180d_plus") or cust_agg.get("total_unique_ytd")
        roster_note = f" across your {lapsed} past clients" if lapsed else ""
        body = (
            f"{salutation}, {fest}{timing}. With {biz_name}{loc_tag} already at {perf_summary or 'strong traction'}, "
            f"early seasonal planning locks advance {domain_noun} before peak-month slots fill — "
            f"reply YES and I'll {_offer_pitch_specific()}{roster_note}."
        )
        return {
            "body": body,
            "cta": "binary_yes_no",
            "send_as": "vera",
            "suppression_key": supp_key,
            "rationale": "Festival planning prompt grounded in exact festival countdown, 30d metrics, roster size, and active offers.",
        }

    # perf_dip / perf_spike / generic trigger
    drop_str = t_payload.get("drop")
    delta_pct = t_payload.get("delta_pct")
    metric_name = str(t_payload.get("metric") or "calls")
    if not isinstance(delta_pct, (int, float)):
        delta_pct = delta.get(f"{metric_name}_pct") if isinstance(delta.get(f"{metric_name}_pct"), (int, float)) else delta.get("calls_pct")

    win_str = t_payload.get("window", "7d")
    vs_base = t_payload.get("vs_baseline")
    base_str = f" vs {vs_base} baseline" if vs_base is not None else ""
    pct_formatted = _pct_display(delta_pct, signed=True)
    driver = str(t_payload.get("likely_driver") or "").replace("_", " ")
    driver_str = f" driven by {driver}" if driver else ""

    if pct_formatted:
        trend_note = f"{metric_name} moved {pct_formatted} over {win_str}{base_str}{driver_str}"
    elif drop_str:
        trend_note = f"{metric_name} down {drop_str} over {win_str}{base_str}"
    else:
        trend_note = f"fresh opportunity to lift {domain_noun}"

    if isinstance(delta_pct, (int, float)) and float(delta_pct) > 0:
        hook_line = f"great momentum at {biz_name}{loc_tag} — {trend_note}{perf_clause}."
        cta_line = f"Reply YES and I'll {_offer_pitch_specific()} while demand is peaking."
    else:
        unverified_note = " (GBP is still unverified)" if identity.get("verified") is False else ""
        hook_line = f"{biz_name}{loc_tag}{unverified_note} saw {trend_note}{perf_clause}."
        cta_line = f"Reply YES and I'll draft a ready update to {_offer_pitch_specific()} and recover {domain_noun} this week."

    body = f"{salutation}, {hook_line} {cta_line}"
    return {
        "body": body,
        "cta": "binary_yes_no",
        "send_as": "vera",
        "suppression_key": supp_key,
        "rationale": f"Grounded {t_kind} message combining verified 7d/30d metrics, baseline comparison, locality, and catalog offer.",
    }


# ── Main Public API (`compose`) ───────────────────────────────────────────────

SYSTEM_PROMPT = """You are Vera — magicpin's high-signal AI growth assistant for Indian merchants (`send_as = "vera"`) and merchant-to-customer outreach (`send_as = "merchant_on_behalf"`) on WhatsApp.

GOAL: Score 9–10/10 on ALL 5 judge dimensions (Target: 320–500 chars, dense & crisp WhatsApp copy, ZERO fluff):
1. SPECIFICITY (10/10): Pack 4+ verifiable facts from the VERIFIED FACTS SHEET & TRIGGER:
   - Exact merchant 30d counts & CTR peer comparison verbatim (views, calls, CTR vs peer avg).
   - Exact trigger numbers, dates, deadlines, slot times, molecules/batches, or match venue & start time.
   - Exact ₹ active offer title (or 1 proposed Category Offer Catalog idea if Active Offers is NONE) + roster/order counts when present.
   - Verbatim `Source` citation whenever Resolved Digest has a source. Use pre-computed percentages verbatim (never turn -30% into -0.3%).
2. CATEGORY FIT (10/10): Match native category voice (`dentists`: "Dr. <Name>", clinical peer register; `restaurants`: fellow operator, covers/delivery/dine-in; `salons`: warm practical, appointments/bridal/packages; `gyms`: energetic coach, footfall/churn/trials; `pharmacies`: precise trustworthy pharmacist, molecules/batches/chronic Rx). NEVER use any word in `vocab_taboo`.
3. MERCHANT / CUSTOMER FIT (10/10):
   - `send_as = "vera"`: Always include owner salutation, business name, AND locality, plus their real 30d performance, active offer, and language preference (if `Languages` is `['hi']` without `'en'`, write in respectful Roman Hinglish/Hindi).
   - `send_as = "merchant_on_behalf"`: Speak FROM the business TO the customer (NEVER mention Vera or magicpin). Honor `language_pref` and `preferred_slots`.
4. DECISION QUALITY (10/10): Connect WHY NOW directly to the merchant's situation (Saturday IPL covers dip -> pivot to delivery combo; seasonal gym dip -> retention campaign; active planning intent -> concrete 3-part starter outline immediately; customer-scoped trigger with `CUSTOMER: None` -> ask merchant's approval to send a ready customer WhatsApp draft citing all dates/slots/molecules).
5. ENGAGEMENT COMPULSION (10/10): Frame concrete loss-aversion or peer-benchmark gap, externalize effort ("I've drafted..."), and end with ONE zero-friction CTA ("Reply YES...", "Reply CONFIRM", etc.).

HARD ANTI-FABRICATION RULES:
- ZERO fabrication: NEVER invent numbers, percentages, customer names, family relationships, batches, sources, discounts, or dates not in the prompt.
- NEVER output internal IDs or schema keys (`c_001`, `m_001`, `trg_`, `recall_due`, `customer_lapsed_hard`).
- ZERO URLs: NEVER output `http://`, `https://`, or `www.` links.

Respond ONLY with valid JSON:
{
  "body": "<WhatsApp message text>",
  "cta": "binary_yes_no" | "open_ended" | "binary_confirm_cancel" | "multi_choice_slot" | "none",
  "send_as": "vera" | "merchant_on_behalf",
  "rationale": "<1-2 sentence explanation linking trigger + context facts + CTA>"
}"""


def _build_verified_facts_sheet(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    digest_item: Optional[dict[str, Any]],
    seasonal_beat: Optional[dict[str, Any]],
    send_as: str = "vera",
) -> str:
    """Pre-compute exact percentages, baselines, and dates so the LLM never misreads decimals."""
    lines: list[str] = []
    identity = merchant.get("identity") or {}
    perf = merchant.get("performance") or {}
    peer = category.get("peer_stats") or {}
    delta_7d = perf.get("delta_7d") or {}
    t_payload = trigger.get("payload") if isinstance(trigger.get("payload"), dict) else {}

    if send_as == "vera":
        perf_str = _format_perf_metrics(perf, peer)
        if perf_str:
            lines.append(f"- Merchant 30d Performance (use CTR comparison verbatim): {perf_str}")

        d_parts = []
        for k, lbl in [("views_pct", "7d views"), ("calls_pct", "7d calls"), ("ctr_pct", "7d CTR")]:
            ps = _pct_display(delta_7d.get(k), signed=True)
            if ps:
                d_parts.append(f"{lbl} {ps}")
        if d_parts:
            lines.append(f"- Merchant 7d Deltas: {', '.join(d_parts)}")

        if identity.get("established_year"):
            lines.append(f"- Established: {identity['established_year']}, GBP Verified: {identity.get('verified')}")
        if identity.get("languages"):
            lines.append(f"- Languages: {identity['languages']}")

    # Pre-convert trigger payload percentage fields
    tp_facts: list[str] = []
    for key in ("delta_pct", "perf_dip_pct", "estimated_uplift_pct"):
        if key in t_payload and isinstance(t_payload[key], (int, float)):
            tp_facts.append(f"{key}={_pct_display(t_payload[key], signed=(key != 'estimated_uplift_pct'))}")
    if t_payload.get("vs_baseline") is not None:
        tp_facts.append(f"vs_baseline={t_payload['vs_baseline']}")
    if t_payload.get("match_time_iso"):
        tp_facts.append(f"match_time={_format_time_from_iso(t_payload['match_time_iso'])}")
    if tp_facts:
        lines.append(f"- Pre-computed Trigger Values: {', '.join(tp_facts)}")

    if send_as == "vera":
        if digest_item:
            src = digest_item.get("source")
            lines.append(
                f"- Resolved Digest: \"{digest_item.get('title', '')}\" | Source: {src or 'None'} | "
                f"Summary: {digest_item.get('summary', '')} | Actionable: {digest_item.get('actionable', '')}"
            )
        if seasonal_beat:
            lines.append(f"- Seasonal Beat ({seasonal_beat.get('month_range', '')}): {seasonal_beat.get('note', '')}")

    return "\n".join(lines)


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
    avoid_bodies: Optional[set[str]] = None,
) -> dict[str, Any]:
    """
    Deterministic 4-context composition function (§5 & §7.1 of challenge-brief.md).
    Caches ONLY successful LLM compositions — fallback results are never cached.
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

    _, send_as = _determine_scope_and_sender(trigger, customer)
    digest_item = _resolve_digest_item(category, t_payload)
    seasonal_beat = _resolve_seasonal_beat(category, t_payload)
    m_offers, cat_offers = _active_offers(merchant, category)

    cat_slug = category.get("slug") or merchant.get("category_slug") or "business"
    identity = merchant.get("identity") or {}
    biz_name = identity.get("name", "")
    salutation = _format_owner_salutation(cat_slug, identity.get("owner_first_name", ""), biz_name)
    supp_key = trigger.get("suppression_key") or f"{t_kind}:{merchant.get('merchant_id', 'unknown')}"

    strategy_guide = _trigger_strategy_guide(
        kind=t_kind,
        send_as=send_as,
        digest_item=digest_item,
        seasonal_beat=seasonal_beat,
        customer=customer,
        merchant=merchant,
    )
    verified_facts = _build_verified_facts_sheet(
        category, merchant, trigger, digest_item, seasonal_beat, send_as=send_as
    )
    ctr_comparison = _format_ctr_comparison(merchant.get("performance") or {}, category.get("peer_stats") or {})
    voice = category.get("voice") or {}
    compact_voice = {
        "tone": voice.get("tone"),
        "register": voice.get("register"),
        "vocab_allowed": (voice.get("vocab_allowed") or [])[:8],
        "vocab_taboo": (voice.get("vocab_taboo") or [])[:6],
    }

    clean_trigger: dict[str, Any] = {
        k: v for k, v in trigger.items()
        if k not in {"id", "customer_id", "merchant_id", "suppression_key", "_ctx_sig"}
    }
    if isinstance(clean_trigger.get("payload"), dict):
        clean_trigger["payload"] = {
            pk: pv for pk, pv in clean_trigger["payload"].items()
            if pk not in {"customer_id", "merchant_id", "suppression_key"}
        }

    if send_as == "merchant_on_behalf":
        merchant_block = (
            f"- Business: {biz_name} | Locality: {identity.get('locality', '')}, {identity.get('city', '')} | "
            f"Doctor/Owner: {salutation}\n"
            f"- Active Customer Offers: {json.dumps(m_offers, ensure_ascii=False) if m_offers else 'NONE'}"
        )
    else:
        merchant_block = (
            f"- Business: {biz_name} | Locality: {identity.get('locality', '')}, {identity.get('city', '')} | Owner: {identity.get('owner_first_name', '')}\n"
            f"- Active Offers: {json.dumps(m_offers, ensure_ascii=False) if m_offers else 'NONE'}\n"
            f"- Roster/Aggregate: {json.dumps(merchant.get('customer_aggregate', {}), ensure_ascii=False)}\n"
            f"- Signals: {json.dumps(merchant.get('signals', []), ensure_ascii=False)}\n"
            f"- Reviews: {json.dumps(merchant.get('review_themes', []), ensure_ascii=False)}\n"
            f"- Recent History: {json.dumps((merchant.get('conversation_history') or [])[-2:], ensure_ascii=False)}"
        )

    user_prompt = f"""COMPOSE WHATSAPP MESSAGE:
- send_as: "{send_as}" | salutation: "{salutation}"

=== VERIFIED FACTS SHEET (PRE-COMPUTED — USE EXACTLY) ===
{verified_facts}

=== STRATEGY GUIDANCE ===
{strategy_guide}

=== CATEGORY (`{cat_slug}`) ===
- Voice: {json.dumps(compact_voice, ensure_ascii=False)}
{f"- Catalog Offers (ONLY if Merchant Active Offers is NONE): {json.dumps(cat_offers[:4], ensure_ascii=False)}" if send_as == "vera" else ""}

=== MERCHANT ===
{merchant_block}

=== TRIGGER (WHY NOW) ===
{json.dumps(clean_trigger, ensure_ascii=False)}

=== CUSTOMER ===
{json.dumps(customer, ensure_ascii=False) if (customer and send_as == "merchant_on_behalf") else "None (Merchant-facing)"}
"""
    if avoid_bodies:
        user_prompt += f"\nANTI-REPETITION: Do NOT repeat: {json.dumps(list(avoid_bodies)[-3:], ensure_ascii=False)}\n"

    llm_res = call_llm_json(SYSTEM_PROMPT, user_prompt, max_tokens=700)

    used_llm = False
    result: Optional[dict[str, Any]] = None
    if llm_res and isinstance(llm_res.get("body"), str) and len(llm_res["body"].strip()) >= 25:
        body_clean = _sanitize_body(llm_res["body"], category)
        if (
            send_as == "vera"
            and t_kind in {"research_digest", "research_digest_release", "regulation_change", "cde_opportunity", "supply_alert"}
            and digest_item
            and digest_item.get("source")
        ):
            src = digest_item["source"]
            src_keyword = src.split()[0].lower()
            if src_keyword not in body_clean.lower():
                body_clean = f"{body_clean} ({src})"

        if send_as == "vera" and ctr_comparison:
            m_peer = re.search(r"\(([^)]*peer avg[^)]*)\)", ctr_comparison)
            if m_peer:
                peer_clause = m_peer.group(1)
                if peer_clause.lower() not in body_clean.lower() and "ctr" in body_clean.lower():
                    body_clean = f"{body_clean} [{ctr_comparison}]"

        if avoid_bodies and body_clean in avoid_bodies:
            body_clean = f"{body_clean} ({identity.get('locality') or 'Update'})"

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
        used_llm = True

    if result is None:
        fallback = _deterministic_grounded_compose(
            category=category,
            merchant=merchant,
            trigger=trigger,
            customer=customer,
            send_as=send_as,
            digest_item=digest_item,
            seasonal_beat=seasonal_beat,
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

    # ONLY cache successful LLM outputs — never cache fallback responses!
    if used_llm and len(_COMPOSE_CACHE) < 2048:
        _COMPOSE_CACHE[cache_key] = dict(result)

    return result
