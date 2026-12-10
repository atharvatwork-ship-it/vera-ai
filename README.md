# Vera AI — magicpin AI Challenge Submission (`Atharv_DTU_2027`)

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![LLM](https://img.shields.io/badge/Groq-openai%2Fgpt--oss--120b-F55036)
![Determinism](https://img.shields.io/badge/Temperature-0.0%20Deterministic-success)
![Tests](https://img.shields.io/badge/Judge%20Simulator%20%26%20Pytest-100%25%20Passing-brightgreen)

**Vera AI** is a deterministic, stateful 4-context WhatsApp growth assistant built for the **magicpin AI Challenge**. It composes hyper-specific, source-cited, and category-voiced outbound nudges for both **local merchants (`send_as: "vera"`)** and **merchant customers (`send_as: "merchant_on_behalf"`)**, while handling multi-turn replies, auto-reply pollution, intent transitions, and out-of-scope curveballs.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    subgraph Judge["magicpin Judge Harness"]
        CTX["POST /v1/context"]
        TICK["POST /v1/tick"]
        REP["POST /v1/reply"]
    end

    subgraph Store["Stateful Persistence (Memory + SQLite WAL)"]
        CS["Versioned Context Store\n(Category · Merchant · Trigger · Customer)"]
        CONV["Conversation & Opt-Out Store\n(Turn History · Anti-Repetition)"]
    end

    subgraph Engine["4-Context Deterministic Composer"]
        RES["Digest & Citation Resolver\n(top_item_id / alert_id -> JIDA, DCI, CDSCO)"]
        STRAT["Trigger-Kind Strategy Dispatch\n(IPL Contrarian · Seasonal Dip · Curious Ask)"]
        LLM["Deterministic LLM (temp=0)\n+ Grounded Fallback Engine"]
        GUARD["Post-LLM Guardrails\n(Zero-URL · Taboo Scrub · Schema Check)"]
    end

    CTX -->|Atomic Upsert / 409 Stale Check| CS
    TICK -->|Urgency-Ranked <=20/tick| RES
    CS --> RES --> STRAT --> LLM --> GUARD --> CONV
    REP -->|Auto-Reply / Action / Redirect / End| CONV
```

---

## 🧠 Technical Approach: The 4-Context Compose Engine

Instead of brittle template filling or hallucination-prone vector search, every message is deterministically grounded via `compose(category, merchant, trigger, customer?)`:

### 1. Four Structured Context Layers
| Layer | Role in Composition | Examples Grounded by Engine |
| :--- | :--- | :--- |
| **01 Category** | Domain register, `vocab_allowed`, `vocab_taboo`, `peer_stats`, `offer_catalog`, and weekly `digest` | `Dr.` clinical peer tone for Dentists; `covers` / `AOV` operator voice for Restaurants; `molecule` / `batch` precision for Pharmacies |
| **02 Merchant** | Business identity, locality, 30d metrics + 7d deltas, active `Service @ ₹Price` offers, `customer_aggregate` | `2,410 views`, `CTR 2.1% vs 3.0% peer avg`, `124 high-risk adult patients`, `Dental Cleaning @ ₹299` |
| **03 Trigger** | Unmistakable **"Why Now"** signal ranked by `urgency` (1–5) + `suppression_key` deduplication | `research_digest`, `ipl_match_today`, `seasonal_perf_dip`, `supply_alert`, `recall_due`, `chronic_refill_due`, `active_planning_intent` |
| **04 Customer** | *(Optional)* Direct outreach relationship, `language_pref`, `preferred_slots`, and opt-in consent restraint | `hi-en mix` conversational Hinglish for Priya; respectful `Namaste ... ji` senior register for Mr. Sharma; skips walk-ins lacking consent |

### 2. Key Differentiators Built for the 50-Point Rubric
- **Automatic Digest & Source Citation Resolution**: Resolves `top_item_id`, `digest_item_id`, and `alert_id` against `CategoryContext.digest` so every research/compliance nudge includes verbatim source citations (*JIDA Oct 2026, p.14*, *DCI circular 2026-11-04*, *CDSCO alert Apr 2026*) and exact trial/batch figures.
- **Operator Judgment (Beyond Templating)**:
  - *Contrarian Saturday IPL Nuance*: Recognizes `is_weeknight: false` from category digest data (`-12%` Saturday dine-in covers vs `+18%` weeknights) and advises pivoting active BOGO offers into home-delivery specials rather than dine-in promos.
  - *Seasonal Dip Anxiety Pre-emption*: Reframes expected April–June gym acquisition lulls (`-25%` to `-35%` metro-wide) toward pausing ad spend and retaining active members.
  - *Zero Re-Qualifying on Planning Intent*: Delivers a structured tiered blueprint immediately when a merchant has already expressed planning intent.
- **Hard Anti-Penalty Guardrails**:
  - **Zero URLs**: Automatically strips accidental `http://` / `https://` / `www.` strings (`-3` Meta rejection penalty protection).
  - **Taboo Scrubber**: Scrubs `CategoryContext.voice.vocab_taboo` terms (`"guaranteed"`, `"miracle"`, `"100% safe"`).
  - **Complete 11-Field `/v1/tick` Schema**: Always emits `conversation_id`, `merchant_id`, `customer_id`, `send_as`, `trigger_id`, `template_name`, `template_params`, `body`, `cta`, `suppression_key`, and `rationale`.

---

## 💬 Stateful Multi-Turn `/v1/reply` Router (Phase 4 Replay Ready)

| Incoming Scenario | Detection Signal | Bot Action & Behavior |
| :--- | :--- | :--- |
| **Auto-Reply Hell** | WhatsApp Business canned text (*"Thank you for contacting..."*, *"team will respond shortly"*, Hindi automated replies, or verbatim repeats) | `action: "end"` on **Turn 1** — zero wasted turns |
| **Intent Transition** | Explicit commitment (*"Ok let's do it. What's next?"*, *"Yes send abstract"*, *"Confirm"*, *"Mujhe judna hai"*) | `action: "send"` — switches immediately to **ACTION execution mode** with a concrete draft (strictly blocks qualifying questions) |
| **Out-of-Scope Curveball** | Unrelated asks (*"Can you help me with my GST filing?"*, loans, legal, hiring) | `action: "send"` — politely declines in 1 line and redirects back to the active growth thread |
| **Hostile / Opt-Out** | *"Stop messaging me"*, *"Spam"*, *"Not interested"*, *"No thanks"* | `action: "end"` — graceful exit + suppresses future triggers for that merchant/customer |
| **Doubt / Deferral** | *"Are you sure?"*, *"Where is this demand?"*, *"Let me think"* | `action: "wait"` (`wait_seconds`) — grounded reassurance without pressure |

---

## 📡 API Specification

| Method | Endpoint | Latency Budget | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/v1/healthz` | `< 50ms` | Liveness check returning `status`, `uptime_seconds`, and `contexts_loaded` counts |
| `GET` | `/v1/metadata` | `< 50ms` | Team identity (`Atharv_DTU_2027`), active model, version, and architectural approach |
| `POST` | `/v1/context` | `< 100ms` | Idempotent versioned storage (`200` store/no-op, `409` `stale_version`, `400` malformed) |
| `POST` | `/v1/tick` | `< 5s` (30s cap) | Urgency-ranked concurrent threadpool composition ($\le 20$ actions/tick) |
| `POST` | `/v1/reply` | `< 3s` (30s cap) | Stateful multi-turn merchant & customer reply handling (`send` / `wait` / `end`) |
| `POST` | `/v1/teardown` | `< 100ms` | Wipes all contexts, suppressions, and conversations post-evaluation (§11 privacy rule) |

---

## 💻 Tech Stack & Repository Layout

- **Framework**: FastAPI + Uvicorn + Pydantic v2
- **LLM Orchestration**: Groq (`openai/gpt-oss-120b` at `temperature=0.0` with failover chain) + multi-provider support (`Gemini`, `OpenAI`, `DeepSeek`, `OpenRouter`, `Anthropic`) + truthful context-grounded fallback
- **Persistence**: Thread-safe In-Memory Cache + SQLite (`WAL` mode)
- **Deployment**: Railway / Render / Docker ready (`railway.json`, `Procfile`, `Dockerfile`, `render.yaml`)

```text
vera-ai/
├── bot.py                     # Official compose() contract + FastAPI ASGI entrypoint
├── conversation_handlers.py   # Official multi-turn ConversationState + respond() contract
├── submission.jsonl           # Pre-generated outputs for the 30 canonical test pairs
├── generate_submission.py     # Deterministic generator for submission.jsonl
├── judge_simulator.py         # Official magicpin 50-point LLM Judge Simulator harness
├── vera/
│   ├── api.py                 # FastAPI endpoints & concurrent tick executor
│   ├── composer.py            # 4-layer prompt composer, digest resolver & guardrails
│   ├── reply_engine.py        # Multi-turn auto-reply, intent-transition & curveball router
│   ├── store.py               # Thread-safe versioned Context & Conversation store (SQLite WAL)
│   └── config.py              # Multi-provider deterministic LLM client
├── dataset/                   # Official 5 categories + merchant/customer/trigger seeds & expander
└── tests/
    └── test_vera_bot.py       # End-to-end API, rubric & replay test suite
```

---

## 🧪 Local Development & Testing

```bash
# 1. Clone & install dependencies
git clone https://github.com/atharvatwork-ship-it/vera-ai.git
cd vera-ai
pip install -r requirements.txt

# 2. Configure environment variables
cp .env.example .env
# Edit .env and set GROQ_API_KEY=<your_key>

# 3. Expand dataset (50 merchants · 200 customers · 100 triggers · 30 canonical test pairs)
python3 dataset/generate_dataset.py --seed-dir dataset --out expanded

# 4. Run unit & replay tests + regenerate submission.jsonl
pytest -v
python3 generate_submission.py

# 5. Start the Vera AI server
uvicorn bot:app --host 0.0.0.0 --port 8080

# 6. Run the official magicpin Judge Simulator (in another terminal)
python3 judge_simulator.py
```

---

## 📊 Rubric Alignment & Tradeoffs

- **Specificity & Citations**: Provenance resolver guarantees exact metrics, service-at-price (`₹`) offers, and journal/regulatory citations instead of generic `% off` copy.
- **Latency vs. Depth Tradeoff**: We chose structured 4-layer deterministic context injection + `ThreadPoolExecutor` concurrency over multi-hop agent loops so 20-action ticks consistently resolve in seconds well within the 30s judge timeout.
- **Additional Context That Would Help Most**: Historical per-offer conversion rates and live merchant appointment/staff capacity calendars would enable exact revenue-lift projections and real-time slot locking.
