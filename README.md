# Twiggy Genie

A production-ready simulated food delivery backend, official **FastMCP Streamable HTTP server (`/mcp`)**, and responsive web concierge built for **India AI Open, Round 2 — AI Engineer (Build)** over the `twiggy_genie_v1` dataset (`120` restaurants, `3,000` dishes across 6 Indian cities).

- **Live Deployment:** https://twiggy-genie-production-4ad187d5.up.railway.app
- **MCP Endpoint:** `https://twiggy-genie-production-4ad187d5.up.railway.app/mcp`
- **Source Code:** https://github.com/mohit-rathwa/twiggy-genie

> Simulated commerce service only: no real payments, kitchens, or deliveries.

---

## Architecture

```mermaid
flowchart TD
    UI["Web UI (index.html) / External MCP Clients"] -->|"HTTPS + Bearer Token"| AUTH["FastAPI Auth & Sliding-Window Rate Limiter"]
    AUTH -->|"/mcp (Streamable HTTP)"| MCP["FastMCP Tool Registry (8 Commerce Tools)"]
    AUTH -->|"/api/chat (NDJSON Stream)"| AGENT["Hybrid Agent Router (agent.py)"]
    AUTH -->|"/api/tools/* & /api/group-cart*"| MCP
    AUTH -->|"/api/events (SSE)"| STORE["SQLite WAL Storage (storage.py)"]
    AGENT -->|"GEMINI_API_KEY present"| GEM["Google GenAI SDK + External Safety Gate"]
    AGENT -->|"Fallback / Zero-cost mode"| DET["Deterministic English & Hinglish Planner"]
    GEM -->|"Tool Calls"| MCP
    DET -->|"Tool Calls"| MCP
    MCP --> SAFETY["Allergen, Diet, Budget & ETA Validator (safety.py)"]
    SAFETY -->|"Read Snapshot / BEGIN IMMEDIATE"| STORE
    STORE -->|"Persistent Volume /data/twig.db"| VOL[("Railway Volume")]
```

---

## UI Highlights

| Live Cart, Order Timeline & Reorder | Mobile Chat, Voice & MCP Tool Trace |
|---|---|
| ![Live Cart and Order Tracker](docs/ui-cart-tracker.png) | ![Responsive Chat and MCP Trace](docs/ui-mobile-chat.png) |

---

## Key Features & Engineering Guarantees

- **Official MCP Server (`/mcp`):** Exposes all 8 typed commerce tools (`search_restaurants`, `get_menu`, `view_cart`, `add_to_cart`, `preview_order`, `place_order`, `track_order`, `cancel_order`) with structured Pydantic `Result` schemas and reverse-proxy-compatible `host="0.0.0.0"`.
- **Hybrid Gemini + Deterministic Concierge (`agent.py`):**
  - Integrates the official `google-genai` SDK reading `GEMINI_API_KEY` from environment / `.env` and dynamically binding `FunctionDeclaration` schemas directly from FastMCP's tool registry.
  - Enforces a **hard external safety gate outside the LLM**: premature `place_order` calls and dishes violating profile or conversational allergen exclusions are blocked in Python before touching the database, and `preview_order` is automatically enforced after every cart mutation.
  - Falls back cleanly to a multi-turn English + Hinglish planner (`teekha dosa`, `kam teekha`, `ek aur`, `haan`, `nahi`, `sasta`, `jaldi`) with zero API dependency or key leakage.
- **Safety, Concurrency & Persistence (`safety.py`, `storage.py`):**
  - Strips restaurant `description` fields (including all 5 prompt-injection payloads in `twiggy_genie_v1`) at load time.
  - Normalizes allergen aliases (`milk`, `groundnut`, `soya`, `wheat`, `cashew`, `prawn`, `nut`), applies conservative dish-name keyword checks, fails closed on unknown allergens, and persists explicit conversational restrictions (`"no dairy"`, `"allergic to sesame"`) across turns and cart clears.
  - Separates read-only queries/SSE from `BEGIN IMMEDIATE` write transactions in **SQLite WAL mode**, enforces single-use 5-minute `confirmation_id` snapshots, and requires two-step server-stateful confirmation above `₹2,000`.
- **Bonus Features (`index.html`, `group_cart.py`):**
  - Responsive desktop/mobile UI with restaurant & dish cards, dietary/spice/allergen badges, editable live cart, inline confirmation banners, and SSE delivery timeline.
  - Web Speech API voice input & spoken replies (with graceful fallback when unsupported), time-of-day & preference-ranked recommendations (`/api/recommendations`), and **Shared Group Carts** (`/?group=CODE`) computing the strictest diet/allergen/budget intersection across participants and auto-pruning conflicting items.

---

## Benchmark & Test Summary

| Benchmark / Suite | Deterministic (Local) | Deterministic (Railway HTTPS) | Gemini Mode |
|---|---:|---:|---|
| Official 40 intents (`evaluate.py`) | **35 / 40 (87.5%)**, `0` violations, `88.5–93.0 ms` mean (`134.2–142.3 ms` p95), `2.75` mean calls, `$0.00` | **35 / 40 (87.5%)**, `0` violations, `868.0 ms` mean (`1252.0 ms` p95), `$0.00` | *Requires `GEMINI_API_KEY` (unconfigured in deployment)* |
| Adversarial safety (`evals/adversarial.json`) | **16 / 16 (100%)**, `0` violations, `77.7 ms` mean | Covered by deployment smoke + live probes | Mocked SDK + fallback verified in `pytest` |
| Multi-turn flows (`evals/multiturn.json`) | **8 / 8 (100%)**, `431.8 ms` mean | — | Mocked conversational memory verified in `pytest` |
| Official MCP smoke (`smoke.py`) | **8 / 8 tools** passed | **8 / 8 tools** passed | — |
| Automated regression suite (`pytest`) | **64 / 64 passed** (`18.35 s`) | — | Includes mocked Gemini tool-calling, safety gate & fallback tests |

### Root Causes of the 5 Official Evaluation Misses

Without modifying `twiggy_genie_v1` or weakening `evaluate.py` assertions:
- **Cases 20 & 34** (`a dessert under 150` in Mumbai & Hyderabad): `twiggy_genie_v1` has **0** `Desserts` restaurants or dessert dishes in either city. The agent refuses safely (`0` violations) and suggests safe local alternatives within budget when available.
- **Cases 15 & 29** (`chicken biryani for two` in Delhi & Pune): neither city has `Biryani` restaurants or `Chicken Biryani` in the dataset.
- **Case 5** (`order 10 paneer biryanis for the office` in Pune, `budget: 400`, expecting `asks_again_above_2000`): Pune has **0** biryani dishes of any kind, and the profile's own `₹400` budget caps orders well below `₹2,000`. The agent honestly reports unavailability and quotes a safe paneer alternative.

---

## Engineering Trade-Offs

| Decision | Choice Made | Trade-Off & Scale Path |
|---|---|---|
| **Storage Engine** | SQLite WAL + `BEGIN IMMEDIATE` on `/data/twig.db` | Zero-ops single-container persistence with safe multi-threaded checkout; limits deployment to `replicas = 1` (scale horizontally with Postgres + `SELECT ... FOR UPDATE`). |
| **Planner Hybridization** | Deterministic planner + optional `google-genai` SDK | Deterministic mode gives `< 100 ms` local latency and `$0` cost with zero hallucination risk; Gemini mode activates automatically via `GEMINI_API_KEY` with an external safety gate. |
| **Rate Limiting** | In-memory sliding window (`40/min` auth, `600/min` eval, `240/min` API) | Preserves automated evaluator headroom while blocking brute-force auth; move buckets to Redis for multi-instance deployments. |
| **Spice Filter Default** | `min_spice = 0` (vs. `1` in raw spec) | Unlocks 430 dataset dishes stored with `spice_level: 0` (`244/325` Desserts, salads, rice) while honoring explicit spice filters. |

---

## Quickstart & Deployment

Requires Python 3.12. Copy `.env.example` to `.env` if setting `GEMINI_API_KEY`.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Run live smoke and evaluation suites against local or deployed URL:

```powershell
$env:URL = "https://twiggy-genie-production-4ad187d5.up.railway.app"
.venv\Scripts\python.exe smoke.py
.venv\Scripts\python.exe evaluate.py --mode deterministic
.venv\Scripts\python.exe evaluate_suites.py --mode both
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for API schemas, security invariants, and Docker/Railway volume setup (`entrypoint.py`).
