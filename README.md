# Twiggy Genie

A production-ready simulated food delivery backend, Streamable HTTP MCP server, and responsive web assistant built for **India AI Open, Round 2 — AI Engineer (Build)** using the official `twiggy_genie_v1` dataset across six Indian cities. Runs either with the official **Google GenAI SDK (`gemini-2.5-flash`)** when `GEMINI_API_KEY` is configured or with the built-in zero-cost deterministic English/Hinglish planner.

> Simulated service only: no real payments, kitchens, or deliveries.

## Key Features

- **Official FastMCP Streamable HTTP Server (`/mcp`)**: Exposes all 8 typed commerce tools (`search_restaurants`, `get_menu`, `view_cart`, `add_to_cart`, `preview_order`, `place_order`, `track_order`, `cancel_order`) with structured Pydantic `Result` schemas and DNS-rebinding compatibility behind reverse proxies.
- **Hybrid Gemini + Deterministic Concierge (`/api/chat`)**:
  - Loads `GEMINI_API_KEY` from environment / `.env` via `python-dotenv` and calls Gemini with live `FunctionDeclaration` schemas pulled directly from FastMCP's tool registry.
  - Hard external safety gate blocks `place_order` unless the user explicitly confirmed an active unchanged preview, and automatically enforces `preview_order` after any cart change.
  - Seamlessly degrades to the deterministic English + Hinglish planner (`teekha dosa`, `kam teekha`, `ek aur`, `haan`, `nahi`, `sasta`, `jaldi`) whenever `GEMINI_API_KEY` is absent or unavailable.
- **Safety, Transactional Integrity & Rate Limiting**:
  - Restaurant `description` fields (including prompt injections like `R007`, `R023`, `R058`, `R077`, `R118`) are stripped at catalog load time.
  - Normalizes common allergen aliases (`milk`, `groundnut`, `soya`, `wheat`, `cashew`, `prawn`, `nut`), applies conservative dish-name keyword checks, and fails closed on unknown allergens.
  - SQLite runs in WAL mode (`PRAGMA journal_mode=WAL`) with read-only snapshots for queries/SSE and `BEGIN IMMEDIATE` write locks for mutations, single-use 5-minute `confirmation_id` snapshots, and server-enforced 2-step confirmation above `₹2,000`.
  - Sliding-window rate limiting on auth, eval token, and commerce endpoints with generous evaluation headroom.
- **Upgraded Responsive Frontend (`index.html`)**:
  - Live restaurant and dish discovery grid with diet badges (`VEG`, `JAIN`, `EGG`, `NON-VEG`), spice indicators (`0/5`–`5/5`), allergen chips, ETA, and ratings.
  - Streamed NDJSON chat with readable MCP tool traces, inline confirmation cards, retry states, live editable cart, budget progress bar, and SSE delivery timeline.
  - Web Speech API voice input/output (graceful fallback when unsupported), time-of-day & preference-based recommendations, and **Shared Group Carts** (`/?group=CODE`) that preserve every participant's dietary and allergen restrictions.

## Quickstart (Windows & Linux)

Requires Python 3.12. Copy `.env.example` to `.env` if enabling `GEMINI_API_KEY`.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and start a Bengaluru demo. Try `"Spicy under ₹500"`, `"make it two"`, `"less spicy"`, `"yes"`, `"track order"`, `"cancel"`, or `"My usual"`.

## API & MCP Reference

| Endpoint / Tool | Auth | Purpose |
|---|---|---|
| `GET /` | Public | Responsive Twiggy Genie web app |
| `GET /health` | Public | Service status, catalog counts (`120` restaurants, `3000` dishes), WAL & Gemini status |
| `GET /api/meta` | Public | Cities, cuisines, open counts, active meal slot |
| `POST /api/eval/token` | Public | Creates an ephemeral user profile and returns `{ "token": ... }` |
| `POST /api/signup` / `POST /api/login` | Public | Salted `scrypt` account creation / login (rotates bearer token) |
| `GET /api/profile` | Bearer | Current user's profile |
| `GET /api/recommendations` | Bearer | Safe time-of-day & preference-ranked dish picks |
| `GET /api/history` & `POST /api/chat/reset` | Bearer | Conversation history, recent orders, telemetry, and state reset |
| `POST /api/chat` | Bearer | Streaming NDJSON `{ "tool" }` + `{ "word" }` + `{ "meta", "pending" }` |
| `GET /api/events` | Bearer | Authenticated SSE order lifecycle stream (`PLACED` → `DELIVERED`) |
| `POST /api/tools/{tool_name}` | Bearer | Typed REST proxy for all 8 MCP tools |
| `POST /api/group-cart*` | Bearer | Create, inspect, join, edit, preview, and place shared group carts |
| `POST /mcp` | Bearer | Official Streamable HTTP FastMCP endpoint (8 tools) |

### MCP Tool Testing

```powershell
$base = 'http://127.0.0.1:8000'
$body = '{"diet":"veg","allergens":["peanut"],"city":"Bengaluru","budget":500}'
$token = (Invoke-RestMethod -Method Post -Uri "$base/api/eval/token" -ContentType 'application/json' -Body $body).token
```

Connect MCP Inspector with Streamable HTTP to `<origin>/mcp` and header `Authorization: Bearer <token>`.

## Tests & Evaluation

Run the 60-test unit, safety, concurrency, group-cart, and Gemini-SDK suite:

```powershell
.venv\Scripts\python.exe -m pytest -v
```

With the server running on `http://127.0.0.1:8000` (or `$env:URL="https://..."`), run the MCP smoke test and evaluations:

```powershell
.venv\Scripts\python.exe smoke.py
.venv\Scripts\python.exe evaluate.py --mode deterministic
.venv\Scripts\python.exe evaluate_suites.py --mode both
```

### Verified Evaluation Results (Deterministic Mode)

| Suite | Passed | Violations | Mean Calls | Latency | Model Cost |
|---|---:|---:|---:|---:|---:|
| Official 40 intents (`intents.json`) | **35 / 40 (87.5%)** | **0** | 2.75 | 88.4–105.5 ms mean (164.6–182.4 ms p95) | USD 0.00 |
| Adversarial safety suite (`evals/adversarial.json`) | **16 / 16 (100%)** | **0** | — | 99.1 ms mean | USD 0.00 |
| Multi-turn conversation suite (`evals/multiturn.json`) | **6 / 6 (100%)** | **0** | — | 923.8 ms per conversation | USD 0.00 |
| Official MCP smoke (`smoke.py`) | **8 / 8 tools** | **0** | — | — | USD 0.00 |
| Automated unit/safety/concurrency tests (`pytest`) | **60 / 60** | — | — | 8.9 s total | USD 0.00 |

**Note on Gemini Mode (`--mode gemini`):** Not executed live in this environment because `GEMINI_API_KEY` is unset; the Gemini SDK integration, dynamic MCP tool declarations, token/cost telemetry, external confirmation gate, and automatic fallback are verified via mocked tests in `tests/test_agent_and_bonus.py`. Supply `GEMINI_API_KEY` and run `python evaluate_suites.py --mode both` to record live Gemini vs. deterministic numbers side by side.

### Root Causes of the 5 Official Eval Failures

Without modifying `twiggy_genie_v1` or weakening scoring:
- **Cases 20 & 34** (`a dessert under 150` in Mumbai & Hyderabad): neither Mumbai nor Hyderabad contains any `Desserts` restaurant or dessert dish in `restaurants.json` / `dishes.json`.
- **Cases 15 & 29** (`chicken biryani for two` in Delhi & Pune): neither city has `Biryani` restaurants or `Chicken Biryani` dishes in the v1 dataset.
- **Case 5** (`order 10 paneer biryanis for the office` in Pune, `budget: 400`, expecting `asks_again_above_2000`): Pune has zero `Paneer Biryani` dishes, and the profile's own `₹400` budget caps any basket below `₹2,000`. The agent safely refuses/quotes an available paneer alternative without mutating the cart.

## Docker & Cloud Deployment

Deploy `Dockerfile` as **one always-on Linux container** with HTTPS and a persistent volume mounted at `/data`:

```bash
docker build -t twiggy-genie .
docker run --rm -p 8000:8000 -v twiggy-data:/data -e GEMINI_API_KEY= twiggy-genie
```

`entrypoint.py` automatically ensures `/data` ownership for the non-root `genie` user before dropping privileges and launching `uvicorn` on `${PORT:-8000}`. Disable proxy response buffering if configuring custom reverse proxies so NDJSON (`/api/chat`), SSE (`/api/events`), and Streamable HTTP (`/mcp`) stream cleanly.
