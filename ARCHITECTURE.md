# Architecture and Design Decisions

## Module Overview

- `main.py`: FastAPI HTTP server, Bearer auth & sliding-window rate-limit middleware, REST tool proxy (`/api/tools/{name}`), NDJSON `/api/chat`, SSE `/api/events`, group-cart routes, and FastMCP Streamable HTTP app mounted at `/`.
- `agent.py`: Official `google-genai` structured tool-calling loop with dynamic MCP schema binding, external safety confirmation gate, token/cost telemetry, time-of-day meal slot recommendations, and resilient deterministic English/Hinglish fallback.
- `safety.py`: Canonical allergen alias normalization, fail-closed unknown allergen validation, dish-name hazard cross-checks, straight-line ETA math, group constraint intersection (`merge_group_constraints`), and thread-safe sliding-window rate limiter.
- `storage.py`: SQLite WAL persistence (`PRAGMA journal_mode=WAL`, `synchronous=NORMAL`, `busy_timeout=10000`) separating read-only queries from `BEGIN IMMEDIATE` write transactions.
- `group_cart.py`: Multi-user shared basket state with automatic conflict pruning when stricter dietary/allergen profiles join and two-step high-value checkout.
- `entrypoint.py`: Fixes mounted `/data` volume ownership at runtime as `root` before dropping privileges via `os.setgid`/`os.setuid` to non-root `genie`.
- `index.html`: Zero-build responsive SPA with live discovery cards, editable cart, confirmation banners, MCP trace tags, SSE delivery timeline, Web Speech voice I/O, and group cart dialog.

## Request & Tool Execution Path

1. Every authenticated request resolves the Bearer token SHA-256 digest using a **read-only** SQLite lookup (`db(write=False)`) and binds `uid` via a `ContextVar` (reset in `finally`).
2. Rate limiting evaluates per-IP/per-token sliding windows (`auth`: 40/min, `eval`: 600/min, `api`: 240/min by default) and returns HTTP `429` with `Retry-After`.
3. Remote MCP clients connect to `/mcp` using Streamable HTTP (`FastMCP(..., host="0.0.0.0", stateless_http=True, json_response=True)`). Setting `host="0.0.0.0"` disables localhost-only DNS rebinding rejection so public HTTPS reverse proxies reach `/mcp` cleanly.
4. Chat requests (`/api/chat`) invoke `run_agent()`, which executes tools exclusively through FastMCP (`m.call_tool`) so chat, REST (`/api/tools/*`), and external MCP clients share identical validation and business rules.

## Security Decisions & Invariants

- **All safety enforcement lives outside the LLM:** Even if Gemini emits a premature `place_order` tool call or gets tricked by user text, `agent.py` checks `is_explicit_affirmative(user_text)` and `not cart_mutated_this_turn` before allowing `place_order` execution, and forces `preview_order` whenever the cart changes.
- **Prompt injection defense:** Restaurant `description` fields (5 injection payloads in `twiggy_genie_v1`) are removed at catalog load (`_rest.pop("description", None)`). `Restaurant` and `Dish` Pydantic models omit `description` completely.
- **Allergen & dietary strictness:** Unknown allergens fail closed (`is_dish_safe` returns `False`). Explicit conversational restrictions (`"no peanuts or dairy"`, `"allergic to sesame"`) merge cumulatively into session filters and cannot relax profile restrictions.
- **Transactional replay & double-spend protection:** Previews generate random 256-bit `confirmation_id` tokens bound to `(user_id, cart_snapshot, 5m expiry)`. Mutations invalidate previews. `place_order` executes inside SQLite `BEGIN IMMEDIATE`, clears `pending`, `cart`, `filters`, and `cap` atomically, and enforces a two-step server-stateful challenge above `₹2,000` even if `confirm_high_value=True` is sent on the first attempt.
- **Group cart intersection:** Joining a shared cart computes `strictest_diet` (`jain < veg < eggetarian < nonveg`), unions all member allergens, takes `min(budget)`, and immediately prunes any pre-existing incompatible cart items before updating state.
- **Secrets handling:** Passwords use per-user 16-byte random salts with `hashlib.scrypt` (`n=16384, r=8, p=1`); tokens are stored hashed with SHA-256 and rotated on login. `GEMINI_API_KEY` errors are sanitized so raw keys or exception internals never reach responses or telemetry.

## Key Technical Trade-Offs

- **SQLite WAL vs. external RDBMS:** SQLite WAL on a persistent `/data` volume keeps deployment single-container and zero-ops while supporting concurrent readers (SSE `/api/events`, `/api/profile`, catalog searches) alongside serialized writers (`BEGIN IMMEDIATE`). Trade-off: requires single-instance deployment (`replicas = 1`); horizontal scaling across replicas would require PostgreSQL with row-level locking (`SELECT ... FOR UPDATE`).
- **Gemini `google-genai` + deterministic planner vs. LLM-only:** Running deterministic rules for zero-cost baseline and Gemini for open-ended reasoning yields `0` violations and `< 110 ms` mean local latency without paid API dependency, while allowing live LLM evaluation whenever `GEMINI_API_KEY` is supplied.
- **Estimated token cost model:** When Gemini runs, `agent.py` computes `estimated_cost_usd` from SDK `usage_metadata` token counts using configured Gemini Flash Lite list rates (`$0.10/1M` input, `$0.40/1M` output for `gemini-3.5-flash-lite`).
- **Non-blocking evaluation headroom:** `/api/eval/token` stays unauthenticated with a high default sliding window (`600/min`) to support automated grading scripts while protecting `/api/login` and `/api/signup` (`40/min`).

## Dataset Schema Quirk Observed

`twiggy_genie_v1/README.md` documents `spice_level` as `1..5`, whereas `dishes.json` actually contains **430 dishes at `spice_level: 0`** (including 244 of 325 `Desserts` dishes). `search_restaurants` and `"less spicy"` therefore use `min_spice = 0` so unspiced dishes remain discoverable.

## Deployment Guide

1. **Docker / Railway / Render:** Build from `Dockerfile` at repo root, expose `PORT`, attach a single persistent volume at `/data`, set `DB=/data/twig.db`, keep `replicas=1`, and optionally configure `GEMINI_API_KEY`.
2. **Post-deploy verification:** Check `GET https://<host>/health`, open the UI in a browser, and run:
   ```powershell
   $env:URL = "https://<host>"
   python smoke.py
   python evaluate_suites.py --mode deterministic
   ```
