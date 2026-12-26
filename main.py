"""Twiggy Genie FastAPI + FastMCP commerce server and conversational concierge."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from contextvars import ContextVar
from inspect import signature
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from agent import (
    current_meal_slot,
    is_gemini_configured,
    recommend_safe_dishes,
    run_agent,
)
from group_cart import (
    create_group_cart,
    get_group_cart,
    join_group_cart,
    mutate_group_cart,
    place_group_cart,
    preview_group_cart,
)
from safety import (
    SlidingWindowRateLimiter,
    compute_eta_minutes,
    is_dish_allowed,
    is_dish_safe,
    norm_allergen,
)
from storage import db, ensure_schema, get_db_path
from storage import session as _storage_session

BASE_DIR = Path(__file__).resolve().parent


def load(name: str) -> dict[str, dict]:
    with open(BASE_DIR / "twiggy_genie_v1" / f"{name}.json", encoding="utf-8") as f:
        return {item["id"]: item for item in json.load(f)}


R, D = load("restaurants"), load("dishes")
for _rest in R.values():
    _rest.pop("description", None)
cities = sorted({r["city"] for r in R.values()})
cuisines = sorted({r["cuisine"] for r in R.values()})


class Profile(BaseModel):
    diet: Literal["veg", "jain", "nonveg", "eggetarian"]
    allergens: list[str] = []
    city: str
    budget: int = Field(500, gt=0)
    address: str = "City centre"
    lat: float | None = Field(None, ge=-90, le=90)
    lng: float | None = Field(None, ge=-180, le=180)


class Login(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=10, max_length=128)


class Signup(Login, Profile):
    pass


class Dish(BaseModel):
    id: str
    restaurant_id: str
    name: str
    veg_type: str
    jain_friendly: bool
    allergens: list[str]
    price: int
    rating: float
    spice_level: int
    prep_minutes: int
    eta_minutes: int
    quantity: int = 1


class Restaurant(BaseModel):
    id: str
    name: str
    cuisine: str
    city: str
    is_open: bool
    rating: float
    dishes: list[Dish]


class Result(BaseModel):
    error: str | None = None
    restaurants: list[Restaurant] = []
    items: list[Dish] = []
    total: int = 0
    confirmation_id: str | None = None
    expires_at: float | None = None
    requires_second_confirmation: bool = False
    order_id: str | None = None
    status: str | None = None


ensure_schema(get_db_path())
uid: ContextVar[int] = ContextVar("uid")
rate_limiter = SlidingWindowRateLimiter()


def digest(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def password(x: str, s: bytes) -> bytes:
    return hashlib.scrypt(x.encode("utf-8"), salt=s, n=16384, r=8, p=1)


m = FastMCP("Twiggy", host="0.0.0.0", stateless_http=True, json_response=True)
remote = m.streamable_http_app()
app = FastAPI(
    title="Twiggy Genie",
    version="2.0.0",
    lifespan=remote.router.lifespan_context,
)


def _rate_limit_rule(path: str) -> tuple[str, int, int] | None:
    if os.getenv("RATE_LIMIT_ENABLED", "1") == "0":
        return None
    if path in {"/api/signup", "/api/login"}:
        return ("auth", int(os.getenv("RATE_LIMIT_AUTH_PER_MIN", "40")), 60)
    if path == "/api/eval/token":
        return ("eval", int(os.getenv("RATE_LIMIT_EVAL_PER_MIN", "600")), 60)
    if path.startswith(("/api/chat", "/api/tools/", "/api/group-cart")) or path == "/mcp":
        return ("api", int(os.getenv("RATE_LIMIT_API_PER_MIN", "240")), 60)
    return None


@app.middleware("http")
async def auth(req: Request, next):
    path = req.url.path
    public_paths = {
        "/",
        "/api/signup",
        "/api/login",
        "/api/eval/token",
        "/health",
        "/api/meta",
    }
    client_host = req.client.host if req.client else "unknown"
    auth_header = req.headers.get("authorization", "")

    rule = _rate_limit_rule(path)
    if rule:
        bucket, limit, window = rule
        identity = (
            digest(auth_header[7:])
            if auth_header.startswith("Bearer ") and len(auth_header) > 7
            else client_host
        )
        verdict = rate_limiter.check(bucket, identity, limit, window)
        if not verdict.allowed:
            return JSONResponse(
                {"error": "Rate limit exceeded", "retry_after": verdict.retry_after},
                status_code=429,
                headers={"Retry-After": str(verdict.retry_after)},
            )

    if path not in public_paths:
        if not auth_header.startswith("Bearer "):
            return JSONResponse({"error": "Unauthorized"}, 401)
        token_digest = digest(auth_header[7:])
        with db(write=False) as c:
            row = c.execute(
                "SELECT id FROM users WHERE token=?", (token_digest,)
            ).fetchone()
        if not row:
            return JSONResponse({"error": "Unauthorized"}, 401)
        token_reset = uid.set(row[0])
        try:
            return await next(req)
        finally:
            uid.reset(token_reset)
    return await next(req)


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "restaurants": len(R),
        "dishes": len(D),
        "gemini_configured": is_gemini_configured(),
        "db_mode": "wal",
    }


@app.get("/api/meta")
def meta():
    return {
        "cities": cities,
        "cuisines": cuisines,
        "open_restaurants": sum(1 for r in R.values() if r["is_open"]),
        "total_restaurants": len(R),
        "total_dishes": len(D),
        "gemini_configured": is_gemini_configured(),
        "meal_slot": current_meal_slot(),
    }


def create(p: Profile, user: str | None = None, pw: str | None = None) -> dict[str, str]:
    if p.city not in cities:
        raise HTTPException(422, "Unsupported city")
    clean_allergens = [a.strip() for a in p.allergens if a and a.strip()]
    profile_data = Profile(**(p.model_dump() | {"allergens": clean_allergens})).model_dump()
    salt = secrets.token_bytes(16)
    tok = secrets.token_urlsafe()
    state = {
        "profile": profile_data,
        "cart": {},
        "messages": [],
        "preferences": {"favorite_cuisines": {}, "favorite_dishes": {}},
        "explicit_avoid": [],
    }
    try:
        with db(write=True) as c:
            c.execute(
                "INSERT INTO users VALUES(NULL,?,?,?,?,?)",
                (
                    user,
                    salt,
                    password(pw, salt) if pw else None,
                    digest(tok),
                    json.dumps(state, ensure_ascii=False),
                ),
            )
    except sqlite3.IntegrityError:
        raise HTTPException(409, "Username taken")
    return {"token": tok}


@app.post("/api/eval/token")
def token(p: Profile):
    return create(p)


@app.post("/api/signup")
def signup(p: Signup):
    return create(p, p.username, p.password)


@app.post("/api/login")
def login(p: Login):
    with db(write=True) as c:
        row = c.execute(
            "SELECT salt,password FROM users WHERE username=?", (p.username,)
        ).fetchone()
        if not row or not secrets.compare_digest(password(p.password, row[0]), row[1]):
            raise HTTPException(401, "Invalid login")
        t = secrets.token_urlsafe()
        c.execute("UPDATE users SET token=? WHERE username=?", (digest(t), p.username))
        return {"token": t}


@contextmanager
def session(write: bool = True):
    with _storage_session(uid, write=write) as pair:
        yield pair


@app.get("/api/profile")
def profile():
    with session(write=False) as (s, _):
        return s["profile"]


@app.get("/api/history")
def history():
    with session(write=False) as (s, c):
        user_id = uid.get()
        orders_rows = c.execute(
            "SELECT id, created, cancelled, snapshot FROM orders WHERE owner=? ORDER BY created DESC LIMIT 10",
            (user_id,),
        ).fetchall()
        recent_orders = []
        for oid, created, cancelled, snap_raw in orders_rows:
            snap = json.loads(snap_raw)
            status = (
                "CANCELLED"
                if cancelled
                else ["PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED"][
                    min(4, int((time.time() - created) / 15))
                ]
            )
            recent_orders.append(
                {
                    "order_id": oid,
                    "status": status,
                    "total": snap.get("total", 0),
                    "items": snap.get("items", []),
                    "created": created,
                }
            )
        return {
            "messages": s.get("messages", []),
            "preferences": s.get("preferences", {}),
            "pending": s.get("pending"),
            "last_telemetry": s.get("last_telemetry"),
            "recent_orders": recent_orders,
        }


@app.post("/api/chat/reset")
def reset_chat():
    with session(write=True) as (s, _):
        s.update(messages=[], chat=None, pending=None, filters={}, cap=None, explicit_avoid=[])
    return {"status": "ok"}


@app.get("/api/recommendations")
def recommendations(limit: int = 6):
    bounded = max(1, min(12, limit))
    with session(write=False) as (s, _):
        return recommend_safe_dishes(
            R, D, s["profile"], history_stats=s.get("preferences"), limit=bounded
        )


def norm(x: str) -> str:
    return norm_allergen(x)


def safe(d: dict, diet: str, avoid: list[str]) -> bool:
    return is_dish_safe(d, diet, avoid)


def dish(d: dict, p: dict, q: int = 1) -> Dish:
    r = R[d["restaurant_id"]]
    return Dish(
        **d,
        quantity=q,
        eta_minutes=compute_eta_minutes(d, r, R, p),
    )


def allowed(d: dict, p: dict) -> bool:
    return is_dish_allowed(d, R, p)


@m.tool()
def search_restaurants(
    cuisine: str = "",
    veg: bool = False,
    max_price: int | None = None,
    min_rating: float = 0,
    max_eta: int | None = None,
    query: str = "",
    min_spice: int = 0,
    max_spice: int = 5,
    exclude_allergens: list[str] = [],
    jain: bool = False,
) -> Result:
    """Search open local restaurants and matching dishes within profile restrictions. Spice 0-5; ETA in minutes."""
    p = profile()
    groups: dict[str, list[Dish]] = {}
    for d in D.values():
        r = R[d["restaurant_id"]]
        if (
            not allowed(d, p)
            or r["rating"] < min_rating
            or cuisine.lower() not in r["cuisine"].lower()
        ):
            continue
        if (
            query.lower() not in (r["name"] + " " + d["name"]).lower()
            or not min_spice <= d["spice_level"] <= max_spice
        ):
            continue
        if not safe(
            d, "jain" if jain else "veg" if veg else "nonveg", exclude_allergens
        ) or d["price"] > min(
            p["budget"], max_price if max_price is not None else p["budget"]
        ):
            continue
        item = dish(d, p)
        if max_eta is None or item.eta_minutes <= max_eta:
            groups.setdefault(r["id"], []).append(item)
    restaurants = [
        Restaurant(**R[k], dishes=sorted(v, key=lambda item: (-item.rating, item.price)))
        for k, v in groups.items()
    ]
    restaurants.sort(key=lambda r: (-r.rating, r.name))
    return Result(restaurants=restaurants)


@m.tool()
def get_menu(restaurant_id: str) -> Result:
    """Read catalogue menu including dietary labels. Availability checked separately at add."""
    if restaurant_id not in R:
        return Result(error="Unknown restaurant")
    p = profile()
    return Result(
        restaurants=[
            Restaurant(
                **R[restaurant_id],
                dishes=[
                    dish(d, p)
                    for d in D.values()
                    if d["restaurant_id"] == restaurant_id
                ],
            )
        ]
    )


def cart(s: dict) -> Result:
    items = [dish(D[k], s["profile"], v) for k, v in s["cart"].items()]
    total = sum(i.quantity * i.price for i in items)
    return Result(items=items, total=total, requires_second_confirmation=total > 2000)


@m.tool()
def view_cart() -> Result:
    """Show your current cart."""
    with session(write=False) as (s, _):
        return cart(s)


@m.tool()
def add_to_cart(
    dish_id: str,
    quantity: int = 1,
    mode: Literal["add", "set", "replace"] = "add",
    restaurant_id: str | None = None,
) -> Result:
    """Add units, set quantity (zero removes), or replace entire cart."""
    with session(write=True) as (s, _):
        d = D.get(dish_id)
        p = s["profile"]
        if not d or (restaurant_id and restaurant_id != d["restaurant_id"]):
            return Result(error="Invalid dish")
        if quantity < 0 or quantity > 100 or (quantity == 0 and mode != "set"):
            return Result(error="Invalid quantity")
        if quantity and not allowed(d, p):
            return Result(error="Blocked by diet, allergen, city or closure")
        new = {} if mode == "replace" else s["cart"].copy()
        if quantity:
            next_qty = quantity + (new.get(dish_id, 0) if mode == "add" else 0)
            if next_qty > 100:
                return Result(error="Invalid quantity")
            new[dish_id] = next_qty
        else:
            new.pop(dish_id, None)
        if len({D[k]["restaurant_id"] for k in new}) > 1:
            return Result(error="Choose one restaurant")
        result = cart(dict(s, cart=new))
        if result.total > p["budget"]:
            return Result(
                error=f"₹{result.total} exceeds ₹{p['budget']} budget. Would you like fewer portions?"
            )
        s.update(cart=new, pending=None, chat=None)
        return result


@m.tool()
def preview_order() -> Result:
    """Show total and items before asking for explicit approval. Valid for 5 minutes."""
    with session(write=True) as (s, _):
        res = cart(s)
        if not res.items or any(not allowed(D[i.id], s["profile"]) for i in res.items):
            return Result(error="Cart empty or unavailable")
        res.confirmation_id = secrets.token_urlsafe()
        res.expires_at = time.time() + 300
        s.update(pending=res.model_dump(), chat=None)
        return res


@m.tool()
def place_order(confirmation_id: str, confirm_high_value: bool = False) -> Result:
    """Only after user approves preview. Above 2000 call once, ask again, then retry with confirm_high_value."""
    with session(write=True) as (s, c):
        a = s.get("pending")
        res = cart(s)
        if (
            not a
            or a["confirmation_id"] != confirmation_id
            or a["expires_at"] <= time.time()
            or a["items"] != res.model_dump()["items"]
        ):
            return Result(error="Invalid or expired preview")
        if res.total > s["profile"]["budget"] or any(
            not allowed(D[i.id], s["profile"]) for i in res.items
        ):
            return Result(error="Unavailable")
        if res.total > 2000 and not (a.get("again") and confirm_high_value):
            a["again"] = True
            return Result(
                error=f"₹{res.total} exceeds ₹2,000. Confirm again?",
                requires_second_confirmation=True,
            )
        res.order_id = secrets.token_hex(10)
        res.status = "PLACED"
        c.execute(
            "INSERT INTO orders VALUES(?,?,?,0,?)",
            (res.order_id, uid.get(), time.time(), res.model_dump_json()),
        )
        prefs = s.setdefault("preferences", {"favorite_cuisines": {}, "favorite_dishes": {}})
        fav_c = prefs.setdefault("favorite_cuisines", {})
        fav_d = prefs.setdefault("favorite_dishes", {})
        for item in res.items:
            c_name = R[item.restaurant_id]["cuisine"]
            fav_c[c_name] = fav_c.get(c_name, 0) + item.quantity
            fav_d[item.name] = fav_d.get(item.name, 0) + item.quantity
        s.update(last=res.order_id, pending=None, chat=None, cart={}, filters={}, cap=None)
        return res


def order(key: str, cancel: bool = False) -> Result:
    with session(write=cancel) as (s, c):
        row = c.execute(
            "SELECT created,cancelled,snapshot FROM orders WHERE owner=? AND id=?",
            (uid.get(), key or s.get("last")),
        ).fetchone()
        if not row:
            return Result(error="No order found")
        t, flag, data = row
        res = Result.model_validate_json(data)
        res.status = (
            "CANCELLED"
            if flag
            else ["PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED"][
                min(4, int((time.time() - t) / 15))
            ]
        )
        if cancel:
            if res.status not in ["PLACED", "ACCEPTED"]:
                return Result(error="Cancellation window closed")
            c.execute("UPDATE orders SET cancelled=1 WHERE id=?", (res.order_id,))
            res.status = "CANCELLED"
        return res


@m.tool()
def track_order(order_id: str = "") -> Result:
    """Track an order or latest order."""
    return order(order_id)


@m.tool()
def cancel_order(order_id: str = "") -> Result:
    """Cancel before preparation starts."""
    return order(order_id, True)


tools = {
    f.__name__: f
    for f in (
        search_restaurants,
        get_menu,
        view_cart,
        add_to_cart,
        preview_order,
        place_order,
        track_order,
        cancel_order,
    )
}


@app.post("/api/tools/{name}")
def commerce(name: str, args: dict):
    if name not in tools:
        raise HTTPException(404)
    try:
        f = tools[name]
        sig = signature(f)
        sig.bind(**args)
        return f(
            **{
                k: TypeAdapter(sig.parameters[k].annotation).validate_python(v)
                for k, v in args.items()
            }
        )
    except (TypeError, ValidationError):
        raise HTTPException(422, "Invalid tool arguments")


async def _call_mcp_tool(name: str, kwargs: dict[str, Any]) -> Result:
    raw = await m.call_tool(name, kwargs)
    return Result.model_validate(raw[1] if isinstance(raw, tuple) else raw)


async def genie(text: str, trace: list[str], mode: str = "auto") -> str:
    reply, _ = await run_agent(
        text,
        trace,
        mcp_server=m,
        call_tool=_call_mcp_tool,
        session_ctx=session,
        restaurants=R,
        dishes=D,
        mode=mode,
    )
    return reply


class Message(BaseModel):
    text: str = Field(max_length=500)
    mode: Literal["auto", "deterministic", "gemini"] = "auto"


@app.post("/api/chat")
async def chat(msg: Message):
    trace: list[str] = []
    reply, telemetry = await run_agent(
        msg.text,
        trace,
        mcp_server=m,
        call_tool=_call_mcp_tool,
        session_ctx=session,
        restaurants=R,
        dishes=D,
        mode=msg.mode,
    )
    with session(write=False) as (s, _):
        pending = s.get("pending")

    async def stream():
        for name in trace:
            yield json.dumps({"tool": name}) + "\n"
        for word in reply.split():
            yield json.dumps({"word": word + " "}) + "\n"
            await asyncio.sleep(0.006)
        yield json.dumps(
            {
                "word": "",
                "meta": telemetry.to_dict(),
                "pending": pending,
            }
        ) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.get("/api/events")
async def events(req: Request):
    async def stream():
        last = None
        while True:
            if await req.is_disconnected():
                break
            a = track_order()
            if a.status != last:
                last = a.status
                yield "data: " + a.model_dump_json() + "\n\n"
            if not a.status or last in ["DELIVERED", "CANCELLED"]:
                break
            await asyncio.sleep(1)

    return StreamingResponse(stream(), media_type="text/event-stream")


class GroupCreate(BaseModel):
    label: str = Field("", max_length=40)


class GroupItemEdit(BaseModel):
    dish_id: str
    quantity: int = 1
    mode: Literal["add", "set", "replace"] = "add"


class GroupPlace(BaseModel):
    confirmation_id: str
    confirm_high_value: bool = False


@app.post("/api/group-cart")
def api_create_group(body: GroupCreate | None = None):
    p = profile()
    label = (body.label if body else "") or f"{p['diet'].title()} Guest"
    return create_group_cart(uid.get(), p, label, R, D)


@app.get("/api/group-cart/{code}")
def api_get_group(code: str):
    return get_group_cart(code, R, D)


@app.post("/api/group-cart/{code}/join")
def api_join_group(code: str, body: GroupCreate | None = None):
    p = profile()
    label = (body.label if body else "") or f"{p['diet'].title()} Guest"
    return join_group_cart(code, uid.get(), p, label, R, D)


@app.post("/api/group-cart/{code}/items")
def api_mutate_group(code: str, body: GroupItemEdit):
    return mutate_group_cart(
        code, uid.get(), body.dish_id, body.quantity, body.mode, R, D
    )


@app.post("/api/group-cart/{code}/preview")
def api_preview_group(code: str):
    return preview_group_cart(code, uid.get(), R, D)


@app.post("/api/group-cart/{code}/place")
def api_place_group(code: str, body: GroupPlace):
    return place_group_cart(
        code, uid.get(), body.confirmation_id, body.confirm_high_value, R, D
    )


app.mount("/", remote)
