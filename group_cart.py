"""Shared group cart workflows preserving every participant's dietary and allergen rules."""

from __future__ import annotations

import json
import secrets
import time
from typing import Literal

from fastapi import HTTPException

from safety import compute_eta_minutes, is_dish_allowed, merge_group_constraints
from storage import db


def _member_entry(user_id: int, profile: dict, label: str = "") -> dict:
    return {
        "user_id": user_id,
        "label": label or f"Guest {user_id}",
        "city": profile["city"],
        "diet": profile["diet"],
        "allergens": list(profile.get("allergens", [])),
        "budget": int(profile["budget"]),
        "lat": profile.get("lat"),
        "lng": profile.get("lng"),
    }


def _snapshot(
    code: str,
    owner: int,
    members: list[dict],
    items_map: dict[str, int],
    pending: dict | None,
    restaurants: dict[str, dict],
    dishes: dict[str, dict],
    removed_conflicts: list[str] | None = None,
) -> dict:
    constraints = merge_group_constraints(members)
    owner_profile = next((m for m in members if m["user_id"] == owner), members[0])
    items = []
    total = 0
    for dish_id, qty in items_map.items():
        d = dishes[dish_id]
        r = restaurants[d["restaurant_id"]]
        eta = compute_eta_minutes(d, r, restaurants, owner_profile)
        total += d["price"] * qty
        items.append(
            {
                **d,
                "quantity": qty,
                "eta_minutes": eta,
                "restaurant_name": r["name"],
            }
        )
    return {
        "code": code,
        "owner": owner,
        "share_url": f"/?group={code}",
        "members": [
            {
                "user_id": m["user_id"],
                "label": m["label"],
                "diet": m["diet"],
                "allergens": m["allergens"],
                "budget": m["budget"],
            }
            for m in members
        ],
        "effective_constraints": constraints,
        "items": items,
        "total": total,
        "requires_second_confirmation": total > 2000,
        "confirmation_id": pending.get("confirmation_id") if pending else None,
        "removed_conflicts": removed_conflicts or [],
    }


def create_group_cart(
    user_id: int,
    profile: dict,
    label: str,
    restaurants: dict[str, dict],
    dishes: dict[str, dict],
) -> dict:
    """Create a shared group cart anchored to the creator's city and rules."""
    code = secrets.token_urlsafe(6).replace("-", "").replace("_", "")[:8].upper()
    now = time.time()
    members = [_member_entry(user_id, profile, label)]
    with db(write=True) as conn:
        conn.execute(
            "INSERT INTO group_carts(code, owner, city, budget, members, items, pending, created, updated) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (
                code,
                user_id,
                profile["city"],
                int(profile["budget"]),
                json.dumps(members),
                json.dumps({}),
                None,
                now,
                now,
            ),
        )
    return _snapshot(code, user_id, members, {}, None, restaurants, dishes)


def get_group_cart(code: str, restaurants: dict[str, dict], dishes: dict[str, dict]) -> dict:
    """Fetch shared group cart state with merged effective constraints."""
    with db(write=False) as conn:
        row = conn.execute(
            "SELECT owner, members, items, pending FROM group_carts WHERE code=?",
            (code.upper(),),
        ).fetchone()
    if not row:
        raise HTTPException(404, "Group cart not found")
    owner, members_raw, items_raw, pending_raw = row
    return _snapshot(
        code.upper(),
        owner,
        json.loads(members_raw),
        json.loads(items_raw),
        json.loads(pending_raw) if pending_raw else None,
        restaurants,
        dishes,
    )


def join_group_cart(
    code: str,
    user_id: int,
    profile: dict,
    label: str,
    restaurants: dict[str, dict],
    dishes: dict[str, dict],
) -> dict:
    """Join a group cart, enforcing the creator's city and pruning incompatible dishes."""
    norm_code = code.upper()
    with db(write=True) as conn:
        row = conn.execute(
            "SELECT owner, city, members, items FROM group_carts WHERE code=?",
            (norm_code,),
        ).fetchone()
        if not row:
            raise HTTPException(404, "Group cart not found")
        owner, city, members_raw, items_raw = row
        if profile["city"] != city:
            raise HTTPException(
                422, f"Group cart is in {city}; switch your profile city to join."
            )
        members: list[dict] = json.loads(members_raw)
        items_map: dict[str, int] = json.loads(items_raw)
        updated_entry = _member_entry(user_id, profile, label)
        members = [m for m in members if m["user_id"] != user_id] + [updated_entry]

        # Remove any existing dishes incompatible with the newly tightened constraints.
        kept: dict[str, int] = {}
        removed: list[str] = []
        for dish_id, qty in items_map.items():
            d = dishes[dish_id]
            if all(is_dish_allowed(d, restaurants, m) for m in members):
                kept[dish_id] = qty
            else:
                removed.append(d["name"])
        budget_cap = min(int(m["budget"]) for m in members)
        while kept and sum(dishes[k]["price"] * q for k, q in kept.items()) > budget_cap:
            drop_id = next(reversed(kept))
            removed.append(dishes[drop_id]["name"])
            kept.pop(drop_id)

        conn.execute(
            "UPDATE group_carts SET budget=?, members=?, items=?, pending=NULL, updated=? WHERE code=?",
            (budget_cap, json.dumps(members), json.dumps(kept), time.time(), norm_code),
        )
    return _snapshot(
        norm_code, owner, members, kept, None, restaurants, dishes, removed_conflicts=removed
    )


def mutate_group_cart(
    code: str,
    user_id: int,
    dish_id: str,
    quantity: int,
    mode: Literal["add", "set", "replace"],
    restaurants: dict[str, dict],
    dishes: dict[str, dict],
) -> dict:
    """Add, set, or remove a dish in a group cart after checking ALL members' restrictions."""
    norm_code = code.upper()
    if dish_id not in dishes:
        raise HTTPException(422, "Invalid dish")
    if quantity < 0 or quantity > 100 or (quantity == 0 and mode != "set"):
        raise HTTPException(422, "Invalid quantity")

    with db(write=True) as conn:
        row = conn.execute(
            "SELECT owner, members, items FROM group_carts WHERE code=?",
            (norm_code,),
        ).fetchone()
        if not row:
            raise HTTPException(404, "Group cart not found")
        owner, members_raw, items_raw = row
        members: list[dict] = json.loads(members_raw)
        if not any(m["user_id"] == user_id for m in members):
            raise HTTPException(403, "Join the group cart before editing items")

        d = dishes[dish_id]
        if quantity:
            blocked = [m["label"] for m in members if not is_dish_allowed(d, restaurants, m)]
            if blocked:
                raise HTTPException(
                    422,
                    f"{d['name']} violates restrictions for {', '.join(blocked)}",
                )

        items_map: dict[str, int] = {} if mode == "replace" else json.loads(items_raw)
        if quantity:
            next_qty = quantity + (items_map.get(dish_id, 0) if mode == "add" else 0)
            if next_qty > 100:
                raise HTTPException(422, "Quantity limit exceeded (max 100)")
            items_map[dish_id] = next_qty
        else:
            items_map.pop(dish_id, None)

        if len({dishes[k]["restaurant_id"] for k in items_map}) > 1:
            raise HTTPException(422, "Choose one restaurant per group cart")

        budget_cap = min(int(m["budget"]) for m in members)
        total = sum(dishes[k]["price"] * q for k, q in items_map.items())
        if total > budget_cap:
            raise HTTPException(
                422, f"₹{total} exceeds group budget cap of ₹{budget_cap}"
            )

        conn.execute(
            "UPDATE group_carts SET items=?, pending=NULL, updated=? WHERE code=?",
            (json.dumps(items_map), time.time(), norm_code),
        )
    return _snapshot(norm_code, owner, members, items_map, None, restaurants, dishes)


def preview_group_cart(
    code: str,
    user_id: int,
    restaurants: dict[str, dict],
    dishes: dict[str, dict],
) -> dict:
    """Create a 5-minute snapshot confirmation ID for a shared group cart."""
    norm_code = code.upper()
    with db(write=True) as conn:
        row = conn.execute(
            "SELECT owner, members, items FROM group_carts WHERE code=?",
            (norm_code,),
        ).fetchone()
        if not row:
            raise HTTPException(404, "Group cart not found")
        owner, members_raw, items_raw = row
        members: list[dict] = json.loads(members_raw)
        if not any(m["user_id"] == user_id for m in members):
            raise HTTPException(403, "Join the group cart before previewing")
        items_map: dict[str, int] = json.loads(items_raw)
        if not items_map:
            raise HTTPException(422, "Group cart is empty")
        for dish_id in items_map:
            if not all(is_dish_allowed(dishes[dish_id], restaurants, m) for m in members):
                raise HTTPException(422, "Cart contains restricted or closed dishes")

        pending = {
            "confirmation_id": secrets.token_urlsafe(),
            "expires_at": time.time() + 300,
            "items": items_map,
            "again": False,
        }
        conn.execute(
            "UPDATE group_carts SET pending=?, updated=? WHERE code=?",
            (json.dumps(pending), time.time(), norm_code),
        )
    snap = _snapshot(norm_code, owner, members, items_map, pending, restaurants, dishes)
    snap["expires_at"] = pending["expires_at"]
    return snap


def place_group_cart(
    code: str,
    user_id: int,
    confirmation_id: str,
    confirm_high_value: bool,
    restaurants: dict[str, dict],
    dishes: dict[str, dict],
) -> dict:
    """Atomically validate and place a shared group order with replay and high-value checks."""
    norm_code = code.upper()
    with db(write=True) as conn:
        row = conn.execute(
            "SELECT owner, members, items, pending FROM group_carts WHERE code=?",
            (norm_code,),
        ).fetchone()
        if not row:
            raise HTTPException(404, "Group cart not found")
        owner, members_raw, items_raw, pending_raw = row
        members: list[dict] = json.loads(members_raw)
        if not any(m["user_id"] == user_id for m in members):
            raise HTTPException(403, "Join the group cart before ordering")
        items_map: dict[str, int] = json.loads(items_raw)
        pending = json.loads(pending_raw) if pending_raw else None
        if (
            not pending
            or pending.get("confirmation_id") != confirmation_id
            or pending.get("expires_at", 0) <= time.time()
            or pending.get("items") != items_map
            or not items_map
        ):
            raise HTTPException(422, "Invalid or expired group preview")

        budget_cap = min(int(m["budget"]) for m in members)
        total = sum(dishes[k]["price"] * q for k, q in items_map.items())
        if total > budget_cap or any(
            not all(is_dish_allowed(dishes[k], restaurants, m) for m in members)
            for k in items_map
        ):
            raise HTTPException(422, "Group cart violates updated constraints or closure")

        if total > 2000 and not (pending.get("again") and confirm_high_value):
            pending["again"] = True
            conn.execute(
                "UPDATE group_carts SET pending=?, updated=? WHERE code=?",
                (json.dumps(pending), time.time(), norm_code),
            )
            return {
                "error": f"₹{total} exceeds ₹2,000. Confirm again?",
                "requires_second_confirmation": True,
                "total": total,
            }

        snap = _snapshot(norm_code, owner, members, items_map, pending, restaurants, dishes)
        order_id = secrets.token_hex(10)
        order_payload = {
            "error": None,
            "restaurants": [],
            "items": snap["items"],
            "total": total,
            "confirmation_id": confirmation_id,
            "expires_at": pending["expires_at"],
            "requires_second_confirmation": total > 2000,
            "order_id": order_id,
            "status": "PLACED",
        }
        now = time.time()
        conn.execute(
            "INSERT INTO orders VALUES(?,?,?,?,?)",
            (order_id, user_id, now, 0, json.dumps(order_payload, ensure_ascii=False)),
        )
        conn.execute(
            "UPDATE group_carts SET items='{}', pending=NULL, updated=? WHERE code=?",
            (now, norm_code),
        )
        return {"order_id": order_id, "status": "PLACED", "total": total, "items": snap["items"]}
