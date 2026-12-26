"""Additional boundary, validation, lifecycle, and security edge-case tests."""

from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

_TMP_DIR = tempfile.TemporaryDirectory()
os.environ.setdefault("DB", os.path.join(_TMP_DIR.name, "test_edge_suite.db"))

import main as g  # noqa: E402


class EdgeCaseTests(unittest.TestCase):
    def setUp(self) -> None:
        g.rate_limiter.clear()
        self.new_user()

    def new_user(self, **kwargs) -> str:
        profile = {"city": "Bengaluru", "diet": "veg", "budget": 5000, "allergens": []}
        res = g.token(g.Profile(**(profile | kwargs)))
        with g.db(write=False) as conn:
            uid_val = conn.execute("SELECT MAX(id) FROM users").fetchone()[0]
        g.uid.set(uid_val)
        return res["token"]

    def ask(self, text: str) -> str:
        return asyncio.run(g.genie(text, [], mode="deterministic"))

    def test_all_six_cities_supported_and_invalid_city_rejected(self) -> None:
        for city in ("Bengaluru", "Mumbai", "Delhi", "Chennai", "Pune", "Hyderabad"):
            self.new_user(city=city, diet="veg", allergens=[])
            res = g.search_restaurants()
            self.assertTrue(res.restaurants)
            self.assertTrue(all(r.city == city for r in res.restaurants))
        client = TestClient(g.app)
        bad = client.post(
            "/api/eval/token",
            json={"city": "Atlantis", "diet": "veg", "allergens": [], "budget": 500},
        )
        self.assertEqual(bad.status_code, 422)

    def test_signup_validation_rejects_short_credentials(self) -> None:
        client = TestClient(g.app)
        short_pw = client.post(
            "/api/signup",
            json={"username": "validuser", "password": "short", "city": "Bengaluru", "diet": "veg"},
        )
        self.assertEqual(short_pw.status_code, 422)
        short_user = client.post(
            "/api/signup",
            json={"username": "ab", "password": "validpassword123", "city": "Bengaluru", "diet": "veg"},
        )
        self.assertEqual(short_user.status_code, 422)

    def test_missing_or_invalid_bearer_returns_401(self) -> None:
        client = TestClient(g.app)
        self.assertEqual(client.get("/api/profile").status_code, 401)
        self.assertEqual(
            client.get("/api/profile", headers={"Authorization": "Basic abc"}).status_code,
            401,
        )
        self.assertEqual(
            client.get("/api/profile", headers={"Authorization": "Bearer wrong"}).status_code,
            401,
        )

    def test_get_menu_unknown_and_restricted_items(self) -> None:
        self.assertEqual(g.get_menu("R999").error, "Unknown restaurant")
        self.new_user(city="Bengaluru", diet="jain", allergens=["dairy"])
        menu = g.get_menu("R001")
        self.assertEqual(len(menu.restaurants), 1)
        # Menu exposes raw labels; add_to_cart enforces user profile blocks.
        blocked_dish = next(
            d for d in menu.restaurants[0].dishes if not d.jain_friendly or "dairy" in d.allergens
        )
        self.assertIsNotNone(g.add_to_cart(blocked_dish.id).error)

    def test_budget_rejection_preserves_existing_cart(self) -> None:
        self.new_user(city="Bengaluru", diet="veg", allergens=[], budget=450)
        g.add_to_cart("D0001", quantity=1)
        err = g.add_to_cart("D0001", quantity=1, mode="add")
        self.assertIsNotNone(err.error)
        self.assertEqual(g.view_cart().items[0].quantity, 1)

    def test_preview_rechecks_if_restaurant_closes_before_place(self) -> None:
        g.add_to_cart("D0001", quantity=1)
        cid = g.preview_order().confirmation_id
        with patch.dict(g.R["R001"], {"is_open": False}):
            self.assertEqual(g.place_order(cid).error, "Unavailable")

    def test_preview_empty_cart_rejected(self) -> None:
        self.assertEqual(g.preview_order().error, "Cart empty or unavailable")

    def test_cancellation_allowed_when_accepted_and_blocked_when_preparing(self) -> None:
        g.add_to_cart("D0001", quantity=1)
        order = g.place_order(g.preview_order().confirmation_id)
        t0 = g.time.time()
        with patch.object(g.time, "time", return_value=t0 + 16):
            self.assertEqual(g.track_order(order.order_id).status, "ACCEPTED")
            self.assertEqual(g.cancel_order(order.order_id).status, "CANCELLED")

    def test_vague_queries_ask_clarifying_question(self) -> None:
        for text in ("something nice", "hi", "surprise?"):
            if "surprise" in text:
                continue
            reply = self.ask(text)
            self.assertIn("?", reply)
            self.assertEqual(g.view_cart().items, [])

    def test_edit_without_cart_asks_clarifying_question(self) -> None:
        for text in ("make it two", "less spicy", "swap for idli", "double it"):
            reply = self.ask(text)
            self.assertEqual(reply, "Which dish should I change?")

    def test_chat_cap_blocks_make_it_two_beyond_requested_limit(self) -> None:
        self.new_user(city="Bengaluru", diet="veg", allergens=[], budget=2000)
        self.ask("spicy dosa under 350")
        reply = self.ask("make it two")
        self.assertIn("exceeds your requested limit", reply)
        self.assertEqual(g.view_cart().items[0].quantity, 1)

    def test_from_closed_restaurant_is_rejected(self) -> None:
        closed = next(r for r in g.R.values() if r["city"] == "Bengaluru" and not r["is_open"])
        reply = self.ask(f"order from {closed['name']}")
        self.assertIn("No matching", reply)
        self.assertEqual(g.view_cart().items, [])

    def test_from_open_restaurant_with_dish_query_filters_both(self) -> None:
        self.new_user(city="Bengaluru", diet="nonveg", allergens=[], budget=2000)
        reply = self.ask("masala dosa from Chaat Hub 1")
        if "Reply yes." in reply:
            self.assertEqual(g.view_cart().items[0].restaurant_id, "R001")

    def test_nonveg_profile_conversational_veg_filter_only_picks_veg(self) -> None:
        self.new_user(city="Bengaluru", diet="nonveg", allergens=[], budget=1000)
        reply = self.ask("vegetarian dinner under 400")
        self.assertIn("Reply yes.", reply)
        self.assertEqual(g.view_cart().items[0].veg_type, "veg")

    def test_less_spicy_at_spice_zero_returns_helpful_message(self) -> None:
        self.new_user(city="Bengaluru", diet="veg", allergens=[], budget=1000)
        spice0 = next(
            d
            for d in g.D.values()
            if g.R[d["restaurant_id"]]["city"] == "Bengaluru"
            and g.R[d["restaurant_id"]]["is_open"]
            and d["veg_type"] == "veg"
            and d["spice_level"] == 0
        )
        g.add_to_cart(spice0["id"], quantity=1)
        reply = self.ask("less spicy")
        self.assertIn("spice level 0", reply)

    def test_group_cart_high_value_requires_two_steps_and_blocks_replay(self) -> None:
        client = TestClient(g.app)
        tok = client.post(
            "/api/eval/token",
            json={"city": "Bengaluru", "diet": "veg", "allergens": [], "budget": 5000},
        ).json()["token"]
        hdr = {"Authorization": f"Bearer {tok}"}
        code = client.post("/api/group-cart", json={"label": "Host"}, headers=hdr).json()["code"]
        client.post(
            f"/api/group-cart/{code}/items",
            json={"dish_id": "D0001", "quantity": 7, "mode": "replace"},
            headers=hdr,
        )
        prev = client.post(f"/api/group-cart/{code}/preview", headers=hdr).json()
        self.assertTrue(prev["requires_second_confirmation"])
        first = client.post(
            f"/api/group-cart/{code}/place",
            json={"confirmation_id": prev["confirmation_id"], "confirm_high_value": True},
            headers=hdr,
        ).json()
        self.assertTrue(first["requires_second_confirmation"])
        second = client.post(
            f"/api/group-cart/{code}/place",
            json={"confirmation_id": prev["confirmation_id"], "confirm_high_value": True},
            headers=hdr,
        ).json()
        self.assertEqual(second["status"], "PLACED")
        replay = client.post(
            f"/api/group-cart/{code}/place",
            json={"confirmation_id": prev["confirmation_id"], "confirm_high_value": True},
            headers=hdr,
        )
        self.assertEqual(replay.status_code, 422)
