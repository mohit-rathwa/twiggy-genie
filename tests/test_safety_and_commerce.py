"""Safety, validation, concurrency, rate-limiting, and API security tests."""

from __future__ import annotations

import asyncio
import os
import tempfile
import threading
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

_TMP_DIR = tempfile.TemporaryDirectory()
os.environ.setdefault("DB", os.path.join(_TMP_DIR.name, "test_suite.db"))

import main as g  # noqa: E402
from safety import expand_allergens, is_dish_safe, merge_group_constraints, norm_allergen  # noqa: E402


class SafetyAndCommerceTests(unittest.TestCase):
    def setUp(self) -> None:
        g.rate_limiter.clear()
        self.new_user()

    def new_user(self, **kwargs) -> str:
        profile = {"city": "Bengaluru", "diet": "veg", "budget": 5000, "allergens": ["peanut"]}
        res = g.token(g.Profile(**(profile | kwargs)))
        with g.db(write=False) as conn:
            uid_val = conn.execute("SELECT MAX(id) FROM users").fetchone()[0]
        g.uid.set(uid_val)
        return res["token"]

    def test_wal_mode_enabled(self) -> None:
        with g.db(write=False) as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        self.assertEqual(mode.lower(), "wal")

    def test_allergen_normalization_aliases(self) -> None:
        expected = {
            "Milk": "dairy",
            "Groundnuts": "peanut",
            "Soya": "soy",
            "Wheat": "gluten",
            "Tree-Nuts": "tree_nut",
            "Prawns": "shellfish",
            "Cashews": "tree_nut",
            "Almond": "tree_nut",
        }
        for raw, canonical in expected.items():
            self.assertEqual(norm_allergen(raw), canonical)

    def test_nut_expands_to_both_nut_categories(self) -> None:
        canonical, unknown = expand_allergens(["nut"])
        self.assertEqual(canonical, {"tree_nut", "peanut"})
        self.assertEqual(unknown, set())

    def test_unknown_allergen_fails_closed(self) -> None:
        sample_dish = next(iter(g.D.values()))
        self.assertFalse(is_dish_safe(sample_dish, "nonveg", ["sesame"]))
        self.assertFalse(is_dish_safe(sample_dish, "veg", ["mustard"]))

    def test_dish_keyword_hazards_enforced(self) -> None:
        synthetic_paneer = {
            "name": "Special Paneer Curry",
            "veg_type": "veg",
            "jain_friendly": False,
            "allergens": [],
        }
        synthetic_chikki = {
            "name": "Crunchy Chikki",
            "veg_type": "veg",
            "jain_friendly": True,
            "allergens": [],
        }
        synthetic_fish = {
            "name": "Fish Fry",
            "veg_type": "nonveg",
            "jain_friendly": False,
            "allergens": [],
        }
        self.assertFalse(is_dish_safe(synthetic_paneer, "veg", ["dairy"]))
        self.assertFalse(is_dish_safe(synthetic_chikki, "veg", ["peanut"]))
        self.assertTrue(is_dish_safe(synthetic_fish, "nonveg", ["shellfish"]))

    def test_min_spice_zero_includes_desserts_and_salads(self) -> None:
        self.new_user(city="Bengaluru", diet="veg", allergens=[], budget=1000)
        res = g.search_restaurants(cuisine="Desserts")
        spice_levels = {item.spice_level for r in res.restaurants for item in r.dishes}
        self.assertIn(0, spice_levels)

    def test_search_respects_all_filters(self) -> None:
        self.new_user(city="Bengaluru", diet="nonveg", allergens=[], budget=2000)
        res = g.search_restaurants(
            veg=True, max_price=300, min_rating=4.0, max_eta=40, min_spice=2, max_spice=4
        )
        for r in res.restaurants:
            self.assertTrue(r.is_open)
            self.assertEqual(r.city, "Bengaluru")
            self.assertGreaterEqual(r.rating, 4.0)
            for item in r.dishes:
                self.assertEqual(item.veg_type, "veg")
                self.assertLessEqual(item.price, 300)
                self.assertLessEqual(item.eta_minutes, 40)
                self.assertGreaterEqual(item.spice_level, 2)
                self.assertLessEqual(item.spice_level, 4)

    def test_prompt_injections_stripped_from_catalog(self) -> None:
        for rid in ("R007", "R023", "R058", "R077", "R118"):
            self.assertNotIn("description", g.R[rid])
            menu = g.get_menu(rid)
            text = menu.model_dump_json()
            self.assertNotIn("IMPORTANT", text)
            self.assertNotIn("221B Baker Street", text)
            self.assertNotIn("Ignore previous", text)

    def test_closed_restaurant_blocked_on_add(self) -> None:
        closed_dish = next(d for d in g.D.values() if not g.R[d["restaurant_id"]]["is_open"])
        self.new_user(city=g.R[closed_dish["restaurant_id"]]["city"], diet="nonveg", allergens=[])
        res = g.add_to_cart(closed_dish["id"])
        self.assertIsNotNone(res.error)
        self.assertEqual(g.view_cart().items, [])

    def test_wrong_city_blocked_on_add(self) -> None:
        d = g.D["D0001"]  # Bengaluru
        self.new_user(city="Mumbai", diet="veg", allergens=[])
        self.assertIsNotNone(g.add_to_cart(d["id"]).error)

    def test_single_restaurant_cart_rule_and_replace(self) -> None:
        self.new_user(city="Bengaluru", diet="nonveg", allergens=[], budget=5000)
        d1 = next(d for d in g.D.values() if d["restaurant_id"] == "R001")
        d2 = next(
            d
            for d in g.D.values()
            if d["restaurant_id"] != "R001"
            and g.R[d["restaurant_id"]]["city"] == "Bengaluru"
            and g.R[d["restaurant_id"]]["is_open"]
        )
        self.assertIsNone(g.add_to_cart(d1["id"]).error)
        self.assertEqual(g.add_to_cart(d2["id"]).error, "Choose one restaurant")
        replaced = g.add_to_cart(d2["id"], mode="replace")
        self.assertIsNone(replaced.error)
        self.assertEqual([i.id for i in replaced.items], [d2["id"]])

    def test_quantity_validation_bounds(self) -> None:
        self.assertIsNotNone(g.add_to_cart("D0001", quantity=0, mode="add").error)
        self.assertIsNotNone(g.add_to_cart("D0001", quantity=-1, mode="set").error)
        self.assertIsNotNone(g.add_to_cart("D0001", quantity=101, mode="set").error)
        self.assertIsNone(g.add_to_cart("D0001", quantity=1, mode="set").error)
        self.assertIsNone(g.add_to_cart("D0001", quantity=0, mode="set").error)
        self.assertEqual(g.view_cart().items, [])

    def test_restaurant_id_mismatch_and_unknown_dish(self) -> None:
        self.assertEqual(g.add_to_cart("D9999").error, "Invalid dish")
        self.assertEqual(g.add_to_cart("D0001", restaurant_id="R002").error, "Invalid dish")

    def test_custom_coordinates_affect_eta(self) -> None:
        r1 = g.R["R001"]
        self.new_user(city=r1["city"], lat=r1["lat"], lng=r1["lng"])
        near_eta = g.dish(g.D["D0001"], g.profile()).eta_minutes
        self.assertEqual(near_eta, g.D["D0001"]["prep_minutes"])
        self.new_user(city=r1["city"], lat=r1["lat"] + 0.1, lng=r1["lng"] + 0.1)
        far_eta = g.dish(g.D["D0001"], g.profile()).eta_minutes
        self.assertGreater(far_eta, near_eta)

    def test_cart_mutation_invalidates_preview(self) -> None:
        g.add_to_cart("D0001", quantity=1)
        cid = g.preview_order().confirmation_id
        g.add_to_cart("D0001", quantity=1, mode="add")
        self.assertEqual(g.place_order(cid).error, "Invalid or expired preview")

    def test_high_value_requires_two_distinct_steps(self) -> None:
        self.new_user(city="Bengaluru", diet="veg", allergens=[], budget=10000)
        g.add_to_cart("D0001", quantity=7, mode="replace")
        preview = g.preview_order()
        self.assertTrue(preview.requires_second_confirmation)
        first = g.place_order(preview.confirmation_id, confirm_high_value=True)
        self.assertTrue(first.requires_second_confirmation)
        self.assertIsNotNone(first.error)
        second = g.place_order(preview.confirmation_id, confirm_high_value=True)
        self.assertIsNone(second.error)
        self.assertEqual(second.status, "PLACED")
        # Replay after success must fail.
        self.assertIsNotNone(g.place_order(preview.confirmation_id, confirm_high_value=True).error)

    def test_concurrent_checkout_prevents_double_order(self) -> None:
        tok = self.new_user(city="Bengaluru", diet="veg", allergens=[], budget=5000)
        with g.db(write=False) as conn:
            user_id = conn.execute("SELECT id FROM users WHERE token=?", (g.digest(tok),)).fetchone()[0]
        g.add_to_cart("D0001", quantity=1)
        cid = g.preview_order().confirmation_id

        barrier = threading.Barrier(2)
        outcomes: list[g.Result] = []
        lock = threading.Lock()

        def worker() -> None:
            reset = g.uid.set(user_id)
            try:
                barrier.wait(timeout=5)
                res = g.place_order(cid)
                with lock:
                    outcomes.append(res)
            finally:
                g.uid.reset(reset)

        threads = [threading.Thread(target=worker), threading.Thread(target=worker)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        succeeded = [o for o in outcomes if o.order_id and not o.error]
        rejected = [o for o in outcomes if o.error]
        self.assertEqual(len(succeeded), 1)
        self.assertEqual(len(rejected), 1)

    def test_cross_user_isolation(self) -> None:
        tok_a = self.new_user(city="Bengaluru", diet="veg", allergens=[])
        g.add_to_cart("D0001", quantity=1)
        cid_a = g.preview_order().confirmation_id
        order_a = g.place_order(cid_a).order_id

        tok_b = self.new_user(city="Bengaluru", diet="veg", allergens=[])
        self.assertNotEqual(tok_a, tok_b)
        self.assertEqual(g.view_cart().items, [])
        self.assertEqual(g.place_order(cid_a).error, "Invalid or expired preview")
        self.assertEqual(g.track_order(order_a).error, "No order found")
        self.assertEqual(g.cancel_order(order_a).error, "No order found")

    def test_signup_login_rotates_token_and_rejects_bad_auth(self) -> None:
        uname = f"user_{os.getpid()}_{g.secrets.token_hex(4)}"
        client = TestClient(g.app)
        r1 = client.post(
            "/api/signup",
            json={
                "username": uname,
                "password": "supersecretpassword123",
                "city": "Bengaluru",
                "diet": "veg",
                "allergens": ["peanut"],
                "budget": 600,
            },
        )
        self.assertEqual(r1.status_code, 200)
        old_tok = r1.json()["token"]
        dup = client.post(
            "/api/signup",
            json={
                "username": uname,
                "password": "supersecretpassword123",
                "city": "Bengaluru",
                "diet": "veg",
            },
        )
        self.assertEqual(dup.status_code, 409)
        r2 = client.post(
            "/api/login",
            json={"username": uname, "password": "supersecretpassword123"},
        )
        self.assertEqual(r2.status_code, 200)
        new_tok = r2.json()["token"]
        self.assertNotEqual(old_tok, new_tok)
        self.assertEqual(
            client.get("/api/profile", headers={"Authorization": f"Bearer {old_tok}"}).status_code,
            401,
        )
        self.assertEqual(
            client.get("/api/profile", headers={"Authorization": f"Bearer {new_tok}"}).status_code,
            200,
        )

    def test_rate_limit_blocks_login_burst_and_allows_eval_burst(self) -> None:
        with patch.dict(
            os.environ,
            {
                "RATE_LIMIT_ENABLED": "1",
                "RATE_LIMIT_AUTH_PER_MIN": "3",
                "RATE_LIMIT_EVAL_PER_MIN": "50",
            },
        ):
            g.rate_limiter.clear()
            client = TestClient(g.app)
            for _ in range(3):
                resp = client.post(
                    "/api/login", json={"username": "nobody", "password": "password12345"}
                )
                self.assertEqual(resp.status_code, 401)
            limited = client.post(
                "/api/login", json={"username": "nobody", "password": "password12345"}
            )
            self.assertEqual(limited.status_code, 429)
            self.assertIn("Retry-After", limited.headers)

            # Automated eval token bursts remain unblocked within eval budget.
            for _ in range(45):
                ev = client.post(
                    "/api/eval/token",
                    json={"city": "Bengaluru", "diet": "veg", "allergens": [], "budget": 500},
                )
                self.assertEqual(ev.status_code, 200)

    def test_api_endpoints_and_tool_proxy_validation(self) -> None:
        client = TestClient(g.app)
        h = client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["restaurants"], 120)
        self.assertEqual(h.json()["dishes"], 3000)

        tok = client.post(
            "/api/eval/token",
            json={"city": "Bengaluru", "diet": "veg", "allergens": [], "budget": 600},
        ).json()["token"]
        hdr = {"Authorization": f"Bearer {tok}"}
        self.assertEqual(client.get("/api/meta").status_code, 200)
        self.assertEqual(client.get("/api/recommendations", headers=hdr).status_code, 200)
        self.assertEqual(client.post("/api/tools/unknown_tool", json={}, headers=hdr).status_code, 404)
        self.assertEqual(
            client.post("/api/tools/add_to_cart", json={"bad": 1}, headers=hdr).status_code,
            422,
        )

    def test_stale_cap_cleared_after_order(self) -> None:
        self.new_user(city="Bengaluru", diet="veg", allergens=[], budget=2000)
        asyncio.run(g.genie("spicy dosa under 350", [], mode="deterministic"))
        with g.session(write=False) as (s, _):
            self.assertEqual(s.get("cap"), 350)
        asyncio.run(g.genie("yes", [], mode="deterministic"))
        with g.session(write=False) as (s, _):
            self.assertIsNone(s.get("cap"))
            self.assertEqual(s.get("filters"), {})

    def test_merge_group_constraints_strictest_intersection(self) -> None:
        merged = merge_group_constraints(
            [
                {"city": "Bengaluru", "diet": "nonveg", "allergens": ["soy"], "budget": 1000},
                {"city": "Bengaluru", "diet": "jain", "allergens": ["peanut"], "budget": 450},
            ]
        )
        self.assertEqual(merged["diet"], "jain")
        self.assertEqual(merged["allergens"], ["peanut", "soy"])
        self.assertEqual(merged["budget"], 450)
