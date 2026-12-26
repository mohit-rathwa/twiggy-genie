import asyncio
import os, tempfile, unittest
from unittest.mock import patch

tmp = tempfile.TemporaryDirectory()
os.environ["DB"] = tmp.name + "/test.db"
import main as g


class Rules(unittest.TestCase):
    def setUp(self):
        self.new()

    def new(self, **kwargs):
        p = dict(city="Bengaluru", diet="veg", budget=5000, allergens=["peanut"])
        g.token(g.Profile(**(p | kwargs)))
        with g.db() as c:
            g.uid.set(c.execute("select max(id) from users").fetchone()[0])

    def test_diets(self):
        for diet, types in [
            ("veg", ["veg"]),
            ("jain", ["veg"]),
            ("eggetarian", ["egg", "veg"]),
            ("nonveg", ["egg", "veg", "nonveg"]),
        ]:
            self.new(diet=diet)
            for r in g.search_restaurants().restaurants:
                for i in r.dishes:
                    self.assertIn(i.veg_type, types)
                    self.assertNotIn("peanut", i.allergens)
                    if diet == "jain":
                        self.assertTrue(i.jain_friendly)

    def test_blocked(self):
        for condition in [
            lambda i: i["veg_type"] != "veg",
            lambda i: i["allergens"],
            lambda i: not g.R[i["restaurant_id"]]["is_open"],
        ]:
            d = next(i for i in g.D.values() if condition(i))
            self.new(city=g.R[d["restaurant_id"]]["city"], allergens=d["allergens"])
            self.assertTrue(g.add_to_cart(d["id"]).error)
            self.assertFalse(g.view_cart().items)

    def test_expiry(self):
        g.add_to_cart("D0001")
        a = g.preview_order()
        with patch.object(g.time, "time", return_value=a.expires_at + 1):
            self.assertTrue(g.place_order(a.confirmation_id).error)

    def test_chat(self):
        def ask(x):
            return asyncio.run(g.genie(x, []))

        self.assertIn("Reply yes", ask("spicy dosa"))
        original = g.view_cart().items[0]
        ask("make it two")
        self.assertEqual(g.view_cart().items[0].id, original.id)
        self.assertEqual(g.view_cart().items[0].quantity, 2)
        ask("less spicy")
        self.assertLess(g.view_cart().items[0].spice_level, original.spice_level)
        ask("no")
        ask("yes")
        self.assertFalse(g.track_order().status)
        ask("preview")
        ask("yes")
        self.assertEqual(g.track_order().status, "PLACED")

    def test_lifecycle(self):
        g.add_to_cart("D0001")
        g.place_order(g.preview_order().confirmation_id)
        t = g.time.time()
        for j, status in enumerate(
            ["PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED"]
        ):
            with patch.object(g.time, "time", return_value=t + 15 * j):
                self.assertEqual(g.track_order().status, status)
                if j >= 2:
                    self.assertTrue(g.cancel_order().error)

    def test_budget(self):
        self.new(budget=500)
        self.assertTrue(g.add_to_cart("D0001", 2).error)
        self.assertFalse(g.view_cart().items)
