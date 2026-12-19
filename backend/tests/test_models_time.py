import unittest
from helpers import *
from vaada.errors import ValidationError
from vaada.models import Kitchen, Order, Product
from vaada.resources import Timeline
from vaada.errors import PlanningError
from vaada.timeutil import parse_iso, to_iso, outside_shift_windows, merge_intervals


class TimeTests(unittest.TestCase):
    def test_roundtrip_and_offset(self):
        m = parse_iso("2026-12-22T06:00:00+05:30")
        self.assertEqual(m, parse_iso("2026-12-22T00:30:00Z"))
        self.assertEqual(to_iso(m, 330), "2026-12-22T06:00:00+05:30")

    def test_rejects_naive_and_garbage(self):
        for bad in ("2026-12-22T06:00:00", "tomorrow", "", None, 12, "x" * 100):
            with self.assertRaises(ValidationError):
                parse_iso(bad)

    def test_outside_shift_windows(self):
        w = outside_shift_windows((480, 1320), 330, NOW - 1440, NOW + 2 * 1440)
        # 06:00 IST is before the 08:00 shift start: NOW must be inside a blocked window
        self.assertTrue(any(s <= NOW < e for s, e in w))
        self.assertFalse(any(s <= at("10:00") < e for s, e in w))
        self.assertEqual(outside_shift_windows((0, 1440), 330, 0, 5000), [])

    def test_merge(self):
        self.assertEqual(merge_intervals([(5, 9), (1, 3), (2, 4), (9, 10), (7, 7)]), [(1, 4), (5, 10)])


class TimelineTests(unittest.TestCase):
    def test_gap_fill_and_overlap_rejection(self):
        t = Timeline([(10, 20)])
        self.assertEqual(t.earliest(0, 10), 0)       # fits before blocked window
        self.assertEqual(t.earliest(0, 11), 20)      # does not fit -> after
        t.book(0, 10)
        self.assertEqual(t.earliest(0, 5), 20)
        t.book(20, 30)
        for s, e in ((5, 12), (25, 28), (29, 35), (15, 25)):
            with self.assertRaises(PlanningError):
                t.book(s, e)
        self.assertEqual(t.earliest(25, 1), 30)

    def test_never_returns_overlapping_slot_random(self):
        import random
        rng = random.Random(1)
        t = Timeline([(100, 150), (400, 450)])
        booked = []
        for _ in range(300):
            ready, dur = rng.randint(0, 600), rng.randint(1, 60)
            s = t.earliest(ready, dur)
            self.assertGreaterEqual(s, ready)
            t.book(s, s + dur)
            booked.append((s, s + dur))
        iv = sorted(booked + [(100, 150), (400, 450)])
        for a, b in zip(iv, iv[1:]):
            self.assertLessEqual(a[1], b[0])


class ModelValidation(unittest.TestCase):
    def test_order_validation(self):
        base = {"id": "a1", "customer": "x", "items": [{"product": "cookie box", "qty": 2}], "due": at("18:00")}
        o = Order.from_dict(base)
        self.assertEqual(o.total_units, 2)
        bad = [
            {**base, "id": ""}, {**base, "id": "a b"}, {**base, "id": "../x"},
            {**base, "items": []}, {**base, "items": [{"product": "p", "qty": 0}]},
            {**base, "items": [{"product": "p", "qty": True}]}, {**base, "items": [{"product": "p", "qty": 1.5}]},
            {**base, "items": [{"product": "p", "qty": 10 ** 6}]}, {**base, "due": "2026-12-22T10:00:00"},
            {**base, "delivery_min": -1}, {**base, "price": float("nan")}, "not a dict",
        ]
        for b in bad:
            with self.assertRaises(ValidationError, msg=str(b)):
                Order.from_dict(b)

    def test_duplicate_items_merge_and_unknown_product(self):
        o = Order.from_dict({"id": "m", "items": [{"product": "cookie box", "qty": 2}, {"product": "cookie box", "qty": 3}], "due": 5})
        self.assertEqual(o.items[0].qty, 5)
        with self.assertRaises(ValidationError):
            mk("z", "nonexistent", 1, at("18:00")).validate_against(K)

    def test_kitchen_validation(self):
        with self.assertRaises(ValidationError):
            Kitchen(products={}).validate()
        p = Product("x", 1, 600, 0, 0, 120)
        with self.assertRaises(ValidationError):  # bake longer than oven shift
            Kitchen(products={"x": p}, shifts={"oven": (0, 300), "rack": (0, 1440), "decorator": (0, 1440), "packer": (0, 1440)}).validate()
        with self.assertRaises(ValidationError):
            Kitchen(products={"x": Product("x", 1, 10, 0, 0, 120)}, ovens=0).validate()

    def test_product_matching_is_exact_not_fuzzy(self):
        self.assertEqual(K.product_by_text("  Plum   CAKE ").name, "plum cake 1kg")
        self.assertIsNone(K.product_by_text("plumb cake"))
        self.assertIsNone(K.product_by_text("cake"))


if __name__ == "__main__":
    unittest.main()
