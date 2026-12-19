import copy
import unittest
from dataclasses import replace
from helpers import *
from vaada.models import Order, OrderItem
from vaada.planner import plan_orders, validate_plan
from vaada.promise import ACCEPT, COUNTER, DECLINE, PromiseConfig, decide
from vaada.timeutil import to_iso

CFG = PromiseConfig()
TRUFFLE = "chocolate truffle cake 1kg"


def committed_state(n=4, qty=2, due=None):
    due = due or at("20:00")
    os_ = [mk(f"c{i}", TRUFFLE, qty, due, price=2200.0) for i in range(n)]
    return plan_orders(K, os_, NOW), {o.id: o for o in os_}


class PromiseEngine(unittest.TestCase):
    def test_accept_on_empty_kitchen_with_confident_slot(self):
        from vaada.models import Plan
        d = decide(K, Plan(), {}, mk("n", "cookie box", 2, at("20:00")), NOW)
        self.assertEqual(d.action, ACCEPT)
        self.assertGreaterEqual(d.confidence.lo, CFG.target_confidence)
        self.assertEqual(validate_plan(K, d.plan, {"n": mk("n", "cookie box", 2, at("20:00"))}, NOW), [])

    def test_tight_request_gets_counter_offer_not_accept(self):
        from vaada.models import Plan
        probe = plan_orders(K, [mk("p", TRUFFLE, 1, at("23:00"))], NOW)
        earliest = probe.order_ready["p"] + 45
        d = decide(K, Plan(), {}, mk("n", TRUFFLE, 1, earliest), NOW)
        self.assertEqual(d.action, COUNTER)
        self.assertGreater(d.offered_due, earliest)
        self.assertGreaterEqual(d.confidence.lo, CFG.target_confidence)
        self.assertGreaterEqual(d.nominal_ready + 45 + 0, earliest)

    def test_counter_offer_is_consistent_when_re_requested_at_offered_time(self):
        plan, comm = committed_state()
        req = mk("n", TRUFFLE, 1, at("09:00"))
        d = decide(K, plan, comm, req, NOW)
        self.assertEqual(d.action, COUNTER)
        d2 = decide(K, plan, comm, replace(req, due=d.offered_due), NOW)
        self.assertEqual((d2.action, d2.offered_due), (ACCEPT, d.offered_due))

    def test_decline_when_impossible_within_counter_window(self):
        plan, comm = committed_state()
        d = decide(K, plan, comm, mk("n", TRUFFLE, 1000, at("20:00")), NOW)
        self.assertEqual(d.action, DECLINE)
        self.assertIsNone(d.offered_due); self.assertIsNone(d.plan)
        self.assertTrue(d.reason)

    def test_decline_past_due(self):
        from vaada.models import Plan
        d = decide(K, Plan(), {}, mk("n", "cookie box", 1, NOW - 10), NOW)
        self.assertEqual(d.action, DECLINE)

    def test_decline_without_counter_when_counters_disabled(self):
        plan, comm = committed_state()
        d = decide(K, plan, comm, mk("n", TRUFFLE, 1, at("09:00")), NOW, allow_counter=False)
        self.assertEqual(d.action, DECLINE)

    def test_existing_commitments_are_never_moved(self):
        plan, comm = committed_state(6, 2)
        before = {i: (t.start, t.end, t.resource_idx) for i, t in plan.tasks.items()}
        for req in (mk("a", TRUFFLE, 1, at("20:00")), mk("b", "cookie box", 3, at("12:00")),
                    mk("c", TRUFFLE, 3, at("15:00"))):
            d = decide(K, plan, comm, req, NOW)
            if d.plan is not None:
                for i, v in before.items():
                    t = d.plan.tasks[i]
                    self.assertEqual((t.start, t.end, t.resource_idx), v)
        self.assertEqual({i: (t.start, t.end, t.resource_idx) for i, t in plan.tasks.items()}, before)

    def test_never_promises_below_target_over_many_scenarios(self):
        checked = 0
        for seed in range(6):
            os_ = pressured(seed, 14, 1.0)
            plan = plan_orders(K, os_, NOW)
            comm = {o.id: o for o in os_}
            for j, (prod, q, hh) in enumerate([("cookie box", 4, "11:00"), (TRUFFLE, 2, "13:00"),
                                               ("vanilla cupcake", 24, "16:00"), ("plum cake 1kg", 3, "10:30")]):
                req = mk(f"r{seed}{j}", prod, q, at(hh))
                d = decide(K, plan, comm, req, NOW)
                if d.action in (ACCEPT, COUNTER):
                    checked += 1
                    o = replace(req, due=d.offered_due)
                    self.assertGreaterEqual(d.confidence.lo, CFG.target_confidence)
                    self.assertLessEqual(d.nominal_ready + o.delivery_min, d.offered_due)
                    self.assertGreaterEqual(d.offered_due, req.due)
                    self.assertEqual(validate_plan(K, d.plan, {**comm, o.id: o}, NOW), [])
                    for row in d.impact:  # existing promises must not degrade beyond tolerance
                        floor = min(CFG.target_confidence, row["before"]) - CFG.impact_tolerance
                        self.assertGreaterEqual(row["after"] + 1e-9, floor)
                else:
                    self.assertIsNone(d.plan)
        self.assertGreater(checked, 5)

    def test_higher_target_never_accepts_more(self):
        plan, comm = committed_state(3, 2, at("14:00"))
        strict = PromiseConfig(target_confidence=0.99)
        lax = PromiseConfig(target_confidence=0.5)
        rank = {ACCEPT: 0, COUNTER: 1, DECLINE: 2}
        for q, hh in ((1, "17:00"), (2, "15:30"), (1, "14:30")):
            req = mk("n", TRUFFLE, q, at(hh))
            ds, dl = decide(K, plan, comm, req, NOW, strict), decide(K, plan, comm, req, NOW, lax)
            self.assertGreaterEqual(rank[ds.action], rank[dl.action])

    def test_to_dict_is_json_safe(self):
        import json
        plan, comm = committed_state()
        d = decide(K, plan, comm, mk("n", "cookie box", 1, at("20:00")), NOW)
        json.dumps(d.to_dict())


class ImpactOnExistingPromises(unittest.TestCase):
    """A new order slotted just ahead of a committed one can make the committed order late-ish.
    The engine must weigh that: a strict tolerance refuses where a lenient one accepts."""

    def scenario(self):
        now = at("07:00")
        e0 = mk("e", TRUFFLE, 1, at("23:00"))
        ready = plan_orders(K, [e0], now).order_ready["e"]
        e = replace(e0, due=ready + 45 + 20)           # thin slack: ~0.85 on-time before the new order
        return now, plan_orders(K, [e], now), {"e": e}, mk("n", "cookie box", 7, at("18:00"))

    def test_strict_tolerance_refuses_what_lenient_accepts(self):
        now, plan, comm, req = self.scenario()
        lax = decide(K, plan, comm, req, now, PromiseConfig(impact_tolerance=0.5))
        strict = decide(K, plan, comm, req, now, PromiseConfig(impact_tolerance=0.0))
        self.assertEqual(lax.action, ACCEPT)
        self.assertNotEqual(strict.action, ACCEPT)
        self.assertIn("existing promises", strict.reason)
        self.assertTrue(any(r["order_id"] == "e" and r["after"] < r["before"] for r in lax.impact))

    def test_strict_decisions_never_degrade_committed_orders(self):
        now, plan, comm, req = self.scenario()
        cfg = PromiseConfig(impact_tolerance=0.0)
        d = decide(K, plan, comm, req, now, cfg)
        for row in d.impact:
            self.assertGreaterEqual(row["after"] + 1e-9, min(cfg.target_confidence, row["before"]))


if __name__ == "__main__":
    unittest.main()
