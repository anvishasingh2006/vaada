import copy
import unittest
from collections import defaultdict
from helpers import *
from vaada.errors import PlanningError, ValidationError
from vaada.models import Kitchen, Product
from vaada.planner import plan_orders, validate_plan


class PlannerInvariants(unittest.TestCase):
    def test_plans_are_valid_across_seeds_and_policies(self):
        for seed in range(25):
            for n, cong in ((6, 1.0), (30, 0.6), (45, 0.45)):
                os_ = pressured(seed, n, cong)
                od = {o.id: o for o in os_}
                for kw in ({}, {"lookahead": False}, {"batching": False, "lookahead": False},
                           {"order_policy": "fifo"}):
                    p = plan_orders(K, os_, NOW, **kw)
                    self.assertEqual(validate_plan(K, p, od, NOW), [], msg=f"seed={seed} n={n} {kw}")
                    self.assertEqual(set(p.order_ready), set(od))

    def test_every_unit_is_baked_exactly_once(self):
        os_ = pressured(3, 40)
        p = plan_orders(K, os_, NOW)
        for o in os_:
            for it in o.items:
                got = sum(u for r in p.runs.values() if r.product == it.product for a, u in r.allocations if a == o.id)
                self.assertEqual(got, it.qty)
        for r in p.runs.values():
            self.assertLessEqual(r.used, r.capacity)

    def test_no_machine_double_booked_and_respects_shifts(self):
        p = plan_orders(K, pressured(5, 45), NOW)
        by = defaultdict(list)
        for t in p.tasks.values():
            by[(t.resource_kind, t.resource_idx)].append(t)
            shift = K.shifts[t.resource_kind]
            s_loc, e_loc = (t.start + 330) % 1440, (t.end + 330) % 1440
            same_day = (t.start + 330) // 1440 == (t.end - 1 + 330) // 1440
            self.assertTrue(same_day, t.id)
            self.assertGreaterEqual(s_loc, shift[0], t.id)
            self.assertLessEqual(e_loc if e_loc else 1440, shift[1], t.id)
        for ts in by.values():
            ts.sort(key=lambda t: t.start)
            for a, b in zip(ts, ts[1:]):
                self.assertLessEqual(a.end, b.start)

    def test_batching_shares_oven_runs(self):
        a, b = mk("a", "vanilla cupcake", 6, at("18:00")), mk("b", "vanilla cupcake", 6, at("19:00"))
        shared = plan_orders(K, [a, b], NOW)
        self.assertEqual(len(shared.runs), 1)
        self.assertEqual(sorted(x[0] for x in next(iter(shared.runs.values())).allocations), ["a", "b"])
        unbatched = plan_orders(K, [a, b], NOW, batching=False, lookahead=False)
        self.assertEqual(len(unbatched.runs), 2)

    def test_batching_reduces_runs_on_rush_days(self):
        tot_b = tot_n = 0
        for s in range(8):
            os_ = pressured(s, 35)
            tot_b += len(plan_orders(K, os_, NOW).runs)
            tot_n += len(plan_orders(K, os_, NOW, batching=False, lookahead=False).runs)
        self.assertLess(tot_b, tot_n * 0.7)

    def test_edd_serves_earlier_due_first_when_contended(self):
        late_due, early_due = mk("late", "chocolate truffle cake 1kg", 4, at("21:00")), mk("early", "chocolate truffle cake 1kg", 4, at("12:00"))
        p = plan_orders(K, [late_due, early_due], NOW, batching=False, lookahead=False)
        self.assertLess(p.order_ready["early"], p.order_ready["late"])
        f = plan_orders(K, [mk("late", "chocolate truffle cake 1kg", 4, at("21:00"), created=1),
                            mk("early", "chocolate truffle cake 1kg", 4, at("12:00"), created=2)], NOW,
                        batching=False, lookahead=False, order_policy="fifo")
        self.assertLess(f.order_ready["late"], f.order_ready["early"])

    def test_freshness_delays_bake_for_far_future_orders(self):
        o = mk("far", "vanilla cupcake", 12, at("17:00", day=26))
        p = plan_orders(K, [o], NOW)
        bake = next(t for t in p.tasks.values() if t.kind == "bake")
        self.assertGreaterEqual(bake.end, o.due - K.products["vanilla cupcake"].max_age_min)

    def test_lookahead_delays_bake_to_share_a_run(self):
        # B's freshness window opens later than A's earliest bake; look-ahead should merge them
        a, b = mk("a", "vanilla cupcake", 6, at("14:00")), mk("b", "vanilla cupcake", 6, at("23:00", day=23))
        with_la = plan_orders(K, [a, b], NOW, batching=True, lookahead=True)
        no_la = plan_orders(K, [a, b], NOW, batching=True, lookahead=False)
        self.assertEqual((len(with_la.runs), len(no_la.runs)), (1, 2))
        self.assertEqual(sorted(x[0] for x in next(iter(with_la.runs.values())).allocations), ["a", "b"])
        self.assertEqual(validate_plan(K, with_la, {"a": a, "b": b}, NOW), [])

    def test_incremental_insertion_leaves_existing_tasks_untouched(self):
        base_orders = pressured(2, 12, 1.0)
        base = plan_orders(K, base_orders, NOW)
        snap = {i: (t.start, t.end, t.resource_idx) for i, t in base.tasks.items()}
        new = mk("new", "cookie box", 3, at("20:00", day=23))
        p2 = plan_orders(K, [new], NOW, base)
        for i, v in snap.items():
            t = p2.tasks[i]
            self.assertEqual((t.start, t.end, t.resource_idx), v)
        self.assertEqual(base.order_ready.keys() | {"new"}, p2.order_ready.keys())

    def test_input_plan_is_not_mutated(self):
        base = plan_orders(K, pressured(2, 10, 1.0), NOW)
        before = copy.deepcopy(base)
        plan_orders(K, [mk("n", "cookie box", 2, at("20:00", day=23))], NOW, base)
        self.assertEqual(base.to_dict(), before.to_dict())

    def test_rejects_duplicates_unknown_products_and_impossible_tasks(self):
        o = mk("d", "cookie box", 1, at("20:00"))
        with self.assertRaises(ValidationError):
            plan_orders(K, [o, o], NOW)
        base = plan_orders(K, [o], NOW)
        with self.assertRaises(ValidationError):
            plan_orders(K, [o], NOW, base)
        with self.assertRaises(ValidationError):
            plan_orders(K, [mk("u", "unicorn cake", 1, at("20:00"))], NOW)
        with self.assertRaises(ValidationError):
            plan_orders(K, [o], NOW, order_policy="random")
        # a decorate task longer than any working window cannot be scheduled
        k2 = Kitchen(products={"mega": Product("mega", 1, 30, 0, 60.0, 600)}, decorators=1)
        with self.assertRaises(PlanningError):
            plan_orders(k2, [mk("big", "mega", 30, at("20:00", day=30))], NOW)

    def test_validator_detects_corruption(self):
        os_ = pressured(1, 10, 1.0)
        od = {o.id: o for o in os_}
        good = plan_orders(K, os_, NOW)
        self.assertEqual(validate_plan(K, good, od, NOW), [])
        ts = sorted((t for t in good.tasks.values() if t.kind == "decorate"), key=lambda t: t.start)
        bad = copy.deepcopy(good); x = bad.tasks[ts[0].id]; x.start -= 5000; x.end -= 5000
        self.assertTrue(validate_plan(K, bad, od, NOW))                       # before deps / outside hours
        bad = copy.deepcopy(good); r = next(iter(bad.runs.values())); r.allocations.append(["ghost", 999])
        self.assertTrue(any("over capacity" in i for i in validate_plan(K, bad, od, NOW)))
        bad = copy.deepcopy(good); bk = [t for t in bad.tasks.values() if t.kind == "bake"]
        bk[1].start, bk[1].end = bk[0].start, bk[0].end; bk[1].resource_idx = bk[0].resource_idx
        self.assertTrue(any("double booking" in i for i in validate_plan(K, bad, od, NOW)))
        bad = copy.deepcopy(good); bad.order_ready[os_[0].id] += 1
        self.assertTrue(any("mismatch" in i for i in validate_plan(K, bad, od, NOW)))


if __name__ == "__main__":
    unittest.main()
