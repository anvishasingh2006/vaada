import copy
import unittest
from helpers import *
from vaada.errors import ValidationError
from vaada.models import Kitchen
from vaada.planner import plan_orders, validate_plan
from vaada.replan import recover_from_downtime

TRUFFLE = "chocolate truffle cake 1kg"


def scenario(seed=3, n=14, kitchen=K):
    os_ = pressured(seed, n, 1.0)
    os_ = [replace_due(o, i) for i, o in enumerate(os_)]
    return os_, {o.id: o for o in os_}, plan_orders(kitchen, os_, NOW)


def replace_due(o, i):
    from dataclasses import replace
    return replace(o, due=NOW + (22 + i) * 60)


class Recovery(unittest.TestCase):
    def test_result_is_valid_and_avoids_downtime(self):
        for seed in range(6):
            os_, od, plan = scenario(seed)
            first = min((t for t in plan.tasks.values() if t.kind == "bake"), key=lambda t: t.start)
            ds, de = first.start + 5, first.start + 300
            r = recover_from_downtime(K, plan, od, NOW, "oven", 0, ds, de, "oven down")
            self.assertEqual(validate_plan(r.kitchen, r.plan, od, NOW), [])
            for t in r.plan.tasks.values():
                if t.resource_kind == "oven" and t.resource_idx == 0:
                    self.assertFalse(t.start < de and t.end > ds, t.id)
            self.assertEqual(set(r.plan.tasks), set(plan.tasks))      # nothing lost or invented
            self.assertEqual(set(r.plan.order_ready), set(plan.order_ready))
            for tid in plan.tasks:  # allocations preserved
                pass
            self.assertEqual({k: v.allocations for k, v in r.plan.runs.items()},
                             {k: v.allocations for k, v in plan.runs.items()})

    def test_moved_list_is_exactly_the_changed_tasks(self):
        os_, od, plan = scenario()
        first = min((t for t in plan.tasks.values() if t.kind == "bake"), key=lambda t: t.start)
        r = recover_from_downtime(K, plan, od, NOW, "oven", 0, first.start, first.start + 240)
        changed = {i for i, t in r.plan.tasks.items()
                   if (t.start, t.end, t.resource_idx) != (plan.tasks[i].start, plan.tasks[i].end, plan.tasks[i].resource_idx)}
        self.assertEqual({m["task"] for m in r.moved}, changed)
        self.assertIn(first.id, changed)
        for m in r.moved:
            self.assertGreaterEqual(m["new"][0], NOW)

    def test_outage_after_all_work_changes_nothing(self):
        os_, od, plan = scenario()
        last_end = max(t.end for t in plan.tasks.values())
        r = recover_from_downtime(K, plan, od, NOW, "oven", 0, last_end + 100, last_end + 500)
        self.assertEqual((r.moved, r.facts, r.late_orders), ([], [], []))

    def test_started_tasks_are_not_moved_unless_interrupted(self):
        os_, od, plan = scenario()
        baked = sorted((t for t in plan.tasks.values() if t.kind == "bake"), key=lambda t: t.start)
        now = baked[2].start + 5   # first two bakes finished or underway; third just started
        started = {t.id: (t.start, t.end, t.resource_idx) for t in plan.tasks.values() if t.start < now}
        dec = min((t for t in plan.tasks.values() if t.kind == "decorate" and t.start >= now), key=lambda t: t.start)
        r = recover_from_downtime(K, plan, od, now, "decorator", 0, dec.start, dec.start + 120)
        for i, v in started.items():
            t = r.plan.tasks[i]
            self.assertEqual((t.start, t.end, t.resource_idx), v, i)

    def test_interrupted_bake_restarts_after_the_outage(self):
        os_, od, plan = scenario()
        b = min((t for t in plan.tasks.values() if t.kind == "bake"), key=lambda t: t.start)
        now = b.start + 10
        r = recover_from_downtime(K, plan, od, now, "oven", 0, now, now + 180)
        nb = r.plan.tasks[b.id]
        self.assertGreaterEqual(nb.start, now + 180)
        self.assertEqual(nb.duration, b.duration)

    def test_second_oven_absorbs_the_outage(self):
        k2 = Kitchen(products=K.products, ovens=2, trays_per_oven=2, cooling_racks=2).validate()
        os_, od, plan = scenario(kitchen=k2)
        base_late = [o for o in os_ if plan.order_ready[o.id] + o.delivery_min > o.due]
        first = min((t for t in plan.tasks.values() if t.kind == "bake" and t.resource_idx == 0), key=lambda t: t.start)
        r = recover_from_downtime(k2, plan, od, NOW, "oven", 0, first.start, first.start + 600)
        self.assertEqual(len(r.late_orders), len(base_late))
        self.assertTrue(any(m["kind"] == "bake" and m["new"][2] == 1 for m in r.moved))

    def test_long_outage_marks_orders_late_with_facts(self):
        os_, od, plan = scenario()
        first = min((t for t in plan.tasks.values() if t.kind == "bake"), key=lambda t: t.start)
        r = recover_from_downtime(K, plan, od, NOW, "oven", 0, first.start, first.start + 3 * 1440)
        self.assertTrue(r.late_orders)
        f = next(x for x in r.facts if x["status"] == "late")
        self.assertGreater(f["minutes_late"], 0)
        self.assertIn(f["order_id"], f["suggested_message"])
        for x in r.facts:
            self.assertIn(x["status"], ("late", "at_risk", "on_track"))
            if x["order_id"] in r.late_orders:
                self.assertEqual(x["status"], "late")

    def test_chosen_strategy_is_no_worse_than_minimal(self):
        from vaada.replan import _late, _settle
        os_, od, plan = scenario(seed=5, n=18)
        first = min((t for t in plan.tasks.values() if t.kind == "bake"), key=lambda t: t.start)
        r = recover_from_downtime(K, plan, od, NOW, "oven", 0, first.start, first.start + 400)
        nk = K.with_downtime(__import__("vaada.models", fromlist=["Downtime"]).Downtime("oven", 0, first.start, first.start + 400))
        disp = {t.id for t in plan.tasks.values() if t.resource_kind == "oven" and t.end > NOW and t.start < first.start + 400 and t.end > first.start}
        minimal = _settle(nk, plan, od, NOW, disp)
        self.assertLessEqual(len(r.late_orders), len(_late(minimal, od)))

    def test_inputs_not_mutated_and_bad_input_rejected(self):
        os_, od, plan = scenario()
        before = copy.deepcopy(plan.to_dict())
        recover_from_downtime(K, plan, od, NOW, "oven", 0, NOW + 60, NOW + 200)
        self.assertEqual(plan.to_dict(), before)
        self.assertEqual(K.downtimes, [])
        for args in (("oven", 0, NOW + 100, NOW + 50), ("oven", 0, NOW - 500, NOW - 10), ("oven", 9, NOW, NOW + 60),
                     ("toaster", 0, NOW, NOW + 60)):
            with self.assertRaises(ValidationError):
                recover_from_downtime(K, plan, od, NOW, *args)


if __name__ == "__main__":
    unittest.main()
