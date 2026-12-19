import copy
import random
import unittest
from dataclasses import replace
from helpers import *
from vaada.models import Downtime, Kitchen
from vaada.montecarlo import Compiled, simulate, wilson
from vaada.planner import plan_orders


def tight(o, plan, delta=0):
    return replace(o, due=plan.order_ready[o.id] + o.delivery_min + delta)


class MonteCarlo(unittest.TestCase):
    def setUp(self):
        self.o = mk("t", "chocolate truffle cake 1kg", 2, at("23:00"))
        self.plan = plan_orders(K, [self.o], NOW)

    def test_wilson_reference_values(self):
        lo, hi = wilson(90, 100)
        self.assertAlmostEqual(lo, 0.8256, places=3)
        self.assertAlmostEqual(hi, 0.9448, places=3)
        self.assertEqual(wilson(0, 0), (0.0, 1.0))
        lo, hi = wilson(100, 100)
        self.assertLess(lo, 1.0); self.assertAlmostEqual(hi, 1.0, places=12)

    def test_zero_variance_is_deterministic_and_exact(self):
        k0 = copy.deepcopy(K); k0.sigma = {x: 0.0 for x in k0.sigma}
        ok = simulate(self.plan, k0, {"t": tight(self.o, self.plan)}, 50)["t"]
        late = simulate(self.plan, k0, {"t": tight(self.o, self.plan, -1)}, 50)["t"]
        self.assertEqual((ok.p, late.p), (1.0, 0.0))

    def test_same_seed_reproducible_and_probability_in_range(self):
        od = {"t": tight(self.o, self.plan)}
        a, b = simulate(self.plan, K, od, 500, seed=3), simulate(self.plan, K, od, 500, seed=3)
        self.assertEqual(a["t"], b["t"])
        self.assertTrue(0.0 < a["t"].p < 1.0)
        self.assertLessEqual(a["t"].lo, a["t"].p); self.assertLessEqual(a["t"].p, a["t"].hi)

    def test_more_slack_means_higher_confidence(self):
        ps = [simulate(self.plan, K, {"t": tight(self.o, self.plan, d)}, 1500)["t"].p for d in (-30, 0, 30, 90, 240)]
        self.assertEqual(ps, sorted(ps))
        self.assertLess(ps[0], 0.2); self.assertGreater(ps[-1], 0.99)

    def test_estimate_agrees_with_large_independent_run(self):
        od = {"t": tight(self.o, self.plan, 15)}
        small = simulate(self.plan, K, od, 2000, seed=1)["t"]
        truth = simulate(self.plan, K, od, 40000, seed=999)["t"]
        se = (0.25 / 2000) ** 0.5
        self.assertLess(abs(small.p - truth.p), 4 * se)
        self.assertLessEqual(small.lo, truth.p + 1e-9); self.assertGreaterEqual(small.hi, truth.p - 1e-9)

    def test_downtime_restarts_task_after_window(self):
        bake = next(t for t in self.plan.tasks.values() if t.kind == "bake")
        k2 = copy.deepcopy(K)
        k2.downtimes = [Downtime("oven", 0, bake.start - 1, bake.end + 600)]
        late = simulate(self.plan, k2, {"t": tight(self.o, self.plan, 120)}, 200)["t"]
        self.assertEqual(late.p, 0.0)  # cannot finish before the oven is repaired
        c = Compiled(self.plan, k2, {"t": self.o})
        delivered, _ = c.run_once(random.Random(1))
        self.assertGreater(delivered["t"], bake.end + 600)

    def test_overtime_only_when_work_overruns_shifts(self):
        os_ = pressured(4, 45)
        p = plan_orders(K, os_, NOW)
        od = {o.id: o for o in os_}
        k0 = copy.deepcopy(K); k0.sigma = {x: 0.0 for x in k0.sigma}
        _, ot0 = Compiled(p, k0, od).run_once(random.Random(1), overtime=True)
        self.assertEqual(ot0, 0.0)
        tot = sum(Compiled(p, K, od).run_once(random.Random(i), overtime=True)[1] for i in range(30))
        self.assertGreater(tot, 0.0)

    def test_tasks_on_one_machine_never_overlap_in_any_sampled_world(self):
        from collections import defaultdict
        os_ = pressured(6, 30)
        p = plan_orders(K, os_, NOW)
        c = Compiled(p, K, {o.id: o for o in os_})
        chains = defaultdict(list)
        for t in sorted(p.tasks.values(), key=lambda t: (t.start, t.end, t.id)):
            chains[(t.resource_kind, t.resource_idx)].append(t)
        for w in range(150):
            ends = c.sample_task_ends(random.Random(w))
            for ts in chains.values():
                for a, b in zip(ts, ts[1:]):
                    # b may only finish after a does, and must have run for its own (positive) duration
                    self.assertGreater(ends[b.id], ends[a.id], (w, a.id, b.id))
            for t in p.tasks.values():            # dependencies respected in every world
                for d in t.deps:
                    self.assertGreater(ends[t.id], ends[d])

    def test_empty_and_invalid_inputs(self):
        from vaada.models import Plan
        self.assertEqual(simulate(Plan(), K, {}, 10), {})
        with self.assertRaises(ValueError):
            simulate(self.plan, K, {"t": self.o}, 0)


if __name__ == "__main__":
    unittest.main()
