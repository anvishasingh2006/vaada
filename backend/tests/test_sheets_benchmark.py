import unittest
from helpers import *
from vaada.benchmark import LABEL, run_benchmark
from vaada.planner import plan_orders
from vaada.sheets import prep_sheet, timeline


class Sheets(unittest.TestCase):
    def test_timeline_and_prep_sheet_cover_every_task_in_order(self):
        os_ = pressured(2, 15, 1.0); od = {o.id: o for o in os_}
        p = plan_orders(K, os_, NOW)
        tl = timeline(p, K, od)
        self.assertEqual(sum(len(v) for v in tl["lanes"].values()), len(p.tasks))
        self.assertTrue(all(k.startswith(("Oven", "Cooling", "Decorator", "Packer")) for k in tl["lanes"]))
        ps = prep_sheet(p, K, od)
        rows = [r for d in ps["days"] for r in d["rows"]]
        self.assertEqual(len(rows), len(p.tasks))
        for d in ps["days"]:
            times = [r["time"] for r in d["rows"]]
            self.assertEqual(times, sorted(times))
        for o in os_:
            self.assertIn(o.id, ps["text"])
        self.assertIn("Bake", ps["text"]); self.assertIn("Pack order", ps["text"])


class Benchmark(unittest.TestCase):
    def test_labelled_simulation_is_deterministic_and_sane(self):
        kw = dict(days=2, n_orders=18, worlds=15, seed=5, congestion=0.45)
        a, b = run_benchmark(**kw), run_benchmark(**kw)
        self.assertEqual(a["summary"], b["summary"])
        self.assertIn("SIMULATION", a["label"]); self.assertEqual(a["label"], LABEL)
        s = a["summary"]
        self.assertEqual(s["fifo"]["accept_rate"], 1.0)               # FIFO accepts everything by design
        for p in s.values():
            self.assertTrue(0 <= p["on_time_rate_of_accepted"] <= 1)
            self.assertLessEqual(p["accepted"], p["offered"])
            self.assertGreaterEqual(p["expected_overtime_min"], 0)
        # regression on fixed seeds: promising without checking gets more late orders than confidence-checked promising
        self.assertGreater(s["fifo"]["expected_late_orders"], s["vaada"]["expected_late_orders"])


if __name__ == "__main__":
    unittest.main()
