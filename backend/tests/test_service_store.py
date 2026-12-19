import threading
import unittest
from dataclasses import replace
from helpers import *
from vaada.errors import ValidationError, VersionConflict
from vaada.models import Kitchen, Plan
from vaada.planner import validate_plan
from vaada.promise import ACCEPT, COUNTER, DECLINE, PromiseConfig
from vaada.service import VaadaService
from vaada.store import InMemoryStore

TRUFFLE = "chocolate truffle cake 1kg"


def fresh(max_retries=40):
    st = InMemoryStore(); st.save_kitchen("k", K)
    return st, VaadaService(st, PromiseConfig(n_samples=600, n_screen=200), max_retries)


class StoreSemantics(unittest.TestCase):
    def test_stale_commit_is_rejected_and_state_unchanged(self):
        st, svc = fresh()
        a, b = st.load("k"), st.load("k")
        o1, o2 = mk("o1", "cookie box", 1, at("20:00")), mk("o2", "cookie box", 1, at("20:00"))
        from vaada.planner import plan_orders
        st.commit("k", a.version, o1, plan_orders(K, [o1], NOW), "r1", {})
        with self.assertRaises(VersionConflict):
            st.commit("k", b.version, o2, plan_orders(K, [o2], NOW), "r2", {})
        snap = st.load("k")
        self.assertEqual((snap.version, list(snap.orders)), (1, ["o1"]))

    def test_store_commit_is_idempotent_per_request_id_even_with_stale_version(self):
        st, svc = fresh()
        from vaada.planner import plan_orders
        o1 = mk("o1", "cookie box", 1, at("20:00"))
        plan = plan_orders(K, [o1], NOW)
        v = st.commit("k", 0, o1, plan, "same", {"x": 1})
        again = st.commit("k", 0, o1, plan, "same", {"x": 1})      # replay with the old expected version
        self.assertEqual((v, again, st.load("k").version), (1, 1, 1))
        self.assertEqual(st.previous("k", "same"), {"x": 1})
        self.assertIsNone(st.previous("k", "other"))

    def test_snapshots_are_isolated_copies(self):
        st, svc = fresh()
        svc.request_promise("k", mk("o1", "cookie box", 1, at("20:00")), "r1", NOW)
        s = st.load("k"); s.orders.clear(); s.plan.tasks.clear()
        s2 = st.load("k")
        self.assertEqual(len(s2.orders), 1); self.assertTrue(s2.plan.tasks)


class Service(unittest.TestCase):
    def test_accept_commits_and_replay_is_idempotent(self):
        st, svc = fresh()
        o = mk("o1", "cookie box", 2, at("20:00"))
        r1 = svc.request_promise("k", o, "req-1", NOW)
        self.assertEqual((r1["action"], r1["committed"], r1["version"]), (ACCEPT, True, 1))
        r2 = svc.request_promise("k", o, "req-1", NOW)
        self.assertTrue(r2["replayed"]); self.assertEqual(st.load("k").version, 1)
        with self.assertRaises(ValidationError):                       # same order id, new request id
            svc.request_promise("k", o, "req-2", NOW)
        with self.assertRaises(ValidationError):
            svc.request_promise("k", mk("o9", "cookie box", 1, at("20:00")), "", NOW)

    def test_counter_and_decline_do_not_commit_then_counter_can_be_accepted(self):
        st, svc = fresh()
        for i in range(4):
            svc.request_promise("k", mk(f"c{i}", TRUFFLE, 2, at("20:00")), f"seed-{i}", NOW)
        v = st.load("k").version
        want = mk("n", TRUFFLE, 1, at("09:00"))
        r = svc.request_promise("k", want, "ask-1", NOW)
        self.assertEqual((r["action"], r["committed"]), (COUNTER, False))
        d = svc.request_promise("k", mk("huge", TRUFFLE, 1000, at("20:00")), "ask-2", NOW)
        self.assertEqual((d["action"], d["committed"]), (DECLINE, False))
        self.assertEqual(st.load("k").version, v)
        ok = svc.accept_counter("k", want, r["offered_due"], "accept-1", NOW)
        self.assertEqual((ok["action"], ok["committed"]), (ACCEPT, True))
        snap = st.load("k")
        self.assertEqual(snap.orders["n"].due, r["offered_due"])
        self.assertEqual(validate_plan(K, snap.plan, snap.orders, NOW), [])

    def test_concurrent_requests_never_double_book(self):
        st, svc = fresh()
        n = 14
        reqs = [mk(f"p{i}", TRUFFLE if i % 2 else "cookie box", 2, at("19:00"), price=500.0) for i in range(n)]
        barrier, results, errors = threading.Barrier(n), {}, []

        def worker(o):
            barrier.wait()
            try:
                results[o.id] = svc.request_promise("k", o, f"req-{o.id}", NOW)
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

        ts = [threading.Thread(target=worker, args=(o,)) for o in reqs]
        [t.start() for t in ts]; [t.join(60) for t in ts]
        self.assertEqual(errors, [])
        self.assertEqual(len(results), n)
        snap = st.load("k")
        committed = [oid for oid, r in results.items() if r["committed"]]
        self.assertEqual(sorted(snap.orders), sorted(committed))
        self.assertEqual(snap.version, len(committed))                # exactly one version bump per commit
        self.assertEqual(validate_plan(K, snap.plan, snap.orders, NOW), [])   # no overlaps, all invariants hold
        for oid in committed:
            o = snap.orders[oid]
            self.assertLessEqual(snap.plan.order_ready[oid] + o.delivery_min, o.due)
        self.assertGreater(len(committed), 0)

    def test_contention_budget_exhaustion_raises_instead_of_failing_silently(self):
        st, svc = fresh(max_retries=1)
        orig = st.commit
        def always_conflict(*a, **k):
            raise VersionConflict("forced")
        st.commit = always_conflict
        with self.assertRaises(VersionConflict):
            svc.request_promise("k", mk("o", "cookie box", 1, at("20:00")), "r", NOW)
        st.commit = orig
        self.assertEqual(st.load("k").version, 0)


if __name__ == "__main__":
    unittest.main()
