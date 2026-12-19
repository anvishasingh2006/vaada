"""End-to-end local demo of the Vaada core. Run:  python demo.py

The chat-extraction step uses a scripted stand-in for the model (clearly marked below) because
this demo runs offline; real Bedrock is only reachable through vaada.extraction.BedrockClient.
"""
import json
import sys

from vaada.benchmark import run_benchmark
from vaada.demo_data import default_kitchen
from vaada.extraction import confirm, extract_orders
from vaada.models import Order
from vaada.planner import plan_orders
from vaada.promise import PromiseConfig
from vaada.replan import recover_from_downtime
from vaada.service import VaadaService
from vaada.sheets import prep_sheet
from vaada.store import InMemoryStore
from vaada.timeutil import local_hhmm, parse_iso, to_iso

NOW = parse_iso("2026-12-22T06:00:00+05:30")
CHAT = ("Meera: Need 2 plum cake 1kg for 2026-12-22 18:00 +05:30\n"
        "Rohit: 24 vanilla cupcake by 2026-12-22 17:00 +05:30\n"
        "Anu: a dozen cookies sometime tomorrow")


class ScriptedStandInLLM:  # OFFLINE STAND-IN, not Bedrock
    def complete(self, system, user):
        return json.dumps({"orders": [
            {"customer": "Meera", "items": [{"product_text": "plum cake 1kg", "quantity": 2}], "due_iso": "2026-12-22T18:00:00+05:30",
             "due_text": None, "notes": None, "source_excerpt": "Need 2 plum cake 1kg for 2026-12-22 18:00 +05:30"},
            {"customer": "Rohit", "items": [{"product_text": "vanilla cupcake", "quantity": 24}], "due_iso": "2026-12-22T17:00:00+05:30",
             "due_text": None, "notes": None, "source_excerpt": "24 vanilla cupcake by 2026-12-22 17:00 +05:30"},
            {"customer": "Anu", "items": [{"product_text": "cookies", "quantity": 12}], "due_iso": None,
             "due_text": "tomorrow", "notes": None, "source_excerpt": "a dozen cookies sometime tomorrow"}]})


def main():
    k = default_kitchen()
    print("1) EXTRACTION (offline stand-in model; schema + literal-evidence checks are real)")
    ex = extract_orders(CHAT, k, ScriptedStandInLLM())
    for e in ex.orders:
        print(f"   [{e.status}] {e.customer}: {e.items} issues={e.issues}")
    orders = confirm(ex, [{"index": 0, "action": "confirm"}, {"index": 1, "action": "confirm"},
                          {"index": 2, "action": "confirm", "edits": {"items": [{"product": "cookie box", "qty": 2}],
                                                                       "due": "2026-12-23T12:00:00+05:30"}}], k, "demo", NOW)
    store = InMemoryStore(); store.save_kitchen("home", k)
    svc = VaadaService(store, PromiseConfig())
    print("\n2) PROMISES")
    for i, o in enumerate(orders):
        r = svc.request_promise("home", o, f"req-{i}", NOW)
        c = r["confidence"]
        print(f"   {o.id}: {r['action']:<13} confidence p={c['p']:.3f} lower={c['lower']:.3f}" if c else f"   {o.id}: {r['action']} ({r['reason']})")
    heavy = Order.from_dict({"id": "late-request", "customer": "Neha", "items": [{"product": "chocolate truffle cake 1kg", "qty": 6}],
                             "due": "2026-12-22T11:00:00+05:30"})
    r = svc.request_promise("home", heavy, "req-heavy", NOW)
    print(f"   {heavy.id}: {r['action']} -> {r['reason']}" + (f"; offered {to_iso(r['offered_due'], 330)}" if r["offered_due"] else ""))
    snap = store.load("home")
    print("\n3) PREP SHEET (first lines)")
    print("\n".join(prep_sheet(snap.plan, k, snap.orders)["text"].splitlines()[:8]))
    first_bake = min((t for t in snap.plan.tasks.values() if t.kind == "bake"), key=lambda t: t.start)
    print("\n4) DISRUPTION: oven down for 3h starting at the first bake")
    rec = recover_from_downtime(k, snap.plan, snap.orders, NOW, "oven", 0, first_bake.start, first_bake.start + 180, "oven down")
    print(f"   strategy={rec.strategy}, tasks moved={len(rec.moved)}, late orders={rec.late_orders}")
    for f in rec.facts[:3]:
        print(f"   {f['order_id']}: {f['status']} - {f['suggested_message']}")
    print("\n5) BENCHMARK (SIMULATION)")
    b = run_benchmark(days=3, n_orders=30, worlds=30, congestion=0.45)
    print("  ", b["label"])
    for p, s in b["summary"].items():
        print(f"   {p:<7} accepted={s['accepted']:.1f}/{s['offered']:.0f} on-time={s['on_time_rate_of_accepted']:.3f} "
              f"revenue={s['expected_revenue']:.0f} late={s['expected_late_orders']:.2f} overtime={s['expected_overtime_min']:.1f}min")


if __name__ == "__main__":
    sys.exit(main())
