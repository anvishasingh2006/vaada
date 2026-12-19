"""SIMULATION ONLY. Policy benchmark on synthetic rush days.

Every number produced here comes from a model (synthetic orders, lognormal durations);
none of it is a measurement of real bakers. Results carry LABEL and must be displayed with it.

Policies (same kitchen, same constraints, same arrival stream):
  fifo   - accept everything, no batching, arrival order, no confidence check
  greedy - accept if the nominal plan meets the due time, batching on, no look-ahead, no Monte Carlo
  vaada  - batching + look-ahead + Monte Carlo confidence with counter-offers
Executed in a sampled world; a rush day is replayed with independent random durations.
"""
from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, replace
from typing import Dict, List

from .demo_data import generate_rush
from .errors import PlanningError
from .models import Kitchen, Order, Plan
from .montecarlo import Compiled
from .planner import plan_orders
from .promise import ACCEPT, COUNTER, PromiseConfig, decide

LABEL = "SIMULATION: synthetic rush days with modelled durations; not real-world measurements"


def _admit(policy, kitchen, plan, committed, o, now, cfg, counter_tolerance, rng):
    """Return (new_plan, order_as_committed | None)."""
    if policy == "fifo":
        try:
            return plan_orders(kitchen, [o], max(now, o.created), plan, batching=False, lookahead=False,
                               order_policy="fifo"), o
        except PlanningError:
            return plan, None
    if policy == "greedy":
        try:
            p = plan_orders(kitchen, [o], max(now, o.created), plan, batching=True, lookahead=False)
        except PlanningError:
            return plan, None
        return (p, o) if p.order_ready[o.id] + o.delivery_min <= o.due else (plan, None)
    d = decide(kitchen, plan, committed, o, max(now, o.created), cfg)
    if d.action == ACCEPT:
        return d.plan, o
    if d.action == COUNTER and d.offered_due - o.due <= counter_tolerance and rng.random() < 0.7:
        return d.plan, replace(o, due=d.offered_due)
    return plan, None


def run_policy(policy: str, kitchen: Kitchen, orders: List[Order], now: int, worlds: int, seed: int,
               cfg: PromiseConfig, counter_tolerance=6 * 60) -> Dict:
    rng = random.Random(seed)
    plan, committed, requested_due = Plan(), {}, {}
    for o in sorted(orders, key=lambda o: (o.created, o.id)):
        plan, got = _admit(policy, kitchen, plan, committed, o, now, cfg, counter_tolerance, rng)
        if got is not None:
            committed[got.id] = got
            requested_due[got.id] = o.due
    comp = Compiled(plan, kitchen, committed)
    on_time = revenue = overtime = 0.0
    n_late = 0
    for w in range(worlds):
        wr = random.Random(seed * 1000 + w)
        delivered, ot = comp.run_once(wr, overtime=True)
        overtime += ot
        for oid, t in delivered.items():
            if t <= committed[oid].due:
                on_time += 1
                revenue += committed[oid].price
            else:
                n_late += 1
    acc = len(committed)
    tot = acc * worlds
    return {"offered": len(orders), "accepted": acc, "accept_rate": acc / len(orders) if orders else 0.0,
            "on_time_rate_of_accepted": on_time / tot if tot else 1.0,
            "expected_revenue": revenue / worlds, "expected_overtime_min": overtime / worlds,
            "expected_late_orders": n_late / worlds}


def run_benchmark(days: int = 5, n_orders: int = 30, worlds: int = 40, seed: int = 11, kitchen: Kitchen = None,
                  cfg: PromiseConfig = None, congestion: float = 1.0) -> Dict:
    from .demo_data import default_kitchen
    from .timeutil import parse_iso
    kitchen = kitchen or default_kitchen()
    cfg = cfg or PromiseConfig(n_samples=400, n_screen=200)
    now = parse_iso("2026-12-22T06:00:00+05:30")
    per_policy = {p: [] for p in ("fifo", "greedy", "vaada")}
    for day in range(days):
        orders = generate_rush(seed * 100 + day, n_orders, now, span_days=2)
        # congestion < 1 compresses due windows (more pressure)
        orders = [replace(o, due=o.created + int((o.due - o.created) * congestion) // 30 * 30) for o in orders]
        for p in per_policy:
            per_policy[p].append(run_policy(p, kitchen, orders, now, worlds, seed + day, cfg))
    summary = {}
    for p, rows in per_policy.items():
        summary[p] = {k: statistics.fmean(r[k] for r in rows) for k in rows[0]}
    return {"label": LABEL, "days": days, "orders_per_day": n_orders, "worlds_per_day": worlds,
            "target_confidence": cfg.target_confidence, "summary": summary, "per_day": per_policy}
