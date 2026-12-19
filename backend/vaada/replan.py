"""Disruption recovery with minimal change to existing commitments.

Strategy A moves only tasks displaced by the disruption (plus any dependants whose
dependencies now finish too late). Strategy B releases every task that has not started and
re-inserts them by earliest due date. Both keep batches (runs) intact. The result with the
fewest late orders wins; ties go to the fewest moved tasks, then the least total lateness.
Tasks that already started are never moved unless the disruption interrupted them (they then
restart from scratch after the outage). The code decides the facts; wording is a template here
and may later be polished by a model without changing any fact.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List

from .errors import PlanningError, ValidationError
from .models import Downtime, Kitchen, Order, Plan
from .montecarlo import simulate
from .planner import _book_task, build_pools, validate_plan
from .timeutil import local_hhmm, to_iso

_RANK = {"bake": 0, "cool": 1, "decorate": 2, "pack": 3}


@dataclass
class ReplanResult:
    plan: Plan
    kitchen: Kitchen
    strategy: str
    moved: List[dict]
    facts: List[dict]
    late_orders: List[str]


def _order_due_of_task(plan, t, orders):
    if t.order_id:
        return orders[t.order_id].due
    run = plan.runs[t.run_id]
    return min((orders[o].due for o, _ in run.allocations if o in orders), default=10**12)


def _reinsert(kitchen, plan, orders, now, move_ids):
    new = copy.deepcopy(plan)
    horizon = max([t.end for t in plan.tasks.values()] + [now]) + 14 * 1440
    t0 = min([now] + [t.start for t in plan.tasks.values()]) - 1440
    pools = build_pools(kitchen, t0, horizon)
    for t in new.tasks.values():
        if t.id not in move_ids:
            _book_task(pools, t)
    placed = {tid for tid in new.tasks if tid not in move_ids}
    todo = {tid: new.tasks[tid] for tid in move_ids}
    orig_start = {tid: plan.tasks[tid].start for tid in move_ids}
    while todo:
        ready = [t for t in todo.values() if all(d in placed for d in t.deps)]
        if not ready:
            raise PlanningError("dependency cycle while re-planning")
        t = min(ready, key=lambda x: (_order_due_of_task(new, x, orders), orig_start[x.id], _RANK[x.kind], x.id))
        dur = plan.tasks[t.id].duration
        earliest = max([now] + [new.tasks[d].end for d in t.deps])
        if t.kind == "bake":
            run = new.runs[t.run_id]
            prod = kitchen.products[run.product]
            for oid, _ in run.allocations:
                if oid in orders:
                    earliest = max(earliest, orders[oid].due - prod.max_age_min - prod.bake_min)
        idx, start = pools[t.resource_kind].earliest(earliest, dur)
        t.resource_idx, t.start, t.end = idx, start, start + dur
        pools[t.resource_kind].book(idx, t.start, t.end)
        placed.add(t.id)
        del todo[t.id]
    for oid in list(new.order_ready):
        new.order_ready[oid] = new.tasks[f"pack:{oid}"].end
    return new


def _settle(kitchen, plan, orders, now, move_ids):
    """Reinsert, then pull in any frozen task whose dependency now ends after it starts."""
    move = set(move_ids)
    for _ in range(len(plan.tasks) + 1):
        new = _reinsert(kitchen, plan, orders, now, move)
        bad = {t.id for t in new.tasks.values() if t.id not in move
               and any(new.tasks[d].end > t.start for d in t.deps)}
        if not bad:
            return new
        move |= bad
    raise PlanningError("re-plan did not converge")


def _late(plan, orders):
    return {oid: plan.order_ready[oid] + o.delivery_min - o.due for oid, o in orders.items()
            if oid in plan.order_ready and plan.order_ready[oid] + o.delivery_min > o.due}


def _moved(old, new):
    rows = []
    for tid, t in new.tasks.items():
        o = old.tasks[tid]
        if (o.start, o.end, o.resource_idx) != (t.start, t.end, t.resource_idx):
            rows.append({"task": tid, "kind": t.kind, "order_id": t.order_id, "run_id": t.run_id,
                         "old": [o.start, o.end, o.resource_idx], "new": [t.start, t.end, t.resource_idx]})
    return rows


def recover_from_downtime(kitchen: Kitchen, plan: Plan, orders: Dict[str, Order], now: int, kind: str,
                          index: int, start: int, end: int, reason: str = "", target_confidence=0.9,
                          n_samples=1000, seed=7) -> ReplanResult:
    if end <= start or end <= now:
        raise ValidationError("downtime must end in the future and after it starts")
    new_kitchen = kitchen.with_downtime(Downtime(kind, index, start, end, reason))
    displaced = {t.id for t in plan.tasks.values()
                 if t.resource_kind == kind and t.resource_idx == index and t.end > now
                 and t.start < end and t.end > start}
    # interrupted tasks restart from scratch; tasks that already started elsewhere are untouched
    cand_a = _settle(new_kitchen, plan, orders, now, displaced)
    movable_all = {t.id for t in plan.tasks.values() if t.start >= now} | displaced
    cand_b = _settle(new_kitchen, plan, orders, now, movable_all)
    results = []
    for name, cand in (("minimal", cand_a), ("full-edd", cand_b)):
        issues = validate_plan(new_kitchen, cand, orders, now)
        if issues:
            continue
        late = _late(cand, orders)
        results.append(((len(late), len(_moved(plan, cand)), sum(late.values())), name, cand))
    if not results:
        raise PlanningError("no valid recovery plan could be produced")
    _, strategy, best = min(results, key=lambda r: r[0])
    moved = _moved(plan, best)
    late = _late(best, orders)
    before = simulate(plan, kitchen, orders, n_samples, seed)
    after = simulate(best, new_kitchen, orders, n_samples, seed)
    moved_orders = {m["order_id"] for m in moved if m["order_id"]}
    for m in moved:
        if m["run_id"]:
            moved_orders |= {o for o, _ in best.runs[m["run_id"]].allocations}
    facts = []
    for oid in sorted(moved_orders | set(late)):
        o = orders[oid]
        b, a = before.get(oid), after.get(oid)
        status = "late" if oid in late else ("at_risk" if a and a.lo < target_confidence else "on_track")
        ready = best.order_ready[oid]
        off = kitchen.tz_offset_min
        fact = {"order_id": oid, "customer": o.customer, "due": to_iso(o.due, off),
                "expected_ready": to_iso(ready, off), "delay_vs_old_plan_min": ready - plan.order_ready[oid],
                "status": status, "confidence_before": b.p if b else None, "confidence_after": a.p if a else None}
        if status == "late":
            fact["minutes_late"] = late[oid]
            text = (f"Hi {o.customer}, because of a kitchen equipment issue your order {oid} will be ready by "
                    f"{local_hhmm(ready + o.delivery_min, off)} instead of {local_hhmm(o.due, off)}. "
                    "Please reply to confirm a new time or cancel.")
        elif status == "at_risk":
            text = (f"Hi {o.customer}, your order {oid} is still planned for {local_hhmm(o.due, off)} "
                    "but timing is tight today; we will update you if that changes.")
        else:
            text = f"Hi {o.customer}, your order {oid} is on track for {local_hhmm(o.due, off)}."
        fact["suggested_message"] = text
        facts.append(fact)
    return ReplanResult(best, new_kitchen, strategy, moved, facts, sorted(late))
