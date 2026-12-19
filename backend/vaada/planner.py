"""Heuristic scheduler: earliest-due-date with oven batching and look-ahead.

Pipeline per order item: bake (batchable, oven) -> cool (rack) -> decorate (decorator);
per order: pack (packer) after every item is ready. Every produced plan is re-checked by
validate_plan(); an invalid plan raises PlanningError and is never returned.
"""
from __future__ import annotations

import copy
import math
from collections import defaultdict
from typing import Dict, Optional

from .errors import PlanningError, ValidationError
from .models import KINDS, TASK_RESOURCE, Kitchen, Order, Plan, Run, Task
from .resources import Pool, Timeline
from .timeutil import merge_intervals, outside_shift_windows

HORIZON_DAYS = 21


def dec_dur(prod, qty):
    return math.ceil(prod.decorate_min_per_unit * qty - 1e-9)


def pack_dur(kitchen, units):
    return max(1, math.ceil(kitchen.pack_base_min + kitchen.pack_per_unit_min * units - 1e-9))


def blocked_windows(kitchen, kind, idx, t0, t1):
    win = list(outside_shift_windows(kitchen.shifts.get(kind), kitchen.tz_offset_min, t0, t1))
    win += [(d.start, d.end) for d in kitchen.downtimes if d.kind == kind and d.index == idx]
    return merge_intervals(win)


def build_pools(kitchen, t0, t1) -> Dict[str, Pool]:
    return {k: Pool([Timeline(blocked_windows(kitchen, k, i, t0, t1)) for i in range(kitchen.count(k))], t1)
            for k in KINDS}


def _book_task(pools, t):
    pools[t.resource_kind].book(t.resource_idx, t.start, t.end)


def _next_run_number(plan):
    nums = [int(r[4:]) for r in plan.runs if r.startswith("run-") and r[4:].isdigit()]
    return max(nums, default=0) + 1


def plan_orders(kitchen: Kitchen, orders, now: int, base: Optional[Plan] = None, *, batching=True,
                lookahead=True, order_policy="edd", horizon_days=HORIZON_DAYS,
                lookahead_slack_min=60) -> Plan:
    kitchen.validate()
    if order_policy not in ("edd", "fifo"):
        raise ValidationError("order_policy must be 'edd' or 'fifo'")
    plan = copy.deepcopy(base) if base else Plan()
    known = set(plan.order_ready)
    seen = set()
    for o in orders:
        o.validate_against(kitchen)
        if o.id in known or o.id in seen:
            raise ValidationError(f"duplicate order id {o.id!r}")
        seen.add(o.id)

    t0 = min([now] + [t.start for t in plan.tasks.values()]) - 1440
    t1 = max([now + horizon_days * 1440] + [t.end + 1440 for t in plan.tasks.values()])
    pools = build_pools(kitchen, t0, t1)
    for t in plan.tasks.values():
        _book_task(pools, t)

    key = (lambda o: (o.due, o.id)) if order_policy == "edd" else (lambda o: (o.created, o.id))
    todo = sorted(orders, key=key)
    alloc = defaultdict(list)  # (order, product) -> [(run_id, units)]
    for r in plan.runs.values():
        for oid, u in r.allocations:
            alloc[(oid, r.product)].append((r.id, u))
    pending = {}
    for o in todo:
        for it in o.items:
            pending[(o.id, it.product)] = it.qty - sum(u for _, u in alloc[(o.id, it.product)])
    counter = _next_run_number(plan)

    def est_new_run_ready(prod, due):
        try:
            release = max(now, due - prod.max_age_min - prod.bake_min)
            _, bs = pools["oven"].earliest(release, prod.bake_min)
            be = bs + prod.bake_min
            if prod.cool_min:
                _, cs = pools["rack"].earliest(be, prod.cool_min)
                return cs + prod.cool_min
            return be
        except PlanningError:
            return math.inf

    def fits_timing(run_ready, prod, qty, o):
        return run_ready + dec_dur(prod, qty) + kitchen.pack_base_min + o.delivery_min <= o.due

    def join_candidates(prod, o):
        out = []
        for r in plan.runs.values():
            if r.product != prod.name or r.capacity - r.used <= 0:
                continue
            bt = plan.tasks[r.bake_task]
            if bt.start < now or bt.end < o.due - prod.max_age_min:
                continue
            out.append((plan.run_ready(r.id), r.id))
        return sorted(out)

    def add_alloc(run, oid, units):
        for a in run.allocations:
            if a[0] == oid:
                a[1] += units
                break
        else:
            run.allocations.append([oid, units])
        alloc[(oid, run.product)].append((run.id, units))

    for pos, o in enumerate(todo):
        for it in o.items:
            prod = kitchen.products[it.product]
            k = (o.id, it.product)
            while pending[k] > 0:
                chosen = None
                if batching:
                    cands = join_candidates(prod, o)
                    ontime = [c for c in cands if fits_timing(c[0], prod, pending[k], o)]
                    if ontime:
                        chosen = ontime[0][1]
                    elif cands and cands[0][0] <= est_new_run_ready(prod, o.due):
                        chosen = cands[0][1]
                if chosen is not None:
                    run = plan.runs[chosen]
                    take = min(run.capacity - run.used, pending[k])
                    add_alloc(run, o.id, take)
                    pending[k] -= take
                    continue
                # create a new bake run
                rid = f"run-{counter}"
                counter += 1
                release = max(now, o.due - prod.max_age_min - prod.bake_min)
                if lookahead and min(pending[k], kitchen.trays_per_oven * prod.units_per_tray) < \
                        kitchen.trays_per_oven * prod.units_per_tray:
                    release = _delay_for_lookahead(release, o, prod, pending[k], todo[pos + 1:], pending, pools,
                                                   kitchen, fits_timing, lookahead_slack_min)
                oi, bs = pools["oven"].earliest(release, prod.bake_min)
                be = bs + prod.bake_min
                bake = Task(f"bake:{rid}", "bake", oi, bs, be, (), None, rid, prod.name)
                _book_task(pools, bake)
                plan.tasks[bake.id] = bake
                cool = None
                if prod.cool_min:
                    ri, cs = pools["rack"].earliest(be, prod.cool_min)
                    cool = Task(f"cool:{rid}", "cool", ri, cs, cs + prod.cool_min, (bake.id,), None, rid, prod.name)
                    _book_task(pools, cool)
                    plan.tasks[cool.id] = cool
                cap = kitchen.trays_per_oven * prod.units_per_tray
                run = Run(rid, prod.name, cap, bake.id, cool.id if cool else None, [])
                plan.runs[rid] = run
                take = min(cap, pending[k])
                add_alloc(run, o.id, take)
                pending[k] -= take
                if lookahead and run.used < cap:
                    for o2 in todo[pos + 1:]:
                        k2 = (o2.id, prod.name)
                        if k2 not in pending or pending[k2] <= 0 or run.used >= cap:
                            continue
                        if be < o2.due - prod.max_age_min:
                            continue
                        if not fits_timing(plan.run_ready(rid), prod, pending[k2], o2):
                            continue
                        t2 = min(cap - run.used, pending[k2])
                        add_alloc(run, o2.id, t2)
                        pending[k2] -= t2
        # decorate + pack for this order
        dec_ids, ready_all = [], now
        for it in o.items:
            prod = kitchen.products[it.product]
            rids = [rid for rid, _ in alloc[(o.id, it.product)]]
            ready = max(plan.run_ready(r) for r in rids)
            end_ids = tuple(plan.runs[r].end_task for r in rids)
            dd = dec_dur(prod, it.qty)
            if dd > 0:
                di, ds = pools["decorator"].earliest(ready, dd)
                t = Task(f"dec:{o.id}:{prod.name}", "decorate", di, ds, ds + dd, end_ids, o.id, None, prod.name)
                _book_task(pools, t)
                plan.tasks[t.id] = t
                dec_ids.append(t.id)
                ready = t.end
            else:
                dec_ids.extend(end_ids)
            ready_all = max(ready_all, ready)
        pdur = pack_dur(kitchen, o.total_units)
        pi, ps = pools["packer"].earliest(ready_all, pdur)
        pk = Task(f"pack:{o.id}", "pack", pi, ps, ps + pdur, tuple(dict.fromkeys(dec_ids)), o.id)
        _book_task(pools, pk)
        plan.tasks[pk.id] = pk
        plan.order_ready[o.id] = pk.end

    all_orders = {o.id: o for o in orders}
    issues = validate_plan(kitchen, plan, all_orders, now)
    if issues:
        raise PlanningError("internal plan validation failed: " + "; ".join(issues[:5]))
    return plan


def _delay_for_lookahead(release, o, prod, qty, later, pending, pools, kitchen, fits_timing, slack):
    """Look-ahead: if a later order of the same product is blocked from sharing this run only
    because the run would finish too early for its freshness window, delay the bake (inside this
    order's own slack, keeping `slack` minutes spare) so one oven run can serve both."""
    for o2 in later:
        if pending.get((o2.id, prod.name), 0) <= 0:
            continue
        delayed = o2.due - prod.max_age_min - prod.bake_min
        if delayed <= release:
            continue  # already eligible without delaying
        try:
            _, bs = pools["oven"].earliest(delayed, prod.bake_min)
            be = bs + prod.bake_min
            ready = pools["rack"].earliest(be, prod.cool_min)[1] + prod.cool_min if prod.cool_min else be
        except PlanningError:
            return release
        # this order must still finish with `slack` minutes to spare after the delay
        if fits_timing(ready + slack, prod, qty, o):
            return delayed
        return release  # earliest-due blocked order decides; later ones are due even later
    return release


def validate_plan(kitchen: Kitchen, plan: Plan, orders: Dict[str, Order], now: int):
    """Return a list of invariant violations (empty list means the plan is valid)."""
    issues = []
    by_res = defaultdict(list)
    for t in plan.tasks.values():
        if t.end <= t.start:
            issues.append(f"{t.id}: non-positive duration")
        if t.kind not in TASK_RESOURCE:
            issues.append(f"{t.id}: unknown kind")
            continue
        if not 0 <= t.resource_idx < kitchen.count(t.resource_kind):
            issues.append(f"{t.id}: unknown machine")
            continue
        by_res[(t.resource_kind, t.resource_idx)].append(t)
        for d in t.deps:
            dt = plan.tasks.get(d)
            if dt is None:
                issues.append(f"{t.id}: missing dependency {d}")
            elif t.start < dt.end:
                issues.append(f"{t.id}: starts before dependency {d} ends")
    for (kind, idx), ts in by_res.items():
        ts.sort(key=lambda t: (t.start, t.end))
        for a, b in zip(ts, ts[1:]):
            if b.start < a.end:
                issues.append(f"double booking on {kind}-{idx}: {a.id} / {b.id}")
        lo, hi = min(t.start for t in ts) - 1440, max(t.end for t in ts) + 1440
        for (ws, we) in blocked_windows(kitchen, kind, idx, lo, hi):
            for t in ts:
                if t.end > now and t.start < we and t.end > ws:
                    issues.append(f"{t.id} runs outside working hours or during downtime on {kind}-{idx}")
    for r in plan.runs.values():
        if r.used > r.capacity:
            issues.append(f"{r.id}: over capacity")
        if r.bake_task not in plan.tasks or (r.cool_task and r.cool_task not in plan.tasks):
            issues.append(f"{r.id}: missing task")
    for oid, o in orders.items():
        if oid not in plan.order_ready:
            continue
        for it in o.items:
            prod = kitchen.products.get(it.product)
            got = sum(u for r in plan.runs.values() if r.product == it.product for a, u in r.allocations if a == oid)
            if got != it.qty:
                issues.append(f"{oid}/{it.product}: allocated {got} of {it.qty}")
            if prod is None:
                continue
            for r in plan.runs.values():
                if r.product == it.product and any(a == oid for a, _ in r.allocations):
                    if plan.tasks[r.bake_task].end < o.due - prod.max_age_min:
                        issues.append(f"{oid}: baked too early for freshness")
        pk = plan.tasks.get(f"pack:{oid}")
        if pk is None or pk.end != plan.order_ready[oid]:
            issues.append(f"{oid}: pack task / ready time mismatch")
    return issues
