"""Monte Carlo replay of a fixed plan under duration uncertainty.

Model (stated assumptions, see README):
* every task duration = nominal * LogNormal(mean 1, sigma per stage), independent;
* tasks keep their planned machine and order, never start before their planned start,
  and start when dependencies and the machine's previous task have finished;
* a task that would overlap a downtime window restarts after the window;
* shifts are soft: overrunning a shift is allowed and counted as overtime;
* delivery time = delivery_min * LogNormal(sigma_delivery).
"""
from __future__ import annotations

import math
import random
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Dict

from .models import Kitchen, Order, Plan
from .timeutil import merge_intervals, outside_shift_windows


@dataclass(frozen=True)
class OrderConfidence:
    n_on_time: int
    n: int
    p: float
    lo: float
    hi: float


def wilson(k, n, z=1.96):
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


class Compiled:
    def __init__(self, plan: Plan, kitchen: Kitchen, orders: Dict[str, Order]):
        self.kitchen = kitchen
        ts = sorted(plan.tasks.values(), key=lambda t: (t.start, t.end, t.id))
        self.n = len(ts)
        self.ids = [t.id for t in ts]
        idx = {t.id: i for i, t in enumerate(ts)}
        last = {}
        self.start, self.nom, self.sig, self.deps, self.pred, self.downs, self.res = [], [], [], [], [], [], []
        for i, t in enumerate(ts):
            key = (t.resource_kind, t.resource_idx)
            self.res.append(key)
            self.pred.append(last.get(key, -1))
            last[key] = i
            self.start.append(float(t.start))
            self.nom.append(float(t.duration))
            self.sig.append(kitchen.sigma.get(t.kind, 0.0))
            self.deps.append([idx[d] for d in t.deps])
            self.downs.append(sorted((d.start, d.end) for d in kitchen.downtimes
                                     if d.kind == key[0] and d.index == key[1]))
        self.orders = []  # (order_id, pack_idx, due, delivery)
        for oid, o in orders.items():
            if f"pack:{oid}" in idx:
                self.orders.append((oid, idx[f"pack:{oid}"], o.due, o.delivery_min))
        self.sig_delivery = kitchen.sigma.get("delivery", 0.0)
        self._outside = {}
        if ts:
            lo, hi = min(t.start for t in ts) - 1440, max(t.end for t in ts) + 4 * 1440
            for k in ("oven", "rack", "decorator", "packer"):
                w = merge_intervals(outside_shift_windows(kitchen.shifts.get(k), kitchen.tz_offset_min, lo, hi))
                self._outside[k] = ([a for a, _ in w], [b for _, b in w])

    def _overtime(self, s, e, kind):
        starts, ends = self._outside.get(kind, ([], []))
        if not starts:
            return 0.0
        i = bisect_right(ends, s)
        tot = 0.0
        while i < len(starts) and starts[i] < e:
            tot += max(0.0, min(e, ends[i]) - max(s, starts[i]))
            i += 1
        return tot

    def sample_task_ends(self, rng: random.Random):
        """Diagnostic: sampled end time of every task in one world, keyed by task id."""
        ends, _ = self._sample(rng, False)
        return dict(zip(self.ids, ends))

    def run_once(self, rng: random.Random, overtime=False):
        """One sampled world. Returns ({order_id: delivered_time}, overtime_minutes)."""
        ends, ot = self._sample(rng, overtime)
        sg = self.sig_delivery
        gauss, exp = rng.gauss, math.exp
        out = {}
        for oid, pi, due, deliv in self.orders:
            d = deliv * exp(sg * gauss(0.0, 1.0) - 0.5 * sg * sg) if sg > 0 and deliv else deliv
            out[oid] = ends[pi] + d
        return out, ot

    def _sample(self, rng: random.Random, overtime):
        ends = [0.0] * self.n
        ot = 0.0
        gauss = rng.gauss
        exp = math.exp
        for i in range(self.n):
            t = self.start[i]
            for d in self.deps[i]:
                if ends[d] > t:
                    t = ends[d]
            p = self.pred[i]
            if p >= 0 and ends[p] > t:
                t = ends[p]
            sg = self.sig[i]
            dur = self.nom[i] * exp(sg * gauss(0.0, 1.0) - 0.5 * sg * sg) if sg > 0 else self.nom[i]
            for ds, de in self.downs[i]:
                if t < de and t + dur > ds:
                    t = de
            ends[i] = t + dur
            if overtime:
                ot += self._overtime(t, t + dur, self.res[i][0])
        return ends, ot


def simulate(plan: Plan, kitchen: Kitchen, orders: Dict[str, Order], n: int = 2000, seed: int = 7,
             z: float = 1.96) -> Dict[str, OrderConfidence]:
    """P(order delivered by its due time) for every planned order, with Wilson intervals."""
    if n < 1:
        raise ValueError("n must be >= 1")
    c = Compiled(plan, kitchen, orders)
    rng = random.Random(seed)
    due = {oid: d for oid, _, d, _ in c.orders}
    hits = {oid: 0 for oid in due}
    for _ in range(n):
        delivered, _ = c.run_once(rng)
        for oid, t in delivered.items():
            if t <= due[oid]:
                hits[oid] += 1
    res = {}
    for oid, k in hits.items():
        lo, hi = wilson(k, n, z)
        res[oid] = OrderConfidence(k, n, k / n, lo, hi)
    return res
