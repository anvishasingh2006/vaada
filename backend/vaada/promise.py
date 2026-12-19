"""Promise engine: ACCEPT / COUNTER_OFFER / DECLINE with Monte Carlo on-time confidence.

Existing commitments are frozen. The new order is inserted into the gaps (or into spare
oven capacity of future runs). A promise is made only if the Wilson lower bound of the
on-time probability reaches the target AND no committed order's confidence drops by more
than impact_tolerance (below the level it already had, capped at the target).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional

from .errors import PlanningError
from .models import Kitchen, Order, Plan
from .montecarlo import OrderConfidence, simulate
from .planner import plan_orders

ACCEPT, COUNTER, DECLINE = "ACCEPT", "COUNTER_OFFER", "DECLINE"


@dataclass(frozen=True)
class PromiseConfig:
    target_confidence: float = 0.90
    n_samples: int = 2000
    n_screen: int = 400
    seed: int = 7
    z: float = 1.96
    impact_tolerance: float = 0.03
    max_counter_minutes: int = 72 * 60
    max_full_evals: int = 10
    lookahead: bool = True
    batching: bool = True


@dataclass
class Decision:
    action: str
    requested_due: int
    offered_due: Optional[int]
    reason: str
    confidence: Optional[OrderConfidence] = None
    nominal_ready: Optional[int] = None
    plan: Optional[Plan] = None
    impact: List[dict] = None

    def to_dict(self):
        c = self.confidence
        return {"action": self.action, "requested_due": self.requested_due, "offered_due": self.offered_due,
                "reason": self.reason, "nominal_ready": self.nominal_ready,
                "confidence": None if c is None else {"p": c.p, "lower": c.lo, "upper": c.hi, "n": c.n},
                "impact": self.impact or []}


def _candidates(due, cfg):
    yield due
    t = 0
    while t < cfg.max_counter_minutes:
        t += 30 if t < 360 else 60
        yield due + t


def _impact(before: Dict[str, OrderConfidence], after: Dict[str, OrderConfidence], cfg):
    rows, ok = [], True
    for oid, b in before.items():
        a = after.get(oid)
        if a is None:
            continue
        floor = min(cfg.target_confidence, b.p) - cfg.impact_tolerance
        if a.p + 1e-12 < floor:
            ok = False
        if abs(a.p - b.p) > 0.005:
            rows.append({"order_id": oid, "before": b.p, "after": a.p})
    return ok, rows


def decide(kitchen: Kitchen, committed_plan: Plan, committed_orders: Dict[str, Order], request: Order,
           now: int, cfg: PromiseConfig = PromiseConfig(), *, allow_counter=True) -> Decision:
    request.validate_against(kitchen)
    if request.due <= now:
        return Decision(DECLINE, request.due, None, "requested due time is not in the future", impact=[])
    before = simulate(committed_plan, kitchen, committed_orders, cfg.n_samples, cfg.seed, cfg.z) \
        if committed_orders else {}
    full_evals, last_reason = 0, "no feasible slot"
    for cand_due in _candidates(request.due, cfg):
        if cand_due != request.due and not allow_counter:
            break
        order = replace(request, due=cand_due)
        try:
            plan = plan_orders(kitchen, [order], now, committed_plan, batching=cfg.batching,
                               lookahead=cfg.lookahead)
        except PlanningError as e:
            last_reason = str(e)
            continue
        ready = plan.order_ready[order.id]
        if ready + order.delivery_min > cand_due:
            last_reason = f"capacity: earliest nominal delivery is {ready + order.delivery_min - cand_due} min late"
            continue
        orders_all = dict(committed_orders)
        orders_all[order.id] = order
        screen = simulate(plan, kitchen, orders_all, cfg.n_screen, cfg.seed, cfg.z)
        if screen[order.id].p < cfg.target_confidence - 0.05:
            last_reason = f"confidence too low ({screen[order.id].p:.2f} in screening)"
            continue
        if full_evals >= cfg.max_full_evals:
            last_reason = f"search budget exhausted before a confident slot was found; last blocker: {last_reason}"
            break
        full_evals += 1
        after = simulate(plan, kitchen, orders_all, cfg.n_samples, cfg.seed, cfg.z)
        conf = after[order.id]
        impact_ok, impact = _impact(before, after, cfg)
        if conf.lo < cfg.target_confidence:
            last_reason = f"confidence too low (lower bound {conf.lo:.2f} < {cfg.target_confidence:.2f})"
            continue
        if not impact_ok:
            last_reason = "accepting would put existing promises at risk"
            continue
        if cand_due == request.due:
            return Decision(ACCEPT, request.due, cand_due, "fits capacity with sufficient confidence",
                            conf, ready, plan, impact)
        return Decision(COUNTER, request.due, cand_due,
                        f"requested time cannot be promised safely; earliest safe slot is +{cand_due - request.due} min",
                        conf, ready, plan, impact)
    return Decision(DECLINE, request.due, None, last_reason, None, None, None, [])
