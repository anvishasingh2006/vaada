"""Application service: request a promise, commit it safely under concurrency."""
from __future__ import annotations

from dataclasses import replace

from .errors import ValidationError, VersionConflict
from .models import Order
from .promise import ACCEPT, COUNTER, Decision, PromiseConfig, decide
from .store import Store


class VaadaService:
    def __init__(self, store: Store, cfg: PromiseConfig = PromiseConfig(), max_retries: int = 6):
        self.store, self.cfg, self.max_retries = store, cfg, max_retries

    def request_promise(self, kitchen_id: str, order: Order, request_id: str, now: int) -> dict:
        """Decide and, on ACCEPT, commit atomically. COUNTER_OFFER is returned without committing;
        call accept_counter() once the customer agrees."""
        if not request_id or len(request_id) > 100:
            raise ValidationError("request_id is required (max 100 chars)")
        prev = self.store.previous(kitchen_id, request_id)
        if prev is not None:
            return {**prev, "replayed": True}
        for _ in range(self.max_retries):
            snap = self.store.load(kitchen_id)
            if order.id in snap.orders:
                raise ValidationError(f"order id {order.id!r} already exists")
            d = decide(snap.kitchen, snap.plan, snap.orders, order, now, self.cfg)
            out = d.to_dict()
            if d.action != ACCEPT:
                return {**out, "committed": False, "version": snap.version}
            try:
                v = self.store.commit(kitchen_id, snap.version, replace(order, due=d.offered_due), d.plan,
                                      request_id, {**out, "committed": True})
                return {**out, "committed": True, "version": v}
            except VersionConflict:
                prev = self.store.previous(kitchen_id, request_id)
                if prev is not None:
                    return {**prev, "replayed": True}
                continue  # someone else committed first: recompute against the new plan
        raise VersionConflict("too much contention; please retry")

    def accept_counter(self, kitchen_id: str, order: Order, offered_due: int, request_id: str, now: int) -> dict:
        """Re-validate the counter-offer against the *current* plan, then commit if still safe."""
        res = self.request_promise(kitchen_id, replace(order, due=offered_due), request_id, now)
        return res
