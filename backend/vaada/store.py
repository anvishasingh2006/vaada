"""Storage interface plus an in-memory implementation with the same commit semantics the
DynamoDB implementation must provide: a commit succeeds only if the kitchen's version still
equals the version the decision was computed against (optimistic concurrency), and request ids
make commits idempotent."""
from __future__ import annotations

import copy
import threading
from dataclasses import dataclass, field
from typing import Dict, Optional, Protocol

from .errors import VersionConflict
from .models import Kitchen, Order, Plan


@dataclass
class Snapshot:
    version: int
    kitchen: Kitchen
    orders: Dict[str, Order]
    plan: Plan


class Store(Protocol):
    def load(self, kitchen_id: str) -> Snapshot: ...
    def commit(self, kitchen_id: str, expected_version: int, order: Order, plan: Plan,
               request_id: str, decision: dict) -> int: ...
    def previous(self, kitchen_id: str, request_id: str) -> Optional[dict]: ...
    def save_kitchen(self, kitchen_id: str, kitchen: Kitchen) -> None: ...


@dataclass
class _K:
    kitchen: Kitchen
    version: int = 0
    orders: Dict[str, Order] = field(default_factory=dict)
    plan: Plan = field(default_factory=Plan)
    requests: Dict[str, dict] = field(default_factory=dict)


class InMemoryStore:
    def __init__(self):
        self._lock = threading.Lock()
        self._k: Dict[str, _K] = {}

    def save_kitchen(self, kitchen_id, kitchen):
        with self._lock:
            if kitchen_id in self._k:
                self._k[kitchen_id].kitchen = kitchen
            else:
                self._k[kitchen_id] = _K(kitchen)

    def load(self, kitchen_id):
        with self._lock:
            k = self._k[kitchen_id]
            return Snapshot(k.version, copy.deepcopy(k.kitchen), copy.deepcopy(k.orders), copy.deepcopy(k.plan))

    def previous(self, kitchen_id, request_id):
        with self._lock:
            return copy.deepcopy(self._k[kitchen_id].requests.get(request_id))

    def commit(self, kitchen_id, expected_version, order, plan, request_id, decision):
        with self._lock:
            k = self._k[kitchen_id]
            if request_id in k.requests:
                return k.version  # idempotent replay
            if k.version != expected_version:
                raise VersionConflict(f"plan changed (expected v{expected_version}, now v{k.version})")
            k.orders[order.id] = order
            k.plan = copy.deepcopy(plan)
            k.version += 1
            k.requests[request_id] = copy.deepcopy(decision)
            return k.version
