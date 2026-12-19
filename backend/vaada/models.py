"""Domain models with strict validation. Times are integer minutes since the epoch."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .errors import ValidationError
from .timeutil import parse_iso

KINDS = ("oven", "rack", "decorator", "packer")
TASK_RESOURCE = {"bake": "oven", "cool": "rack", "decorate": "decorator", "pack": "packer"}
DEFAULT_SHIFTS = {"oven": (300, 1380), "rack": (0, 1440), "decorator": (480, 1320), "packer": (480, 1320)}
DEFAULT_SIGMA = {"bake": 0.08, "cool": 0.10, "decorate": 0.25, "pack": 0.15, "delivery": 0.30}


def _int(v, name, lo, hi):
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValidationError(f"{name} must be an integer")
    if not lo <= v <= hi:
        raise ValidationError(f"{name} must be between {lo} and {hi}")
    return v


def _num(v, name, lo, hi):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or math.isnan(v) or math.isinf(v):
        raise ValidationError(f"{name} must be a finite number")
    if not lo <= v <= hi:
        raise ValidationError(f"{name} must be between {lo} and {hi}")
    return float(v)


def _str(v, name, maxlen=200):
    if not isinstance(v, str) or not v.strip():
        raise ValidationError(f"{name} must be a non-empty string")
    if len(v) > maxlen:
        raise ValidationError(f"{name} is too long (max {maxlen})")
    return v.strip()


@dataclass(frozen=True)
class Product:
    name: str
    units_per_tray: int
    bake_min: int
    cool_min: int
    decorate_min_per_unit: float
    max_age_min: int  # bake must finish no earlier than due - max_age (freshness)
    aliases: Tuple[str, ...] = ()

    @staticmethod
    def from_dict(d):
        if not isinstance(d, dict):
            raise ValidationError("product must be an object")
        return Product(
            name=_str(d.get("name"), "product.name", 80),
            units_per_tray=_int(d.get("units_per_tray"), "units_per_tray", 1, 500),
            bake_min=_int(d.get("bake_min"), "bake_min", 1, 600),
            cool_min=_int(d.get("cool_min"), "cool_min", 0, 1440),
            decorate_min_per_unit=_num(d.get("decorate_min_per_unit", 0), "decorate_min_per_unit", 0, 600),
            max_age_min=_int(d.get("max_age_min"), "max_age_min", 60, 60 * 24 * 30),
            aliases=tuple(_str(a, "alias", 80) for a in d.get("aliases", [])),
        )

    def to_dict(self):
        return {"name": self.name, "units_per_tray": self.units_per_tray, "bake_min": self.bake_min,
                "cool_min": self.cool_min, "decorate_min_per_unit": self.decorate_min_per_unit,
                "max_age_min": self.max_age_min, "aliases": list(self.aliases)}


@dataclass(frozen=True)
class Downtime:
    kind: str
    index: int
    start: int
    end: int
    reason: str = ""


@dataclass
class Kitchen:
    products: Dict[str, Product]
    tz_offset_min: int = 330
    ovens: int = 1
    trays_per_oven: int = 2
    cooling_racks: int = 2
    decorators: int = 1
    packers: int = 1
    shifts: Dict[str, Tuple[int, int]] = field(default_factory=lambda: dict(DEFAULT_SHIFTS))
    pack_base_min: float = 5
    pack_per_unit_min: float = 0.5
    sigma: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_SIGMA))
    downtimes: List[Downtime] = field(default_factory=list)

    def count(self, kind):
        return {"oven": self.ovens, "rack": self.cooling_racks,
                "decorator": self.decorators, "packer": self.packers}[kind]

    def validate(self):
        if not self.products:
            raise ValidationError("kitchen needs at least one product")
        _int(self.tz_offset_min, "tz_offset_min", -840, 840)
        for name, v in (("ovens", self.ovens), ("cooling_racks", self.cooling_racks),
                        ("decorators", self.decorators), ("packers", self.packers)):
            _int(v, name, 1, 50)
        _int(self.trays_per_oven, "trays_per_oven", 1, 50)
        _num(self.pack_base_min, "pack_base_min", 1, 240)
        _num(self.pack_per_unit_min, "pack_per_unit_min", 0, 60)
        for k in KINDS:
            s, e = self.shifts.get(k, (0, 1440))
            if not (0 <= s < e <= 1440):
                raise ValidationError(f"invalid shift for {k}")
        for k in ("bake", "cool", "decorate", "pack", "delivery"):
            _num(self.sigma.get(k, 0), f"sigma.{k}", 0, 1.5)
        for p in self.products.values():
            ov = self.shifts.get("oven", (0, 1440))
            if p.bake_min > ov[1] - ov[0]:
                raise ValidationError(f"{p.name}: bake time exceeds the oven shift")
        for d in self.downtimes:
            if d.kind not in KINDS or not 0 <= d.index < self.count(d.kind) or d.end <= d.start:
                raise ValidationError("invalid downtime")
        return self

    def product_by_text(self, text):
        """Exact (case/space-insensitive) name or alias match. Never fuzzy."""
        norm = " ".join(text.lower().split())
        for p in self.products.values():
            if norm == " ".join(p.name.lower().split()) or norm in {" ".join(a.lower().split()) for a in p.aliases}:
                return p
        return None

    def with_downtime(self, d: Downtime):
        import copy
        k = copy.copy(self)
        k.downtimes = list(self.downtimes) + [d]
        return k.validate()

    @staticmethod
    def from_dict(d):
        if not isinstance(d, dict):
            raise ValidationError("kitchen must be an object")
        prods = [Product.from_dict(p) for p in d.get("products", [])]
        names = [p.name for p in prods]
        if len(set(names)) != len(names):
            raise ValidationError("duplicate product names")
        shifts = dict(DEFAULT_SHIFTS)
        for k, v in d.get("shifts", {}).items():
            if k not in KINDS or not (isinstance(v, (list, tuple)) and len(v) == 2):
                raise ValidationError("invalid shifts")
            shifts[k] = (v[0], v[1])
        k = Kitchen(products={p.name: p for p in prods}, shifts=shifts,
                    **{key: d[key] for key in ("tz_offset_min", "ovens", "trays_per_oven", "cooling_racks",
                                               "decorators", "packers", "pack_base_min", "pack_per_unit_min")
                       if key in d})
        k.sigma.update(d.get("sigma", {}))
        return k.validate()


@dataclass(frozen=True)
class OrderItem:
    product: str
    qty: int


@dataclass(frozen=True)
class Order:
    id: str
    customer: str
    items: Tuple[OrderItem, ...]
    due: int
    delivery_min: int = 45
    created: int = 0
    price: float = 0.0

    @property
    def total_units(self):
        return sum(i.qty for i in self.items)

    @staticmethod
    def from_dict(d):
        if not isinstance(d, dict):
            raise ValidationError("order must be an object")
        oid = _str(d.get("id"), "order.id", 64)
        if not all(c.isalnum() or c in "-_." for c in oid):
            raise ValidationError("order.id may only contain letters, digits, - _ .")
        raw = d.get("items")
        if not isinstance(raw, (list, tuple)) or not raw or len(raw) > 20:
            raise ValidationError("order.items must be a list of 1-20 items")
        merged: Dict[str, int] = {}
        for it in raw:
            if not isinstance(it, dict):
                raise ValidationError("order item must be an object")
            p = _str(it.get("product"), "item.product", 80)
            merged[p] = merged.get(p, 0) + _int(it.get("qty"), "item.qty", 1, 1000)
        due = d.get("due")
        due = parse_iso(due) if isinstance(due, str) else _int(due, "order.due", 0, 10**9)
        return Order(
            id=oid, customer=_str(d.get("customer", "customer"), "customer", 120),
            items=tuple(OrderItem(p, q) for p, q in merged.items()), due=due,
            delivery_min=_int(d.get("delivery_min", 45), "delivery_min", 0, 1440),
            created=_int(d.get("created", 0), "created", 0, 10**9),
            price=_num(d.get("price", 0), "price", 0, 10**7))

    def to_dict(self):
        return {"id": self.id, "customer": self.customer,
                "items": [{"product": i.product, "qty": i.qty} for i in self.items],
                "due": self.due, "delivery_min": self.delivery_min, "created": self.created,
                "price": self.price}

    def validate_against(self, kitchen: Kitchen):
        for it in self.items:
            if it.product not in kitchen.products:
                raise ValidationError(f"unknown product {it.product!r}")
        return self


@dataclass
class Task:
    id: str
    kind: str  # bake | cool | decorate | pack
    resource_idx: int
    start: int
    end: int
    deps: Tuple[str, ...] = ()
    order_id: Optional[str] = None
    run_id: Optional[str] = None
    product: Optional[str] = None

    @property
    def resource_kind(self):
        return TASK_RESOURCE[self.kind]

    @property
    def duration(self):
        return self.end - self.start


@dataclass
class Run:
    id: str
    product: str
    capacity: int
    bake_task: str
    cool_task: Optional[str]
    allocations: List[List] = field(default_factory=list)  # [[order_id, units], ...]

    @property
    def end_task(self):
        return self.cool_task or self.bake_task

    @property
    def used(self):
        return sum(u for _, u in self.allocations)


@dataclass
class Plan:
    tasks: Dict[str, Task] = field(default_factory=dict)
    runs: Dict[str, Run] = field(default_factory=dict)
    order_ready: Dict[str, int] = field(default_factory=dict)

    def run_ready(self, rid):
        return self.tasks[self.runs[rid].end_task].end

    def to_dict(self):
        return {
            "tasks": [vars(t) | {"deps": list(t.deps)} for t in sorted(self.tasks.values(), key=lambda t: (t.start, t.id))],
            "runs": [vars(r) for r in self.runs.values()],
            "order_ready": dict(self.order_ready)}
