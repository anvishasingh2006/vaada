import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dataclasses import replace  # noqa: E402

from vaada.demo_data import default_kitchen, generate_rush  # noqa: E402,F401
from vaada.models import Order, OrderItem  # noqa: E402
from vaada.timeutil import parse_iso  # noqa: E402

NOW = parse_iso("2026-12-22T06:00:00+05:30")
K = default_kitchen()


def at(hhmm, day=22):
    return parse_iso(f"2026-12-{day:02d}T{hhmm}:00+05:30")


def mk(oid, product, qty, due, delivery=45, created=0, price=100.0, customer="c"):
    return Order(oid, customer, (OrderItem(product, qty),), due, delivery, created, price)


def pressured(seed, n=35, congestion=0.45):
    os_ = generate_rush(seed, n, NOW, span_days=2)
    return [replace(o, due=o.created + int((o.due - o.created) * congestion) // 30 * 30, created=0) for o in os_]
