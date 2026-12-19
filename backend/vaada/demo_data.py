"""Synthetic demo kitchen and rush-day generator (used by the demo and benchmarks only)."""
import random

from .models import Kitchen, Order, OrderItem, Product

IST = 330

PRODUCTS = [
    Product("vanilla cupcake", 12, 22, 20, 1.0, 36 * 60, ("cupcake", "cupcakes", "vanilla cupcakes")),
    Product("chocolate truffle cake 1kg", 2, 45, 60, 25.0, 48 * 60, ("truffle cake", "chocolate cake")),
    Product("plum cake 1kg", 2, 60, 45, 6.0, 120 * 60, ("plum cake", "christmas plum cake")),
    Product("cookie box", 8, 14, 15, 4.0, 96 * 60, ("cookie box", "cookies box", "cookies")),
]
PRICES = {"vanilla cupcake": 60, "chocolate truffle cake 1kg": 1100, "plum cake 1kg": 750, "cookie box": 380}


def default_kitchen() -> Kitchen:
    return Kitchen(products={p.name: p for p in PRODUCTS}, tz_offset_min=IST, ovens=1,
                   trays_per_oven=2, cooling_racks=2, decorators=1, packers=1).validate()


def generate_rush(seed: int, n_orders: int, now: int, span_days=3):
    """Orders with arrival ('created') times between now and now+span, due 8-60h after arrival."""
    rng = random.Random(seed)
    names = list(PRICES)
    out = []
    for i in range(n_orders):
        created = now + rng.randint(0, span_days * 1440 // 2)
        k = rng.choice([1, 1, 1, 2])
        items = {}
        for p in rng.sample(names, k):
            q = {"vanilla cupcake": rng.choice([6, 12, 12, 24]), "chocolate truffle cake 1kg": rng.choice([1, 1, 2]),
                 "plum cake 1kg": rng.choice([1, 2, 3]), "cookie box": rng.choice([2, 4, 6])}[p]
            items[p] = q
        due = created + rng.randint(8 * 60, 60 * 60)
        due = (due // 30) * 30
        price = sum(PRICES[p] * q for p, q in items.items())
        out.append(Order(f"o{seed}-{i:03d}", f"cust{i}", tuple(OrderItem(p, q) for p, q in items.items()),
                         due, 45, created, float(price)))
    return sorted(out, key=lambda o: (o.created, o.id))
