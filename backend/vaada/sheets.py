"""Production timeline (Gantt data) and morning prep sheet, rendered from a Plan."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict

from .models import Kitchen, Order, Plan
from .timeutil import local_date, local_hhmm, to_iso

_LABEL = {"oven": "Oven", "rack": "Cooling rack", "decorator": "Decorator", "packer": "Packer"}


def _describe(plan, t, orders):
    if t.kind in ("bake", "cool"):
        r = plan.runs[t.run_id]
        who = ", ".join(f"{o}:{u}" for o, u in r.allocations)
        verb = "Bake" if t.kind == "bake" else "Cool"
        return f"{verb} {r.used}/{r.capacity} {r.product} ({who})"
    if t.kind == "decorate":
        qty = next((i.qty for i in orders[t.order_id].items if i.product == t.product), 0) if t.order_id in orders else 0
        return f"Decorate {qty} {t.product} for {t.order_id}"
    o = orders.get(t.order_id)
    units = o.total_units if o else "?"
    return f"Pack order {t.order_id} ({units} units)"


def timeline(plan: Plan, kitchen: Kitchen, orders: Dict[str, Order]):
    off = kitchen.tz_offset_min
    lanes = defaultdict(list)
    for t in sorted(plan.tasks.values(), key=lambda t: (t.start, t.id)):
        lanes[f"{_LABEL[t.resource_kind]} {t.resource_idx + 1}"].append(
            {"task": t.id, "kind": t.kind, "start": to_iso(t.start, off), "end": to_iso(t.end, off),
             "start_min": t.start, "end_min": t.end, "label": _describe(plan, t, orders)})
    return {"lanes": dict(lanes), "tz_offset_min": off}


def prep_sheet(plan: Plan, kitchen: Kitchen, orders: Dict[str, Order]):
    """Chronological action list grouped by local date; plain text plus structured rows."""
    off = kitchen.tz_offset_min
    days = defaultdict(list)
    for t in sorted(plan.tasks.values(), key=lambda t: (t.start, t.id)):
        days[local_date(t.start, off)].append(t)
    out, text = [], []
    for day in sorted(days):
        rows = [{"time": local_hhmm(t.start, off), "until": local_hhmm(t.end, off),
                 "resource": f"{_LABEL[t.resource_kind]} {t.resource_idx + 1}", "action": _describe(plan, t, orders)}
                for t in days[day]]
        out.append({"date": day, "rows": rows})
        text.append(f"== {day} ==")
        text += [f"{r['time']}-{r['until']}  [{r['resource']}]  {r['action']}" for r in rows]
    return {"days": out, "text": "\n".join(text)}
