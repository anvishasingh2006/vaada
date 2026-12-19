"""Time helpers. All internal times are integer minutes since the Unix epoch (UTC).

Kitchen-local shifts use a fixed UTC offset (no DST; India has none).
"""
from datetime import datetime, timedelta, timezone

from .errors import ValidationError

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def parse_iso(value) -> int:
    if not isinstance(value, str) or not value or len(value) > 40:
        raise ValidationError("timestamp must be an ISO-8601 string")
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ValidationError(f"invalid ISO-8601 timestamp: {value!r}") from None
    if dt.tzinfo is None:
        raise ValidationError("timestamp must include a UTC offset, e.g. +05:30")
    return (dt - _EPOCH) // timedelta(minutes=1)


def to_iso(minutes: int, offset_min: int = 0) -> str:
    tz = timezone(timedelta(minutes=offset_min))
    return (_EPOCH + timedelta(minutes=int(minutes))).astimezone(tz).isoformat()


def local_hhmm(minutes: int, offset_min: int) -> str:
    m = (int(minutes) + offset_min) % 1440
    return f"{m // 60:02d}:{m % 60:02d}"


def local_date(minutes: int, offset_min: int) -> str:
    return (_EPOCH + timedelta(minutes=int(minutes) + offset_min)).strftime("%Y-%m-%d")


def merge_intervals(intervals):
    out = []
    for s, e in sorted(intervals):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def outside_shift_windows(shift, offset_min, t0, t1):
    """Intervals within [t0, t1] (plus edge overhang) NOT covered by the daily shift.

    shift is (start_minute_of_day, end_minute_of_day) in kitchen-local time.
    """
    if shift is None:
        return []
    s, e = shift
    if s == 0 and e == 1440:
        return []
    day = ((t0 + offset_min) // 1440) * 1440 - offset_min
    out = []
    while day < t1:
        out.append((day, day + s))
        out.append((day + e, day + 1440))
        day += 1440
    return merge_intervals(out)
