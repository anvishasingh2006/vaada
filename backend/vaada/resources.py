"""Interval timelines and machine pools used by the planner."""
from bisect import bisect_right

from .errors import PlanningError


class Timeline:
    """Sorted, non-overlapping busy intervals (blocked windows + booked tasks)."""

    def __init__(self, blocked=()):
        self.starts = []
        self.ends = []
        for s, e in blocked:  # blocked must already be merged and sorted
            self.starts.append(s)
            self.ends.append(e)

    def earliest(self, ready, dur):
        """Earliest start >= ready where [start, start+dur) is free."""
        t = ready
        i = bisect_right(self.ends, t)  # first interval ending after t
        while i < len(self.starts):
            s, e = self.starts[i], self.ends[i]
            if s - t >= dur:
                return t
            if e > t:
                t = e
            i += 1
        return t

    def book(self, start, end):
        if end <= start:
            raise PlanningError("cannot book an empty interval")
        i = bisect_right(self.starts, start)
        if i > 0 and self.ends[i - 1] > start:
            raise PlanningError("double booking: overlaps previous interval")
        if i < len(self.starts) and self.starts[i] < end:
            raise PlanningError("double booking: overlaps next interval")
        self.starts.insert(i, start)
        self.ends.insert(i, end)


class Pool:
    """Identical machines of one kind (e.g. two decorators)."""

    def __init__(self, timelines, horizon_end):
        self.timelines = timelines
        self.horizon_end = horizon_end

    def earliest(self, ready, dur):
        best = None
        for idx, tl in enumerate(self.timelines):
            s = tl.earliest(ready, dur)
            if best is None or s < best[1]:
                best = (idx, s)
        if best is None or best[1] + dur > self.horizon_end:
            raise PlanningError(
                "no capacity within the planning horizon (task may be longer than any working window)")
        return best

    def book(self, idx, start, end):
        if not 0 <= idx < len(self.timelines):
            raise PlanningError(f"unknown machine index {idx}")
        self.timelines[idx].book(start, end)
