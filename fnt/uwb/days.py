"""Trial days: one numbering for every exported table.

Day 1 is the first local calendar date with a tracked fix (the first date in the smoothed CSV). Every table
counts from it, so tables can be joined on ``Day``. Dates are subtracted without their time zone: the day of
the spring clock change has 23 hours, and a difference of local midnights would count it as no day at all.
"""
import pandas as pd


def local_midnight(ts):
    """The local calendar date of ``ts`` (a Series or one Timestamp) as a midnight without time zone."""
    if isinstance(ts, pd.Series):
        return (ts.dt.tz_localize(None) if ts.dt.tz is not None else ts).dt.normalize()
    ts = pd.Timestamp(ts)
    return (ts.tz_localize(None) if ts.tzinfo is not None else ts).normalize()


def day_numbers(ts, day1=None):
    """``Day`` of each timestamp in a Series. ``day1``: any time on day 1 (default: the earliest in ``ts``)."""
    d = local_midnight(ts)
    first = d.min() if day1 is None or pd.isna(day1) else local_midnight(day1)
    return (d - first).dt.days + 1
