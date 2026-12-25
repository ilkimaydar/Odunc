"""Invented disks, to try the package and to test it. No number in here comes from a real disk."""
import numpy as np

from .core import Readings, _whole


def fleet(disks=2000, days=120, worn=0.05, fails=0.02, silent=0.3, kind="invented type", start=1, seed=0):
    """Readings of invented disks of one type, one row for each disk and day.

    worn    share of the healthy disks that carry old error counts, which hardly grow (types differ in this, and that is why each needs a limit of its own)
    fails   share of the disks that fail within the days
    silent  share of the failures without any sign; the others begin to count errors 2 to 40 days before
    start   first day, a date such as 2026-01-01 or a whole number"""
    g = np.random.default_rng(seed)
    end = np.full(disks, days)                                              # days in service
    bad = g.random(disks) < fails
    end[bad] = g.integers(20, days, bad.sum())
    c = np.zeros((disks, days, 6))
    old = g.random(disks) < worn
    c[old, :, 0] = np.ceil(g.exponential(12, old.sum()))[:, None]            # reallocated sectors from long ago
    some = old & (g.random(disks) < .3)
    c[some, :, 3] = 1 + (g.random((some.sum(), days)) < .03).cumsum(1)       # a few pending sectors that come slowly
    c[:, :, 5] = ((g.random((disks, 1)) < .1) * g.integers(1, 9, (disks, 1)))      # transfer errors of a bad cable
    for d in np.flatnonzero(bad & (g.random(disks) >= silent)):
        sign = max(0, end[d] - g.integers(2, 41))                            # the first day with an error
        n = end[d] - sign
        c[d, sign:end[d], 3] += g.poisson(4, n).cumsum() + 1
        c[d, sign:end[d], g.choice([0, 1, 4])] += g.poisson(2, n).cumsum()
    name = np.array([f"{chr(65 + seed % 26)}{d:05d}" for d in range(disks)])
    row = np.repeat(np.arange(disks), end)
    day = np.concatenate([np.arange(n) for n in end]) + 1
    raw = c[row, day - 1]
    raw[g.random(len(raw)) < .002] = np.nan                                  # a reading without values now and then
    zero = _whole(start) - 1
    r = Readings(name[row], day + zero, raw, kind, {str(name[d]): int(end[d]) + zero for d in np.flatnonzero(bad)})
    r.dated = not isinstance(start, int)
    return r
