#!/usr/bin/env python3
"""The statements behind the limit, checked by numbers. Ten seconds; --full: ten times as many cases.

1. A limit takes the promised share of the healthy cases that it is set on, ties by lot; without the ties never more than this share.
2. If all scores of a disk type are shifted or stretched alike, a limit set on this type calls the same disks as before; a limit from another type does not.
3. How far a limit from n healthy disks can miss by chance alone, if the disks are independent and nothing changes: the exact law (an order statistic, so a beta distribution) against drawn disks.
4. The factor by which a limit misses its target is 1 only if every period meets it, and twice the target counts like half of it."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from odunc import limit                                                      # noqa: E402

DONE = []


def check(name, good, more=""):
    DONE.append(bool(good))
    print(f"{'PASS' if good else 'FAIL'}  {name} {more}", flush=True)


def tail(k, n, p):
    """chance that at least k of n independent disks have a rate below p: distribution function of the k-th smallest of n uniform numbers"""
    if p <= 0:
        return 0.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p) for i in range(k)]
    return 1 - sum(math.exp(x) for x in logs)


def quantile(k, n, q):
    a, b = 0.0, 0.5
    for _ in range(60):
        m = (a + b) / 2
        a, b = (m, b) if tail(k, n, m) < q else (a, m)
    return (a + b) / 2


def main():
    many = 10 if "--full" in sys.argv else 1
    g = np.random.default_rng(1)
    far, over = 0.0, 0
    for _ in range(2000 * many):
        n, share = int(g.integers(5, 400)), float(g.uniform(.002, .3))
        z = np.round(g.exponential(1, n) * g.integers(0, 2, n), int(g.integers(0, 3)))
        v, part = limit(z, share)
        far = max(far, abs((z > v).sum() + part * (z == v).sum() - share * n))
        over += (z > v).sum() > share * n + 1e-9
    check("1. the promised share, ties by lot", far < 1e-9, f"largest difference {far:.0e} disks")
    check("1. without the ties never more", over == 0, f"{over} of {2000 * many} cases")
    same = other = 0
    for _ in range(500 * many):
        z, new, foreign = (np.round(g.gamma(1, 1, 500), 2) for _ in range(3))
        up, wide = float(g.integers(1, 6)), float(g.integers(2, 5))
        a, b, c = limit(z, .02)[0], limit(wide * z + up, .02)[0], limit(foreign, .02)[0]
        same += ((new > a) == (wide * new + up > b)).all()
        other += ((new > c) == (wide * new + up > c)).all()
    check("2. a shift or a stretch changes no call of a limit that is set on the same disks", same == 500 * many, f"{same} of {500 * many} cases")
    check("2. it does change the calls of a limit from other disks", other < 25 * many, f"{500 * many - other} of {500 * many} cases")
    said = []
    for n in (100, 500, 1000, 2000):
        k = round(.01 * n) + 1                                               # one percent of n disks lie above the limit, so the limit is the next highest score, and the share above it is the k-th smallest of n uniform numbers
        lo, hi = (quantile(k, n, q) for q in (.025, .975))
        drawn = np.sort(g.random((4000 * many, n)), 1)[:, k - 1]
        inside = tail(k, n, .015) - tail(k, n, .01 / 1.5)
        gap = max(abs(float(np.quantile(drawn, q)) - x) / x for q, x in ((.025, lo), (.975, hi)))
        said.append(f"{n:,} disks: {100 * lo:.2f} to {100 * hi:.2f} percent, within a factor of 1.5 of the target in {100 * inside:.0f} of 100 cases")
        check(f"3. chance alone, {said[-1]}", gap < .15 and abs(float(((drawn > .01 / 1.5) & (drawn < .015)).mean()) - inside) < .03, f"(drawn disks agree within {100 * gap:.0f} percent)")
    miss = lambda x, t: math.exp(sum(abs(math.log(v / t)) for v in x) / len(x))      # noqa: E731
    good = all(abs(miss([t] * 4, t) - 1) < 1e-12 and abs(miss([t * 4, t / 4], t) - 4) < 1e-9 and miss([t, t * f], t) > 1 for t in (.01, .001) for f in (.9, 1.1, 3))
    check("4. the miss factor is 1 at the target alone, and too many counts like too few", good)
    print(f"{sum(DONE)} of {len(DONE)} statements hold")
    return 0 if all(DONE) else 1


if __name__ == "__main__":
    sys.exit(main())
