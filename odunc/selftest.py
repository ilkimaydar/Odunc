"""python -m odunc.selftest: a few seconds. Limits on invented disks, a second count with plain loops, and wrong input that has to be refused."""
import math
import os
import random
import sys
import tempfile

import numpy as np

from . import COUNTERS, POINTS, SOURCE, Alarm, Readings, __version__, fleet, limit, rank, replay


def plain_score(rows, points):
    """score of a disk from its rows {day: six raw values}, by hand"""
    best = -1e9
    for day, raw in rows.items():
        old, x = next((rows[day - k] for k in range(7, 11) if day - k in rows), None), []
        for k in range(6):
            x.append(0 if raw[k] != raw[k] else round(4 * math.log2(1 + raw[k])))
        for k in range(6):
            up = 0 if old is None or raw[k] != raw[k] or old[k] != old[k] else max(0, raw[k] - old[k])
            x.append(round(4 * math.log2(1 + up)))
        best = max(best, sum(p * v for p, v in zip(points, x)))
    return best


def main():
    ok = []

    def check(name, good):
        ok.append(bool(good))
        print(f"{'PASS' if good else 'FAIL'}  {name}", flush=True)
    check(f"the lent points: twelve, from {SOURCE['learned from']['failures']:,} failures of {SOURCE['learned from']['disk types']} disk types up to {SOURCE['learned from']['last day']}", len(POINTS["borrowed"]) == 12 and (POINTS["borrowed"] > 0).all())
    g, worst = random.Random(1), 0.0
    for _ in range(40):
        rows = {d: [float("nan") if g.random() < .1 else float(g.choice([0, 0, 1, 7, 300])) for _ in COUNTERS] for d in range(1, 15) if g.random() < .8 or d == 14}
        r = Readings(["a"] * len(rows), list(rows), list(rows.values()))
        worst = max(worst, abs(rank(r)[0].score - plain_score(rows, POINTS["borrowed"])))
    check(f"scores equal those of plain loops (40 disks, largest difference {worst:.0e})", worst < 1e-8)
    z = [g.choice([0, 0, 0, 1, 2, 3.5]) for _ in range(1000)]
    v, part = limit(z, .05)
    check("a limit takes the promised share of the healthy cases, ties by lot", abs(sum(x > v for x in z) + part * z.count(v) - 50) < 1e-9)
    kind_a, kind_b = fleet(3000, days=250, worn=.12, fails=.05, seed=1, kind="A"), fleet(3000, days=250, worn=.002, fails=.05, seed=2, kind="B")
    a, b = Alarm(kind_a, on=130), Alarm(kind_b, on=130)
    end = kind_a.windows([200])
    alive = (end > 0) & np.array([kind_a.failed.get(n, 999) > 230 for n in kind_a.names.tolist()])
    row, z = kind_a.worst(a.points, 200)
    own, other = (float((z[row[alive]] > m).mean()) for m in (a.limits["A"].value, b.limits["B"].value))
    check(f"invented type A: {100 * own:.1f} false alarms per 100 healthy disks with its own limit, {100 * other:.1f} with the limit of type B", .003 < own < .025 and other > .08)
    r = replay(kind_a)["A"]
    check(f"its history again: {r['found']} of {r['failures']} failures called ({100 * r['found'] / r['failures']:.0f} percent; 70 percent have a sign at all)", .5 < r["found"] / r["failures"] < .85)
    check("a type without 100 healthy disks gets no limit, and any error count is an alarm", Alarm(fleet(80, seed=3, worn=.2)).limits["invented type"].value is None and len(Alarm(fleet(80, seed=3, worn=.2)).check()) > 5)
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "readings.csv")
        small_fleet = fleet(120, days=70, fails=.2, worn=.2, start="2026-01-01", seed=4)
        small_fleet.to_csv(f)
        again = Readings.from_csv(f)
        check("readings written to a table and read again are the same", np.array_equal(np.nan_to_num(again.raw, nan=-1), np.nan_to_num(small_fleet.raw, nan=-1)) and again.failed == small_fleet.failed and (again.numbers == small_fleet.numbers).all())
        with open(f, "w") as h:
            h.write("date,serial,smart_5_raw\n2026-01-01,a,0\n")
        ones = np.zeros((2, 6))
        said = []
        for bad in (lambda: Alarm(kind_a, target=1), lambda: Alarm(kind_a, model="borowed"), lambda: Readings(["a", "a"], [1, 1], ones), lambda: Readings([str(i) for i in range(30)], [1] * 30, np.full((30, 6), 100)), lambda: Readings(["a", "a"], [1, 2], ones - 1),
                    lambda: Readings(["a", "a"], [1, 2], ones[:, :5]), lambda: Readings(["a", "a"], ["1.5.2026", "2.5.2026"], ones), lambda: Readings(["a", "a"], [1, 2], ones, failed={"b": 2}), lambda: Readings.from_csv(f), lambda: Readings(["a", "a"], [1, 2], ones, kind=["x", "y"])):
            try:
                bad()
            except ValueError as e:
                said.append(len(str(e)) > 10)
        check("ten kinds of wrong input are refused in words", said == [True] * 10)
    print(f"{sum(ok)} of {len(ok)} checks passed, odunc {__version__}")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
