"""Every part of the package against its definition in plain loops, on readings that hypothesis draws, and a few stored numbers (a changed constant shows there).   python -m pytest tests"""
import math
import os
import sys
import zlib

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import odunc
from odunc import POINTS, Alarm, Readings, fleet, limit, rank, replay, small

NAN = float("nan")
RAW = st.sampled_from([0, 0, 0, 1, 2, 5, 40, 1000, 70000, NAN])


@st.composite
def readings(draw, most=6, span=60):
    """a few disks, some days missing, raw values that go up and down"""
    out = {}
    for d in range(draw(st.integers(1, most))):
        first, n = draw(st.integers(1, 20)), draw(st.integers(1, span))
        lost = draw(st.sets(st.integers(first, first + n - 1), max_size=6))
        days = [x for x in range(first, first + n) if x not in lost] or [first]
        steps = draw(st.lists(st.tuples(st.integers(0, 5), RAW, st.integers(first, first + n)), max_size=8))
        rows = {}
        for x in days:
            raw = [0.0] * 6
            for c, v, since in steps:
                if x >= since:
                    raw[c] = float(v)
            rows[x] = raw
        out[f"disk{d}"] = rows
    return out


def table(rows, kinds=None, failed=None):
    flat = [(n, d, raw) for n, r in rows.items() for d, raw in r.items()]
    return Readings([f[0] for f in flat], [f[1] for f in flat], [f[2] for f in flat], [kinds[f[0]] for f in flat] if kinds else "one", failed)


def step(v):
    return 0 if v != v else round(4 * math.log2(1 + v))


def by_hand(rows, day):
    """twelve small numbers of one day"""
    raw = rows[day]
    old = next((rows[day - k] for k in (7, 8, 9, 10) if day - k in rows), None)
    rise = [0 if old is None or a != a or b != b else step(max(0.0, a - b)) for a, b in zip(raw, old or raw)]
    return [step(v) for v in raw] + rise


def worst(rows, end, points, days=14):
    z = [round(sum(p * x for p, x in zip(points, by_hand(rows, d))), 9) for d in rows if end - days < d <= end]
    return max(z) if z else None


def any_error(rows, end, days=14):
    return any(v > 0 for d in rows if end - days < d <= end for v in rows[d][:5])


@given(st.lists(st.integers(0, 2**48), min_size=1, max_size=50))
def test_small_numbers(v):
    assert small(v).tolist() == [step(x) for x in v]
    assert small([NAN, -0.0]).tolist() == [0, 0]


@settings(max_examples=60, deadline=None)
@given(readings(), st.sampled_from(["borrowed", "equal"]), st.integers(1, 80))
def test_scores_and_order(rows, model, end):
    r = table(rows)
    got = {c.disk: c for c in rank(r, model, on=end)}
    want = {n: worst(x, end, POINTS[model]) for n, x in rows.items()}
    assert set(got) == {n for n, z in want.items() if z is not None}
    for n, c in got.items():
        assert abs(c.score - want[n]) < 2e-9 and c.errors == any_error(rows[n], end)
    z = [c.score for c in rank(r, model, on=end)]
    assert z == sorted(z, reverse=True)


@settings(max_examples=100, deadline=None)
@given(st.lists(st.tuples(st.sampled_from([0, .5, 1, 1.5, 7]), st.sampled_from([1, 2, .5])), min_size=1, max_size=40), st.sampled_from([.013, .077, .21, .43]))
def test_limit(cases, share):
    z, w = zip(*cases)
    v, part = limit(z, share, w)
    want, above, at = share * sum(w), sum(b for a, b in cases if a > v), sum(b for a, b in cases if a == v)
    assert v in z and above <= want + 1e-9 and above + at >= want - 1e-9
    assert abs(above + part * at - want) < 1e-9
    assert limit(z, share) == limit(z, share, [1] * len(z))


def lot(rows, name, ends):
    """last day of the window that the name of a disk picks, by hand"""
    good = [e for e in ends if min(rows) <= e - 20 and any(e - 14 < d <= e for d in rows)]
    return good[zlib.crc32(name.encode()) % len(good)] if good else None


@settings(max_examples=60, deadline=None)
@given(readings(most=5, span=110), st.integers(40, 130), st.sampled_from([.05, .13, .31]), st.data())
def test_alarm(rows, on, target, data):
    kinds = {n: data.draw(st.sampled_from("AB")) for n in rows}
    failed = {n: max(rows[n]) for n in rows if data.draw(st.booleans())}
    r = table(rows, kinds, failed)
    few, odunc.core.FEW = odunc.core.FEW, 2                                   # with two healthy windows a limit is set, so that small tables have limits
    try:
        a = Alarm(r, target, on=on)
    finally:
        odunc.core.FEW = few
    p, ends = POINTS["borrowed"], [on - 30 - 14 * k for k in range(4)]
    for k in set(kinds.values()):
        z = []
        for n, x in rows.items():
            e = lot(x, n, ends)
            seen = [d for d in x if d <= on]
            if kinds[n] == k and e is not None and not failed.get(n, 1e9) <= on and max(seen) >= on - 7:
                z.append((worst(x, e, p), any_error(x, e)))
        m = a.limits[k]
        assert m.windows == len(z) and (m.plain is None if not z else abs(m.plain - sum(s for _, s in z) / len(z)) < 1e-12)
        if len(z) >= 2:
            top = sorted((s for s, _ in z), reverse=True)
            assert abs(m.value - next(v for v in top if sum(s >= v for s in top) > target * len(z) + 1e-12)) < 2e-9
        else:
            assert m.value is None
    calls = [c.disk for c in a.check()]
    end = max(d for x in rows.values() for d in x)
    for n, x in rows.items():
        z, m = worst(x, end, p), a.limits[kinds[n]].value
        want = z is not None and not failed.get(n, 1e9) <= end and (any_error(x, end) if m is None else z > m + 1e-9)
        assert (n in calls) == want


@settings(max_examples=15, deadline=None)
@given(st.integers(0, 10**6), st.sampled_from([.04, .11]), st.integers(150, 260))
def test_replay(seed, target, days):
    r = fleet(150, days=days, worn=.3, fails=.3, seed=seed)
    got = replay(r, target)["invented type"]
    rows = {}
    for d, day, raw in zip(r.disk.tolist(), r.day.tolist(), r.raw.tolist()):
        rows.setdefault(str(r.names[d]), {})[day] = raw
    starts = list(range(1, r.last + 1, 91))
    if r.last + 1 - starts[-1] < 14:
        starts.pop()
    p, sums = POINTS["borrowed"], [0, 0, 0, 0]
    for u, v in zip(starts, starts[1:] + [r.last + 1]):
        m = Alarm(r, target, on=u).limits["invented type"].value
        call = lambda x, e: any_error(x, e) if m is None else worst(x, e, p) > m + 1e-9      # noqa: B023, E731
        for n, x in rows.items():
            f = r.failed.get(n, 1e9)
            if u < f <= v:
                sums[0] += 1
                sums[1] += any(f - 15 < d <= f - 1 for d in x) and call(x, f - 1)
            e = lot(x, n, range(u + 13, v - 30, 14))
            if e is not None and f > e + 30:
                sums[2] += 1
                sums[3] += call(x, e)
    assert [got[k] for k in ("failures", "found", "healthy windows", "false alarms")] == sums


def test_stored_numbers():
    """a changed constant, weight or rule shows here"""
    assert [round(float(4 * x), 3) for x in POINTS["borrowed"]] == [1.044, 3.026, 0.073, 3.781, 3.74, 0.085, 6.572, 22.154, 0.64, 11.581, 8.835, 1.064]
    a = Alarm(fleet(1200, days=150, worn=.1, seed=5), .01)
    m = a.limits["invented type"]
    assert (m.windows, round(m.value, 4), round(m.plain, 4)) == STORED[:3] and [c.disk for c in a.check()][:5] == STORED[3]
    r = Readings(["x"] * 8, list(range(8)), [[8, NAN, 0, 1, 0, 3]] + [[8, NAN, 0, 1, 0, 3]] * 6 + [[16, NAN, 0, 5, 0, 3]])
    assert rank(r)[0].why == "5 pending sectors (+4 in a week), 16 reallocated sectors (+8 in a week), 3 transfer errors"


STORED = (1162, 24.2659, 0.1007, ["F00578", "F00409", "F00798", "F00347", "F00489"])


def test_borders():
    """a hundred healthy disks make a limit and 99 do not; a rise is taken from the reading of seven days ago, or from one that is at most ten days old"""
    for n in (99, 100):
        m = Alarm(fleet(n, days=70, fails=0, worn=.3, seed=1)).limits["invented type"]
        assert m.windows == n and (m.value is None) == (n == 99)
    for gap, up in ((6, 0), (7, 5), (10, 5), (11, 0)):
        r = Readings(["x"] * 2, [1, 1 + gap], [[3, 0, 0, 0, 0, 0], [8, 0, 0, 0, 0, 0]])
        assert r.numbers[1, 6] == step(up)
    r = Readings(["x"] * 3, [1, 4, 8], [[3, 0, 0, 0, 0, 0], [6, 0, 0, 0, 0, 0], [8, 0, 0, 0, 0, 0]])
    assert r.numbers[2, 6] == step(5)                                         # the day seven days earlier, not the one three days ago


def flat(days, five=0):
    """readings of one disk without errors, or with `five` reallocated sectors, on these days"""
    return {d: [five, 0, 0, 0, 0, 0] for d in days}


def test_borders_of_an_alarm():
    assert limit(range(100), .01) == (98.0, 0.0)                              # one of a hundred lies above the limit
    many = {f"d{i:03d}": flat(range(1, 101), 0 if i < 190 else 10 if i < 198 else 1000) for i in range(200)}
    a = Alarm(table(many), .01)
    assert [c.disk for c in a.check()] == ["d198", "d199"]                    # the two highest of 200; the eight that stand exactly at the limit are left alone
    assert a.limits["one"].value == rank(table({"x": flat(range(1, 20), 10)}))[0].score
    r = table({"a": flat(range(1, 31)), "b": flat(range(2, 31)), "c": flat([*range(1, 8), *range(22, 40)])})
    assert r.windows([21]).tolist() == [21, -1, -1]                           # b began a day too late, c did not report within the two weeks
    r = table({"a": flat(range(1, 101)), "b": flat(range(1, 94)), "c": flat(range(1, 93))})
    assert Alarm(r).silent == ["c"] and Alarm(r).limits["one"].windows == 2   # a week without a reading is no silence yet
    for since, found in ((40, 0), (39, 1), (27, 1)):                           # a disk that fails on day 40: an error on this day comes too late
        x = {**flat(range(1, since)), **flat(range(since, 41), 5)}
        assert replay(table({"x": x, "y": flat(range(1, 91))}, failed={"x": 40}))["one"]["found"] == found


def test_same_as_the_program_of_the_experiments():
    """the limit and the score of the package are those of study/newtype"""
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "study")
    if not os.path.isdir(here):
        pytest.skip("the folder study is not here")
    sys.path.insert(0, here)
    from newtype.models import Linear, called
    from newtype.models import limit as theirs
    g = np.random.default_rng(3)
    for _ in range(200):
        z, w = g.choice([0, 0, .4, 1, 2.5, 3], 300), g.random(300)
        assert np.allclose(limit(z, .03, w), theirs(z, .03, w)) and abs((w * called(z, theirs(z, .03, w))).sum() / w.sum() - .03) < 1e-9
    x = g.integers(0, 60, (500, 12))
    s = odunc.SOURCE
    a, b = Linear((np.array(s["mean"]), np.array(s["spread"])), s["weight"]).score(x), odunc.score(x, POINTS["borrowed"])
    assert np.ptp(100 * a - b) < 1e-6                                         # the same order; only the zero lies elsewhere


def test_a_table_comes_back(tmp_path):
    r = fleet(60, days=60, fails=.3, worn=.3, start="2026-01-01", seed=2)
    r.to_csv(tmp_path / "t.csv")
    s = Readings.from_csv(tmp_path / "t.csv")
    assert s.failed == r.failed and (s.numbers == r.numbers).all() and s.date(s.last) == r.date(r.last) == "2026-03-01"
    text = (tmp_path / "t.csv").read_text().replace("2026-01-02", "2.1.2026", 1)
    (tmp_path / "t.csv").write_text(text)
    with pytest.raises(ValueError):
        Readings.from_csv(tmp_path / "t.csv")
