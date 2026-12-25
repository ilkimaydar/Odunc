"""Readings of disks, the score of a disk, and the limit above which an alarm is raised.

Every disk counts its own errors. Six of these counters (SMART attributes 5, 187, 188, 197, 198, 199) and their rise within a week give twelve small numbers for each
day, each as round(4 log2(1 + value)): four steps mean twice as many errors. The score of a day is a weighted sum of the twelve numbers. A disk without any error has the
score 0. A window of two weeks has the score of its worst day."""
import csv
import datetime as dt
import json
import os
import zlib

import numpy as np

COUNTERS = ("5", "187", "188", "197", "198", "199")
NAMES = {"5": "reallocated sectors", "187": "uncorrectable errors", "188": "command timeouts", "197": "pending sectors", "198": "sectors that cannot be read", "199": "transfer errors"}
WINDOW = 14                                                                # days in a window
KNOWN = 30                                                                 # a window counts as healthy if the disk is still in service so many days after its end
FEW, ENOUGH = 100, 1000                                                    # healthy windows: below the first number no limit is set, below the second one it is shaky


def small(raw):
    """round(4 log2(1 + value)); nan (not reported) counts as 0"""
    v = np.nan_to_num(np.asarray(raw, float), nan=0.0).clip(0)
    return np.round(4 * np.log2(1 + v)).astype(np.uint8)


def _whole(day):
    """a date, text such as 2026-05-01, or a whole number -> number of the day"""
    if isinstance(day, (int, np.integer)):
        return int(day)
    if isinstance(day, str):
        try:
            return dt.date.fromisoformat(day[:10]).toordinal()
        except ValueError:
            raise ValueError(f"{day!r} is not a date in the form 2026-05-01") from None
    if isinstance(day, np.datetime64):
        day = day.astype("datetime64[D]").item()
    if hasattr(day, "toordinal"):
        return day.toordinal()
    raise ValueError(f"a day is a date, text such as 2026-05-01, or a whole number, not {day!r}")


class Readings:
    """What the disks reported, one row for each disk and day.

    disk      name (serial number) of the disk
    day       date, text such as 2026-05-01, or whole number
    counters  six columns: raw values of the SMART attributes 5, 187, 188, 197, 198, 199; nan where a disk does not report one
    kind      disk type (model number), one for each row or one for all
    failed    {disk: day on which it failed}; these disks are never counted as healthy"""

    def __init__(self, disk, day, counters, kind="your disks", failed=None):
        disk, raw = np.asarray(disk).astype(str), np.asarray(counters, float)
        if raw.ndim != 2 or raw.shape != (len(disk), 6) or not len(disk):
            raise ValueError(f"counters needs one row for each reading and six columns ({', '.join(COUNTERS)}), not the shape {raw.shape} for {len(disk)} readings")
        days = np.asarray(day)
        self.dated = days.dtype.kind not in "iu"
        if self.dated:
            u, at = np.unique(days, return_inverse=True)
            days = np.array([_whole(x) for x in u.tolist()] if u.dtype.kind != "M" else [_whole(x) for x in u])[at.ravel()]
        if len(days) != len(disk):
            raise ValueError(f"{len(days)} days for {len(disk)} readings")
        if (raw < 0).any() or np.isinf(raw).any():
            raise ValueError("a raw value cannot be below zero or infinite")
        kinds = np.broadcast_to(np.asarray(kind).astype(str), disk.shape)
        self.names, i = np.unique(disk, return_inverse=True)
        i = i.ravel()
        o = np.lexsort((days, i))
        self.disk, self.day, self.raw = i[o], days[o].astype(np.int64), raw[o]
        twice = np.flatnonzero((np.diff(self.disk) == 0) & (np.diff(self.day) == 0))
        if len(twice):
            raise ValueError(f"disk {self.names[self.disk[twice[0]]]} has two readings on the same day ({self.date(self.day[twice[0]])})")
        with np.errstate(invalid="ignore"):
            usual = [np.median(c) if len(c) else 0 for c in (self.raw[~np.isnan(self.raw[:, k]), k] for k in (0, 3))]
        if len(self.names) >= 20 and (usual[1] > 0 or usual[0] >= 90):
            raise ValueError("at least half of the readings show errors in attribute 5 or 197: these look like normalised values (100, 200), but the raw values are needed (RAW_VALUE in smartctl)")
        self.first = np.r_[0, np.flatnonzero(np.diff(self.disk)) + 1]       # first row of each disk
        self.kinds = kinds[o][self.first]                                   # one type for each disk
        if (kinds[o] != self.kinds[self.disk]).any():
            raise ValueError("a disk has two types")
        self.failed = {str(k): _whole(v) for k, v in dict(failed or {}).items()}
        strange = sorted(set(self.failed) - set(self.names.tolist()))
        if strange:
            raise ValueError(f"failed names a disk without readings: {strange[0]}")
        self.last = int(self.day.max())
        self.numbers = self._numbers()

    @classmethod
    def from_csv(cls, path):
        """Reads a table with the columns date, serial_number and smart_5_raw, smart_187_raw, smart_188_raw, smart_197_raw, smart_198_raw, smart_199_raw, one row for each disk and day.
        A column "model" (disk type) and a column "failure" (1 on the day of a failure) are used if they are there; empty means not reported. The daily tables of Backblaze have this form."""
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = csv.DictReader(f)
            head = rows.fieldnames or []
            want = [f"smart_{c}_raw" for c in COUNTERS]
            lost = [c for c in ("date", "serial_number", "smart_5_raw", "smart_197_raw") if c not in head]
            if lost:
                raise ValueError(f"{path}: the column {lost[0]} is missing; needed are date, serial_number and {', '.join(want)}")
            disk, day, raw, kind, failed = [], [], [], [], {}
            for n, r in enumerate(rows, 2):
                try:
                    raw.append([float(r[c]) if c in head and r[c] not in ("", None) else np.nan for c in want])
                except ValueError:
                    raise ValueError(f"{path}, line {n}: a raw value is not a number") from None
                disk.append(r["serial_number"])
                day.append(r["date"])
                kind.append(r.get("model") or "your disks")
                if (r.get("failure") or "0").strip() not in ("0", "0.0"):
                    failed.setdefault(r["serial_number"], r["date"])
        if not disk:
            raise ValueError(f"{path}: no reading")
        return cls(disk, day, raw, kind, failed)

    def to_csv(self, path):
        """writes the readings in the form that from_csv reads"""
        if not self.dated:
            raise ValueError("a table needs dates; these readings have whole numbers as days")
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["date", "serial_number", "model", "failure", *(f"smart_{c}_raw" for c in COUNTERS)])
            for d, day, raw in zip(self.disk.tolist(), self.day.tolist(), self.raw.tolist()):
                name = str(self.names[d])
                w.writerow([dt.date.fromordinal(day), name, self.kinds[d], int(self.failed.get(name) == day), *("" if x != x else f"{x:.0f}" for x in raw)])

    def date(self, day):
        return str(dt.date.fromordinal(int(day))) if self.dated else f"day {int(day)}"

    def before(self, days=7, most=10):
        """for each reading the row of the same disk seven days earlier (if there is none, the last one that is at most ten days old), or -1"""
        span = int(self.day.max() - self.day.min()) + most + 2
        key = self.disk * span + (self.day - self.day.min())
        at = np.searchsorted(key, key - days, side="right") - 1
        good = (at >= 0) & (self.disk[at] == self.disk) & (self.day - self.day[at] <= most)
        return np.where(good, at, -1)

    def _numbers(self):
        """the twelve small numbers of every reading: six counters and their rise within a week"""
        at = self.before()
        with np.errstate(invalid="ignore"):
            rise = np.where(at[:, None] >= 0, self.raw - self.raw[at], 0.0)
        return np.hstack([small(self.raw), small(rise)])

    def worst(self, points, end, days=WINDOW, start=None):
        """For each disk the row of its highest score within the window that ends on the day `end` (one day for all, or one for each disk), or -1 if it did not report; and the scores of all rows."""
        z = score(self.numbers, points)
        end = np.broadcast_to(end, len(self.names))[self.disk]
        inside = (self.day <= end) & (self.day > end - days)
        row = np.full(len(self.names), -1)
        i = np.flatnonzero(inside)
        o = i[np.lexsort((self.day[i], z[i], self.disk[i]))]                 # the last one of each disk: highest score, latest day
        row[self.disk[o]] = o
        return row, z


    def latest(self, on):
        """the last day up to the day `on` on which each disk reported"""
        out = np.full(len(self.names), -(1 << 60))
        i = self.day <= on
        np.maximum.at(out, self.disk[i], self.day[i])
        return out

    def gone(self, on):
        """has the disk failed up to the day `on`?"""
        return np.array([self.failed.get(n, 1 << 60) <= on for n in self.names.tolist()])

    def windows(self, ends):
        """One window of two weeks for each disk: `ends` are the last days of windows that follow each other, and a number made from the name of the disk picks one of those that began when the disk had
        reported for a week. Returns the last day of the window, or -1."""
        ends = np.asarray(ends)
        first = self.day[self.first]
        inside = np.stack([(np.bincount(self.disk, (self.day <= e) & (self.day > e - WINDOW), len(self.names)) > 0) & (first <= e - WINDOW - 6) for e in ends])
        lots = np.array([zlib.crc32(n.encode()) for n in self.names.tolist()]) % np.maximum(inside.sum(0), 1)
        return np.where(inside.any(0), ends[np.argmax((np.cumsum(inside, 0) == lots + 1) & inside, 0)], -1)

    def errors(self, end, days=WINDOW):
        """does one of the five error counters stand above zero within the window that ends on the day `end`?"""
        end = np.broadcast_to(end, len(self.names))[self.disk]
        i = (self.day <= end) & (self.day > end - days)
        return np.bincount(self.disk[i], (np.nan_to_num(self.raw[i, :5]) > 0).any(1), len(self.names)) > 0


def _models():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "borrowed.json"), encoding="utf-8") as f:
        m = json.load(f)
    spread = np.array(m["spread"])
    return {"borrowed": 100 * np.array(m["weight"]) / spread, "equal": 1 / spread}, m


POINTS, SOURCE = _models()


def measured():
    """The 24 disk types of our experiments, one dictionary each: type, maker, tb, since (day of the 500th disk), wait (days to its 50th failure), failures (in the year after), borrowed and own50 (failures found, of 100,
    without and with these 50 in the lesson), false_others and false_own (false alarms per 100 healthy disks in two weeks, with a limit from other types and with its own), counted (yes, or beside the verdicts)"""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "types.csv"), encoding="utf-8", newline="") as f:
        return [{k: v if k in ("type", "maker", "since", "counted") else float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def points_of(model):
    if isinstance(model, str):
        if model not in POINTS:
            raise ValueError(f"model is 'borrowed', 'equal', or twelve numbers of your own, not {model!r}")
        return POINTS[model]
    p = np.asarray(model, float)
    if p.shape != (12,) or not np.isfinite(p).all():
        raise ValueError("a model of your own is twelve numbers: points for the six counters, then for their rises within a week")
    return p


def score(numbers, points):
    """weighted sum of the twelve small numbers; rounded, so that equal readings have equal scores on every machine"""
    return np.round(np.asarray(numbers, float) @ points, 9)


def limit(scores, target, weights=None):
    """The score at which the promised share of the given healthy cases is reached: (value, part). All scores above the value belong to the share, and the part `part` of those that stand exactly at it.
    Our experiments count with the part (ties by lot); an Alarm leaves the ties alone, so it never calls more than the promised share of the healthy windows behind its limit."""
    z = np.asarray(scores, float)
    w = np.ones(len(z)) if weights is None else np.asarray(weights, float)
    o = np.argsort(-z, kind="stable")
    c = np.cumsum(w[o])
    want = target * c[-1]
    v = z[o][min(int(np.searchsorted(c, want, side="right")), len(z) - 1)]
    return float(v), float(np.clip((want - w[z > v].sum()) / w[z == v].sum(), 0, 1))


class Call:
    """One disk with an alarm: disk, kind, day, score, limit (None: any error count is an alarm) and why (the counters behind it)"""

    def __init__(self, **k):
        self.__dict__.update(k)

    def __repr__(self):
        return f"{self.disk}: score {self.score:.1f}" + (f", limit {self.limit:.1f}" if self.limit is not None else "") + f"; {self.why}"


def _why(raw, before, parts):
    """the counters of a reading that stand above zero, the one that adds most to the score first, with their rise within a week"""
    said = []
    for k in sorted(range(6), key=lambda k: -parts[k]):
        if raw[k] > 0:
            up = raw[k] - before[k] if before is not None and not np.isnan(before[k]) else 0
            said.append(f"{raw[k]:,.0f} {NAMES[COUNTERS[k]]}" + (f" (+{up:,.0f} in a week)" if up > 0 else "") if raw[k] < 65536 or k != 2 else f"{NAMES['188']} (raw value {raw[k]:.0f})")      # some makers pack three counts into this one
    return ", ".join(said) or "no error count"


def rank(readings, model="borrowed", on=None, days=WINDOW):
    """All disks in service that reported in the two weeks up to the day `on` (default: the last one), the most suspicious first."""
    r, end, points = readings, readings.last if on is None else _whole(on), points_of(model)
    row, z = r.worst(points, end, days)
    errors = r.errors(end, days)
    before, out = r.before(), []
    for d in np.flatnonzero(row >= 0):
        name, i = str(r.names[d]), row[d]
        if r.failed.get(name, end + 1) <= end:
            continue
        parts = r.numbers[i] * points
        out.append(Call(disk=name, kind=str(r.kinds[d]), day=r.date(r.day[i]), score=float(z[i]), limit=None, errors=bool(errors[d]), why=_why(r.raw[i], r.raw[before[i]] if before[i] >= 0 else None, parts[:6] + parts[6:])))
    return sorted(out, key=lambda c: (-c.score, c.disk))


class Limit:
    """What an Alarm knows about one disk type: value (None: too few healthy windows, any error count is an alarm), windows (number of healthy windows behind it),
    plain (share of them that the plain rule, any error count, would call)"""

    def __init__(self, value, windows, plain):
        self.value, self.windows, self.plain = value, windows, plain


class Alarm:
    """A failure alarm for disks. Every disk type gets a limit of its own, set on its own healthy disks.

    readings  Readings of at least the last 51 days; three months are better
    target    share of the healthy disks that may get a false alarm within two weeks: 0.01 is one in a hundred
    model     "borrowed" (points learned from the failures of other disk types), "equal" (every number counts the same), or twelve points of your own
    on        the day on which the limits are set (default: the last day of the readings)

    Behind a limit stands one window of two weeks for each healthy disk, one that ended at least 30 days ago. A type with fewer than 100 such windows gets no limit yet;
    until then any error count (attributes 5, 187, 188, 197, 198) is an alarm. Disks grow older, so set the limits again every three months."""

    def __init__(self, readings, target=0.01, model="borrowed", on=None):
        if not 0 < target < 0.5:
            raise ValueError(f"target is a share: one false alarm for a hundred healthy disks is 0.01, not {target}")
        self.readings, self.target, self.points, self.limits = readings, target, points_of(model), {}
        r, self.on = readings, readings.last if on is None else _whole(on)
        self.silent = [str(n) for n in r.names[~r.gone(self.on) & (r.latest(self.on) < self.on - 7)]]      # stopped to report and nobody has written down why: neither healthy nor failed
        end = r.windows(self.on - KNOWN - WINDOW * np.arange(4))
        healthy = (end >= 0) & ~r.gone(self.on) & ~np.isin(r.names, self.silent)
        row, z = r.worst(self.points, end)
        plain = r.errors(end)
        for k in sorted(set(r.kinds.tolist())):
            d = np.flatnonzero(healthy & (r.kinds == k) & (row >= 0))
            self.limits[k] = Limit(limit(z[row[d]], target)[0] if len(d) >= FEW else None, len(d), float(plain[d].mean()) if len(d) else None)

    def check(self, readings=None, on=None, days=WINDOW):
        """The disks with an alarm in the two weeks up to the day `on`, the most suspicious first. readings: newer ones than those behind the limits, if you have them."""
        out = []
        for c in rank(readings or self.readings, self.points, on, days):
            known = self.limits.get(c.kind)
            c.limit = known.value if known else None
            if c.errors if c.limit is None else c.score > c.limit:
                out.append(c)
        return out

    def __str__(self):
        said, share = [], f"{100 * self.target:g}"
        for k, m in self.limits.items():
            plain = f"any error count would call {100 * m.plain:.1f} of 100 of them" if m.plain is not None else ""
            if m.value is None:
                said.append(f"{k}: {m.windows} healthy disks so far, {FEW} are needed for a limit; until then any error count is an alarm")
            else:
                said.append(f"{k}: alarm above {m.value:.1f}, aims at {share} false alarms per 100 healthy disks in two weeks, set on {m.windows:,} healthy disks" + (" (shaky, 1,000 are better)" if m.windows < ENOUGH else "") + f"; {plain}")
        if self.silent:
            said.append(f"{len(self.silent)} disks have stopped to report and are not marked as failed; they stand behind no limit")
        return "\n".join(said)


def replay(readings, target=0.01, model="borrowed", every=91):
    """What the alarm would have done with your own history: the limits are set anew every `every` days with what was known on that day, and used until the next time.
    A failure is found if the disk stood above the limit within the two weeks up to the day before it failed. False alarms are counted on one window of two weeks for each disk that did not fail in the
    30 days after it. Returns for each disk type a dictionary: failures, found, healthy windows, false alarms, and the periods one by one."""
    r, out = readings, {k: {"failures": 0, "found": 0, "healthy windows": 0, "false alarms": 0, "periods": []} for k in sorted(set(readings.kinds.tolist()))}
    fail = np.array([r.failed.get(n, 1 << 60) for n in r.names.tolist()])
    begin = int(r.day.min())
    starts = list(range(begin, r.last + 1, every))
    if len(starts) > 1 and r.last + 1 - starts[-1] < WINDOW:                 # the last days belong to the period before them
        starts.pop()
    for u, v in zip(starts, [*starts[1:], r.last + 1]):
        alarm = Alarm(r, target, model, on=u)
        dies = (fail > u) & (fail <= v)
        end = r.windows([e for e in range(u + WINDOW - 1, v - KNOWN, WINDOW)] or [begin])      # a window whose next 30 days are not over is not counted
        for lives, ends in ((False, np.where(dies, fail - 1, -1)), (True, np.where((end >= 0) & (fail > end + KNOWN), end, -1))):
            row, z = r.worst(alarm.points, ends)
            some = r.errors(ends)
            for k, m in alarm.limits.items():
                d = np.flatnonzero((row >= 0) & (r.kinds == k))
                n = int((z[row[d]] > m.value).sum() if m.value is not None else some[d].sum())
                if not lives:
                    out[k]["periods"].append({"from": r.date(u), "to": r.date(v - 1), "limit": m.value, "failures": int((dies & (r.kinds == k)).sum()), "found": n})
                else:
                    out[k]["periods"][-1].update({"healthy windows": len(d), "false alarms": n})
                    for name in ("failures", "found", "healthy windows", "false alarms"):
                        out[k][name] += out[k]["periods"][-1][name]
    return out
