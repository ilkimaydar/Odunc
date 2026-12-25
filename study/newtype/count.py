"""The count, once, before the design is sealed: which disk types have a visible beginning, and when did their first failures come?
Read from the archives: date, serial number (turned into a number in memory, not stored), model, capacity, failure flag, and for the five error counters only whether the field is filled, never its value.
Printed for each type: whether it was there on the first day of the record; the day on which its 500th disk is in service; its disks in service at the end of each quarter; the days of its 5th, 10th, 20th, 30th and 50th recorded failure; its recorded failures in the 365 days after the 30th and after the 50th; the share of rows with the counters 5, 197 and 198 filled. Nothing else.
Rule, written before the run: a type counts for k (50, otherwise 30) if its beginning is visible, if its k-th failure has 365 days behind it in the record with at least 30 failures, and if each of the three counters is filled in nine of ten rows. At least 16 types in at least 10 families: k = 50. Fewer: k = 30 by the same rule. Still fewer: stop.
Words: disks of 2 TB and more. In service on a day: the disk has a row. There on the first day: at least 100 disks of the type have a row on it (settings NT_THERE, NT_LEAST for tests). A disk fails on the day of its first flag."""
import hashlib, json, os, sys, time
import numpy as np, polars as pl
from . import record as D
FIVE = ["smart_5_raw", "smart_187_raw", "smart_188_raw", "smart_197_raw", "smart_198_raw"]; SHOWN = ["smart_5_raw", "smart_197_raw", "smart_198_raw"]
THERE, NEED, TYPES, FAMILIES = int(os.environ.get("NT_THERE", 100)), int(os.environ.get("NT_AFTER", 30)), int(os.environ.get("NT_TYPES", 16)), int(os.environ.get("NT_FAMILIES", 10)); KS = (5, 10, 20, 30, 50); YEAR = int(os.environ.get("NT_YEAR", 365))
def day(a):
    """A daily table that cannot be read comes back with the reason; the day then counts as missing."""
    try: return read(*a)
    except Exception as e: return a[0], None, f"{type(e).__name__}: {e}"[:300], []
def read(d, where):
    t = D.table(where, FIVE).with_columns([(pl.col(c).str.strip_chars().str.len_chars() > 0).fill_null(False).alias(c) for c in FIVE])     # the value is dropped here
    g = t.group_by("model").agg(pl.len().alias("n"), *[pl.col(c).sum() for c in FIVE]).sort("model"); f = t.filter(pl.col("failure").cast(pl.Float64, strict=False) > 0)
    return d, g.rows(), D.number(f["serial_number"].to_list()).tolist() if f.height else [], f["model"].to_list()
def tally(got):
    """got: one entry for each day, in order of time. Returns the days and, for each type, counts by day, filled fields and the days of the recorded failures."""
    days = [g[0] for g in got]; T = {}; seen = set()
    for j, (d, rows, ids, models) in enumerate(got):
        for m, n, *full in rows: t = T.setdefault(D.kind(m), {"n": np.zeros(len(got), int), "full": np.zeros(5, int), "fails": []}); t["n"][j] += n; t["full"] += full
        for i, m in sorted(zip(ids, models)):
            if i not in seen: seen.add(i); T[D.kind(m)]["fails"].append(j)
    return days, T
def judge(days, T):
    at = np.array([D.date(d).toordinal() for d in days]); quarters = {}
    for j, d in enumerate(days): quarters[D.quarter(D.date(d))] = j
    out = []
    for name in sorted(T):
        t = T[name]; n, big = t["n"], np.flatnonzero(t["n"] >= D.LEAST)
        if not len(big) or D.maker(name) == "other": continue
        f = at[t["fails"]]; r = {"type": name, "maker": D.maker(name), "family": D.family(name), "there_on_the_first_day": bool(n[0] >= THERE), "day_of_500th_disk": days[big[0]], "failures": {}, "failures_in_the_365_days_after": {}, "filled": {c: round(float(t["full"][FIVE.index(c)] / n.sum()), 4) for c in SHOWN}, "disks_at_the_end_of_each_quarter": {q: int(n[j]) for q, j in quarters.items() if n[j]}}
        for k in KS: r["failures"][k] = None if len(f) < k else days[t["fails"][k - 1]]
        for k in (30, 50): r["failures_in_the_365_days_after"][k] = None if len(f) < k else int(((f > f[k - 1]) & (f <= f[k - 1] + YEAR)).sum())
        ok = not r["there_on_the_first_day"] and big[0] > 0 and min(r["filled"].values()) >= .9; r["counts"] = {k: bool(ok and len(f) >= k and f[k - 1] + YEAR <= at[-1] and r["failures_in_the_365_days_after"][k] >= NEED) for k in (30, 50)}; out.append(r)
    k = None
    for x in (50, 30):
        c = [r for r in out if r["counts"][x]]
        if len(c) >= TYPES and len({r["family"] for r in c}) >= FAMILIES: k = x; break
    return out, k
def main():
    z, files = D.get(); t = D.tables(z); os.makedirs(D.OUT, exist_ok=True); D.say("days", len(t), "from", next(iter(t)), "to", list(t)[-1])
    with D.pool() as p:
        got = []
        for g in p.imap_unordered(day, list(t.items()), chunksize=4):
            got.append(g)
            if len(got) % 500 == 0: D.say("days read", len(got))
    got.sort(key=lambda g: g[0]); unread = [(g[0], g[2]) for g in got if g[1] is None]; got = [g for g in got if g[1] is not None]; print("days that could not be read:", len(unread), unread[:40]); assert len(unread) <= 40; days, T = tally(got); out, k = judge(days, T); rows = sum(int(v["n"].sum()) for v in T.values())
    for r in out: print(json.dumps(r))
    chosen = [(r["type"], r["family"], r["failures"][k]) for r in out if k and r["counts"][k]]; text = "\n".join("\t".join(map(str, c)) for c in chosen) + "\n"; note = {"archives": files, "days": len(days), "days_not_read": unread, "first_day": days[0], "last_day": days[-1], "rows": rows, "types_with_500_disks": len(out), "types_for_50": sum(r["counts"][50] for r in out), "types_for_30": sum(r["counts"][30] for r in out), "families_for_50": len({r["family"] for r in out if r["counts"][50]}), "families_for_30": len({r["family"] for r in out if r["counts"][30]}), "k": k, "types": chosen, "sha256_of_the_list": hashlib.sha256(text.encode()).hexdigest(), "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - D.T0)}
    open(f"{D.OUT}/types.tsv", "w").write(text); json.dump({**note, "table": out}, open(f"{D.OUT}/count.json", "w"), indent=0); json.dump({x: note[x] for x in note if x not in ("archives", "types")}, open(f"{D.OUT}/result.json", "w")); D.say("k =", k, "types", len(chosen), "families", len({c[1] for c in chosen}), "list", note["sha256_of_the_list"])
if __name__ == "__main__": main()
