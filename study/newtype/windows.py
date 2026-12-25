"""Fortnights of disks. A quarter is cut into six fortnights, and every disk of a type gets one of them by a number that is computed from its serial number; up to 5,000 disks for each type and quarter are kept (healthy fortnights, as long as no failure follows).
Before every recorded failure of these types stand the 14 days up to the day before the flag (failing fortnights). For every day of a fortnight we keep twelve small numbers: six error counters v and their rises u within seven days, both as round(4 log2(1 + value)).
Nearly all fortnights are zero throughout; only rows with a number above zero are stored."""
import os
os.environ.setdefault("POLARS_MAX_THREADS", "1")
import datetime as dt, json, sys, time
import numpy as np, polars as pl
from . import record as D
LEN, PARTS, MOST = 14, 6, int(os.environ.get("NT_MOST", 5000)); C = [f"c{i}" for i in range(6)]
def small(e): return ((e.fill_null(0).clip(0).cast(pl.Float64) + 1).log(2) * 4).round(0).cast(pl.UInt8)
def path(day): return f"{D.PQ}/{day}.parquet"
def convert(a):
    """One daily table. One that cannot be read comes back with the reason; the day then counts as missing."""
    try: return read(*a)
    except Exception as e: return a[0], None, f"{type(e).__name__}: {e}"[:300]
def read(day, where):
    """Disk number, type, flag, six counters. Returns the disks in service by type and the flagged disks."""
    t = D.table(where, D.COUNTERS)
    t = t.select(pl.Series("id", D.number(t["serial_number"].to_list()), dtype=pl.UInt64), pl.col("model"), (pl.col("failure").cast(pl.Float64, strict=False).fill_null(0) > 0).alias("f"), *[pl.col(c).cast(pl.Float64, strict=False).cast(pl.Int64, strict=False).alias(n) for c, n in zip(D.COUNTERS, C)])
    names = {m: D.kind(m) for m in t["model"].unique().to_list()}; t = t.with_columns(pl.col("model").replace_strict(names, return_dtype=pl.String).alias("type")).drop("model"); t.write_parquet(path(day), compression="zstd", compression_level=1)
    n = t.group_by("type").agg(pl.len()).sort("type").rows(); g = t.filter(pl.col("f")); return day, n, list(zip(g["id"].to_list(), g["type"].to_list()))
def draw(a):
    """Disks that get the fortnight which starts on this day: in service on it and seven days before."""
    q, f, day, before = a; t = pl.read_parquet(path(day), columns=["id", "type"]); i = t["id"].to_numpy(); t = t.filter(pl.Series(D.mix(i, q, 11) % np.uint64(PARTS) == f)); t = t.join(pl.read_parquet(path(before), columns=["id"]), on="id", how="semi", maintain_order="left"); return q, f, t["id"].to_numpy(), t["type"].to_list()
def rows(a):
    """The rows of one day that belong to a fortnight. Returns the fortnights that have a row on this day, and those with a number above zero with the twelve numbers."""
    day, before, ids, w = a; need = pl.DataFrame({"id": ids, "w": w}); t = need.join(pl.read_parquet(path(day), columns=["id", *C]), on="id", how="inner")
    if before: t = t.join(pl.read_parquet(path(before), columns=["id", *C]).rename({c: "b" + c for c in C}), on="id", how="left")
    else: t = t.with_columns([pl.lit(None, dtype=pl.Int64).alias("b" + c) for c in C])
    t = t.select("w", *[small(pl.col(c)).alias(c) for c in C], *[small(pl.col(c) - pl.col("b" + c)).alias("u" + c) for c in C]).sort("w"); x = t.drop("w").to_numpy(); v = t["w"].to_numpy(); k = x.any(1); return day, v, v[k], x[k]
def build(folder):
    """Reads the archives and writes fortnights.npz and note.json into the folder."""
    zips, files = D.get(); tab = D.tables(zips); os.makedirs(D.PQ, exist_ok=True); os.makedirs(folder, exist_ok=True)
    with D.pool() as p:
        got = sorted(p.imap_unordered(convert, list(tab.items()), chunksize=2)); unread = [(g[0], g[2]) for g in got if g[1] is None]; got = [g for g in got if g[1] is not None]; D.say("tables", len(got), "not read:", unread[:40]); assert len(unread) <= 40; days = [g[0] for g in got]; num = {d: D.date(d).toordinal() for d in days}; there = {v: k for k, v in num.items()}; flag, first = {}, num[days[0]]
        for d, _, g in got:
            for i, t in sorted(g): flag.setdefault(i, (num[d], t))
        count = {}                                                          # (type, quarter) -> disks in service by day
        for d, n, _ in got:
            for t, m in n: count.setdefault((t, D.quarter(D.date(d))), []).append(m)
        big = {k for k, v in count.items() if max(v) >= D.LEAST and D.maker(k[0]) != "other"}; quarters = sorted({k[1] for k in count}); ask = []; last = num[days[-1]]
        near = lambda x: next((there[y] for y in range(x, x + 4) if y in there), None)
        for qi, q in enumerate(quarters):
            a = dt.date(int(q[:4]), 3 * int(q[5]) - 2, 1).toordinal()
            for f in range(PARTS):
                s = a + LEN * f; x, y = near(s), near(s - 7)
                if x and y and s - 7 >= first and s + LEN - 1 <= last: ask.append((int(q[:4]) * 4 + int(q[5]), f, x, y))
        H = []; name = {int(q[:4]) * 4 + int(q[5]): q for q in quarters}; start = lambda q, f: dt.date(int(name[q][:4]), 3 * int(name[q][5]) - 2, 1).toordinal() + LEN * f; pick = {}
        for q, f, ids, types in p.imap_unordered(draw, ask, chunksize=1):
            for t in sorted(set(types)):
                if (t, name[q]) in big: i = ids[np.array([x == t for x in types])]; pick.setdefault((t, q), []).append((i, np.full(len(i), f)))
        D.say("drawn")
        types = sorted({k[0] for k in pick} | {k[0] for k in big}); code = {t: k for k, t in enumerate(types)}
        for (t, q), v in sorted(pick.items()):
            i, f = np.concatenate([x[0] for x in v]), np.concatenate([x[1] for x in v]); o = np.lexsort((i, D.mix(i, q, 12)))[:MOST]; n = len(o)
            H.append((np.full(n, code[t]), np.zeros(n, int), np.array([start(q, b) for b in range(PARTS)])[f[o]], i[o], np.full(n, np.mean(count[(t, name[q])]) / n)))
        z = [(code[t], j - LEN, i) for i, (j, t) in flag.items() if t in code and j - LEN - 7 >= first]
        H.append((np.array([x[0] for x in z], int), np.ones(len(z), int), np.array([x[1] for x in z], int), np.array([x[2] for x in z], np.uint64), np.ones(len(z)))); ty, fail, st, ids, weight = (np.concatenate([h[k] for h in H]) for k in range(5))
        o = np.lexsort((ids, st, fail, ty)); ty, fail, st, ids, weight = ty[o], fail[o], st[o], ids[o], weight[o]; fi = np.array(sorted(flag), np.uint64); fd = np.array([flag[int(i)][0] for i in fi], np.int32); at = np.minimum(np.searchsorted(fi, ids), len(fi) - 1)
        W = {"type": ty.astype(np.int16), "fail": fail.astype(np.int8), "start": st.astype(np.int32), "flag": np.where(fi[at] == ids, fd[at], 0).astype(np.int32), "weight": weight.astype(np.float32)}; H = ids; st = W["start"]; o = np.argsort(st, kind="stable"); jobs = []
        for d in days: a, b = np.searchsorted(st[o], [num[d] - LEN + 1, num[d] + 1]); w = np.sort(o[a:b]); jobs.append((d, there.get(num[d] - 7), ids[w], w.astype(np.int64))) if len(w) else None
        D.say("fortnights", len(H), "failing", int(W["fail"].sum())); nr = np.zeros(len(H), np.int8); parts = []
        for d, have, w, x in p.imap_unordered(rows, jobs, chunksize=2): nr[have] += 1; parts.append((w, (num[d] - st[w]).astype(np.int8), x))
    w, pos, X = (np.concatenate([p[k] for p in parts]) for k in range(3)); o = np.lexsort((pos, w)); w, pos, X = w[o], pos[o], X[o]; nz = np.bincount(w, minlength=len(H)).astype(np.int8)
    np.savez(f"{folder}/fortnights.npz", types=np.array(types), days=np.array(sorted(num.values()), np.int32), rows=nr, stored=nz, pos=pos, X=X, **W)
    serve = {}
    for d, n, _ in got[::7]:
        for t, m in n: serve.setdefault(t, []).append([num[d], m]) if t in code else None
    note = {"archives": files, "days": len(days), "days_not_read": unread, "first_day": days[0], "last_day": days[-1], "types": len(types), "fortnights": len(H), "failing": int(W["fail"].sum()), "stored_rows": len(X), "all_zero": float((nz == 0).mean()), "seconds": round(time.time() - D.T0), "in_service_by_week": serve}; json.dump(note, open(f"{folder}/note.json", "w"), indent=0); D.say("written", {k: v for k, v in note.items() if k not in ("archives", "in_service_by_week")})
if __name__ == "__main__": build(sys.argv[1] if len(sys.argv) > 1 else "fort")
