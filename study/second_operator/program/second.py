"""Fortnights of the second operator (SMART-Z, https://osf.io/24y6g), drawn by the rules of the first study from its reduced tables: scans.parquet (disk, day, type, class), counters.parquet (disk, day, six raw counters), offline.parquet (disk, last day).
What had to be adapted, because the disks are scanned once a day at best and with gaps:
  quarters      three months each from 1 March 2017, cut into six fortnights; a disk gets one of them by its number
  in service    at least one scan in the seven days before the fortnight and one in it (first study: a row on the first day and seven days before)
  rise          value of a day minus the last value that is 7 to 13 days old (first study: exactly 7 days)
  failure       the disk stands in the operator's list of offline disks; the 14 days up to the day before its last day are its failing fortnight
Usage: python second.py FOLDER_OF_THE_TABLES OUT_FOLDER [CLASS]"""
import datetime as dt, json, os, sys
os.environ.setdefault("POLARS_MAX_THREADS", "4")
import numpy as np, polars as pl
from newtype import record as D
from newtype.models import Fortnights, given
from newtype.pack import read, same, write
E0 = dt.date(1970, 1, 1).toordinal(); LEN, PARTS, MOST = 14, 6, int(os.environ.get("SO_MOST", 5000)); QUARTERS = [dt.date(2017, 3, 1), dt.date(2017, 6, 1), dt.date(2017, 9, 1), dt.date(2017, 12, 1), dt.date(2018, 3, 1)]; Q0 = [q.toordinal() for q in QUARTERS]
def small(e): return ((e.fill_null(0).clip(0).cast(pl.Float64) + 1).log(2) * 4).round(0).cast(pl.UInt8)
def build(tables, cls="SATA_HD"):
    s = pl.read_parquet(f"{tables}/scans.parquet").filter(pl.col("class") == cls).with_columns(pl.col("day") + E0); kinds = {m: D.kind(m) for m in s["model"].unique().to_list()}; s = s.with_columns(pl.col("model").replace_strict(kinds, return_dtype=pl.String).alias("type")); first, last = int(s["day"].min()), int(s["day"].max())
    disk = s.group_by("id").agg(pl.col("type").first(), pl.col("day").min().alias("a")).sort("id"); o = pl.read_parquet(f"{tables}/offline.parquet").drop_nulls().join(disk, on="id", how="inner").sort("id").with_columns((pl.col("off") + E0).cast(pl.Int32).alias("off")); types = sorted(set(kinds.values())); code = {t: k for k, t in enumerate(types)}; off = dict(o.select("id", "off").rows())
    W = []                                                                  # type, fail, start, disk, weight
    for q in range(4):
        got = {}; inside = s.filter((pl.col("day") >= Q0[q]) & (pl.col("day") < Q0[q + 1])).group_by("type", "day").len(); there = dict(inside.group_by("type").agg(pl.col("len").mean()).rows())
        for f in range(PARTS):
            x = Q0[q] + LEN * f
            if x - 7 < first or x + LEN - 1 > last: continue
            w = s.filter((pl.col("day") >= x - 7) & (pl.col("day") < x + LEN)).group_by("id").agg((pl.col("day") < x).any().alias("before"), (pl.col("day") >= x).any().alias("in"), pl.col("type").first()).filter(pl.col("before") & pl.col("in")).sort("id"); i = w["id"].to_numpy(); k = D.mix(i, 100 + q, 11) % np.uint64(PARTS) == f
            for t, j in zip(np.array(w["type"].to_list(), object)[k], i[k]): got.setdefault(t, []).append((x, j))
        for t in sorted(got):
            x, i = np.array([g[0] for g in got[t]]), np.array([g[1] for g in got[t]], np.uint64); r = np.lexsort((i, D.mix(i, 100 + q, 12)))[:MOST]; W.append((np.full(len(r), code[t]), np.zeros(len(r), int), x[r], i[r], np.full(len(r), there[t] / len(r))))
    z = [(code[t], d - LEN, i) for i, d, t in o.select("id", "off", "type").rows() if d - LEN - 7 >= first]; W.append((np.array([a for a, *_ in z], int), np.ones(len(z), int), np.array([b for _, b, _ in z], int), np.array([c for *_, c in z], np.uint64), np.ones(len(z))))
    ty, fail, st, ids, weight = (np.concatenate([w[k] for w in W]) for k in range(5)); r = np.lexsort((ids, st, fail, ty)); ty, fail, st, ids, weight = ty[r], fail[r], st[r], ids[r], weight[r]
    F = pl.DataFrame({"id": ids, "w": np.arange(len(ids)), "start": st.astype(np.int32)}); C = [f"c{i}" for i in range(6)]; c = pl.read_parquet(f"{tables}/counters.parquet").with_columns((pl.col("day") + E0).cast(pl.Int32).alias("day")).join(F.select("id").unique(), on="id", how="semi").sort("id", "day")
    old = c.select("id", pl.col("day").alias("then"), *[pl.col(x).alias("b" + x) for x in C]).sort("id", "then"); c = c.with_columns((pl.col("day") - 7).alias("ago")).sort("id", "ago").join_asof(old, left_on="ago", right_on="then", by="id", strategy="backward", tolerance=6, check_sortedness=False)
    c = c.select("id", "day", *[small(pl.col(x)).alias(x) for x in C], *[small(pl.col(x) - pl.col("b" + x)).alias("u" + x) for x in C])
    # the days of each fortnight that have a scan
    k = F.join(s.select("id", "day").unique().cast({"day": pl.Int32}), on="id", how="inner").filter((pl.col("day") >= pl.col("start")) & (pl.col("day") < pl.col("start") + LEN)); rows = np.bincount(k["w"].to_numpy(), minlength=len(ids)); v = k.join(c, on=["id", "day"], how="left").sort("w", "day"); X = v.select([pl.col(x).fill_null(0) for x in [*C, *["u" + x for x in C]]]).to_numpy(); some = X.any(1); w = v["w"].to_numpy()[some]
    out = {"types": np.array(types), "days": np.arange(first, last + 1, dtype=np.int32), "type": ty.astype(np.int16), "fail": fail.astype(np.int8), "start": st.astype(np.int32), "flag": np.array([off.get(int(i), 0) for i in ids], np.int32), "weight": weight.astype(np.float32), "rows": rows.astype(np.int8), "stored": np.bincount(w, minlength=len(ids)).astype(np.int8), "pos": (v["day"].to_numpy() - st[v["w"].to_numpy()])[some].astype(np.int8), "X": X[some].astype(np.uint8)}
    end = dict(s.group_by("id").agg(pl.col("day").max()).rows()); later = np.array([f == 1 and end[int(i)] > off[int(i)] for i, f in zip(ids, fail)])          # scanned again after its last day in the list
    note = {"class": cls, "first_day": str(dt.date.fromordinal(first)), "last_day": str(dt.date.fromordinal(last)), "types": len(types), "disks": disk.height, "offline_disks": o.height, "fortnights": len(ids), "failing": int(fail.sum()), "healthy_by_type_and_quarter": {t: [int(((ty == code[t]) & (fail == 0) & (st >= Q0[q]) & (st < Q0[q + 1])).sum()) for q in range(4)] for t in types}, "failing_by_type_and_quarter": {t: [int(((ty == code[t]) & (fail == 1) & (st + LEN >= Q0[q]) & (st + LEN < Q0[q + 1])).sum()) for q in range(4)] for t in types}, "failing_without_a_scan": int((rows[fail == 1] == 0).sum()), "scan_days_in_a_fortnight": {"healthy": float(rows[fail == 0].mean()), "failing": float(rows[fail == 1].mean())}}
    note["failing_scanned_again_later"] = int(later.sum()); return out, note, later
if __name__ == "__main__":
    out, note, later = build(sys.argv[1], *sys.argv[3:4]); os.makedirs(sys.argv[2] + "/pack", exist_ok=True); np.save(sys.argv[2] + "/pack/later.npy", later); np.savez(f"{sys.argv[2]}/fortnights.npz", **out); json.dump(note, open(f"{sys.argv[2]}/note.json", "w"), indent=0); S = Fortnights(f"{sys.argv[2]}/fortnights.npz"); write(S, sys.argv[2] + "/pack"); print(json.dumps(note)[:3000]); print("fortnights kept:", len(S.type), "read back equal:", same(S, read(sys.argv[2] + "/pack")))
