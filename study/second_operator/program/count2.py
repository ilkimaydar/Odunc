#!/usr/bin/env python3
"""The second operator (SMART-Z, https://osf.io/24y6g, CC-BY 4.0): files, form, and a count of disks, scans and offline disks by type and month, before any plan is sealed.
Of the counters only the form of the raw value and whether it is there are printed; of the offline disks only type, day, and whether they were still scanned. No counter is related to an offline disk.
Keeps on the machine, for the sealed run: scans.parquet (disk as a number, day, type), counters.parquet (disk, day, six raw counters), offline.parquet. Serial numbers and addresses are not kept.
Usage: count2.py KEEP_FOLDER      Settings: SO_LOCAL (folder with the files, for tests), SO_LEAST"""
import collections, datetime as dt, hashlib, json, os, re, shutil, subprocess, sys, time, urllib.request
os.environ.setdefault("POLARS_MAX_THREADS", "4")
import numpy as np, polars as pl, pyarrow as pa, pyarrow.csv as pc
from concurrent.futures import ThreadPoolExecutor
from newtype import record as D
T0 = time.time(); KEEP = sys.argv[1]; LOCAL = os.environ.get("SO_LOCAL"); IDS = [5, 187, 188, 197, 198, 199]; R = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}; os.makedirs("out", exist_ok=True); os.makedirs(KEEP, exist_ok=True); RAW = KEEP + "/raw"; os.makedirs(RAW, exist_ok=True); UA = {"User-Agent": "dataset-count/1.0 (one-time download)"}
def say(*a): print(f"{time.time() - T0:7.1f}s", *[str(x)[:1800] for x in a], flush=True)
def save(): json.dump(R, open("out/result.json", "w"), ensure_ascii=False, indent=0, default=str)
def js(u):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60) as r: return json.load(r)
        except Exception as e: err = e; time.sleep(5 * (k + 1))
    say("not read:", u, err); return None
# 1 files
def listing(u, path=""):
    out = []
    while u:
        d = js(u)
        if not d: break
        for f in d.get("data", []):
            a = f["attributes"]
            if a.get("kind") == "folder": out += listing(f["relationships"]["files"]["links"]["related"]["href"], path + a["name"] + "/")
            else: out.append({"name": path + a["name"], "size": a.get("size"), "sha256": (a.get("extra", {}).get("hashes") or {}).get("sha256"), "md5": (a.get("extra", {}).get("hashes") or {}).get("md5"), "changed": a.get("date_modified"), "url": f["links"].get("download")})
        u = (d.get("links") or {}).get("next")
    return out
def load(f):
    p = RAW + "/" + f["name"].replace("/", "__")
    if os.path.exists(p) and os.path.getsize(p) == f["size"]: say("already here", f["name"]); return p          # left by a run that was cut off
    for k in range(5):
        try:
            h = hashlib.sha256(); n = 0
            with urllib.request.urlopen(urllib.request.Request(f["url"], headers=UA), timeout=120) as r, open(p + ".part", "wb") as o:
                while b := r.read(1 << 22): o.write(b); h.update(b); n += len(b)
            os.replace(p + ".part", p)
            if f["size"] and n != f["size"]: raise IOError(f"{n} of {f['size']} bytes")
            f["sha256_here"] = h.hexdigest(); say("loaded", f["name"], n, "SHA-256 as published" if f["sha256"] == f["sha256_here"] else ("SHA-256 " + f["sha256_here"] + " published " + str(f["sha256"]))); return p
        except Exception as e: err = e; time.sleep(10 * (k + 1))
    raise RuntimeError(f"{f['name']}: {err}")
if LOCAL: paths = sorted(os.path.join(LOCAL, x) for x in os.listdir(LOCAL)); R["files"] = paths
else:
    for kind in ("nodes", "registrations"):
        d = js(f"https://api.osf.io/v2/{kind}/24y6g/")
        if d: break
    a = d["data"]["attributes"]; l = d["data"].get("relationships", {}).get("license", {}).get("links", {}).get("related", {}).get("href"); l = js(l) if l else None; R["repository"] = {"kind": kind, "title": a.get("title"), "description": (a.get("description") or "")[:1500], "created": a.get("date_created"), "changed": a.get("date_modified"), "public": a.get("public"), "licence": l["data"]["attributes"].get("name") if l else None, "licence_note": a.get("node_license")}; say("repository", json.dumps(R["repository"], ensure_ascii=False))
    F = listing(f"https://api.osf.io/v2/{kind}/24y6g/files/osfstorage/"); R["files"] = F; save()
    for f in F: say("file", f["name"], f["size"], f["sha256"], f["changed"])
    say("files", len(F), "together", sum(f["size"] or 0 for f in F), "bytes; free on this disk", shutil.disk_usage(".").free)
    with ThreadPoolExecutor(3) as ex: paths = list(ex.map(load, F))
    save()
for p in list(paths):          # packed files
    if re.search(r"\.(zip|7z|rar|tar|tgz|gz|bz2|xz)(\.\d+)?$", p, re.I):
        d = p + "_open"; os.makedirs(d, exist_ok=True); tool = next((t for t in ("7z", "7za", "7zr", "bsdtar", "unzip") if shutil.which(t)), None); r = subprocess.run({"unzip": ["unzip", "-o", p, "-d", d], "bsdtar": ["bsdtar", "-xf", p, "-C", d]}.get(tool, [tool, "x", "-y", f"-o{d}", p]), capture_output=True, text=True); say("unpacked", p, "with", tool, "return code", r.returncode, r.stdout[-200:], r.stderr[-300:]); new = [os.path.join(q, x) for q, _, fs in os.walk(d) for x in fs]; paths += new; R.setdefault("unpacked", []).extend([[x, os.path.getsize(x)] for x in new])
C = [p for p in paths if p.lower().endswith(".csv")]; say("tables", [(p, os.path.getsize(p)) for p in C])
# 2 form
def head(p):
    with open(p, "rb") as f: b = f.read(200000)
    h = b[:b.index(b"\n")].decode("utf-8-sig", "replace").strip("\r"); s = max(",\t;|", key=h.count); return [x.strip().strip('"') for x in h.split(s)], s, b
def mask(x): return re.sub(r"[A-Za-z]+", "a", re.sub(r"\d+", "9", x))[:60]
def pick(names, *want):
    low = {n.lower().strip(): n for n in names}
    for w in want:
        if w in low: return low[w]
    return next((n for n in names for w in want if w in n.lower()), None)
def stream(p, use):
    """the wanted columns in pieces, as text"""
    names, s, _ = head(p); bad = [0]
    def skip(r): bad[0] += 1; return "skip"
    rd = pc.open_csv(p, read_options=pc.ReadOptions(block_size=48 << 20, column_names=names, skip_rows=1), parse_options=pc.ParseOptions(delimiter=s, invalid_row_handler=skip), convert_options=pc.ConvertOptions(column_types={n: pa.binary() for n in names}, include_columns=use, strings_can_be_null=False))
    for b in rd: yield pl.from_arrow(pa.Table.from_batches([b])).with_columns([pl.col(c).cast(pl.String, strict=False).str.strip_chars(' "\r') for c in use])
    if bad[0]: R.setdefault("rows_skipped", {})[os.path.basename(p)] = bad[0]; say("rows with a wrong number of fields in", p, bad[0])
FORMS = ("%Y-%m-%d", "%Y/%m/%d", "%Y%m%d", "%d/%m/%Y", "%m/%d/%Y", "%Y.%m.%d")
def form(v):
    """which form does the time have?"""
    v = [x for x in v if x][:3000]
    def ok(f, x):
        try: d = dt.datetime.strptime(re.split(r"[ T]", x)[0][:8 if f == "%Y%m%d" else 10], f); return 2016 <= d.year <= 2019
        except ValueError: return False
    n = {f: sum(ok(f, x) for x in v) / max(1, len(v)) for f in FORMS}; n["seconds"] = sum(x.isdigit() and 1.45e9 < int(x) < 1.55e9 for x in v) / max(1, len(v)); n["milliseconds"] = sum(x.isdigit() and 1.45e12 < int(x) < 1.55e12 for x in v) / max(1, len(v)); return max(n, key=n.get), n
def day(c, f):
    if f in ("seconds", "milliseconds"): return ((pl.col(c).cast(pl.Int64, strict=False) // (1 if f == "seconds" else 1000) + 8 * 3600) // 86400).cast(pl.Int32)
    return pl.col(c).str.split(" ").list.first().str.split("T").list.first().str.slice(0, 8 if f == "%Y%m%d" else 10).str.to_date(f, strict=False).to_physical().cast(pl.Int32)
E0 = dt.date(1970, 1, 1); iso = lambda d: str(E0 + dt.timedelta(int(d))); tables = {}
for p in C:
    n, s, b = head(p); rows = [x.split(s) for x in b.decode("utf-8", "replace").splitlines()[1:400] if x.count(s) == len(n) - 1]; kind = "param" if pick(n, "smart_id") else "offline" if pick(n, "lastlogtime") else "base" if pick(n, "keyscantime") or pick(n, "model") else "other"; tables.setdefault(kind, []).append(p); ex = {h: collections.Counter(mask(r[i].strip('" \r')) for r in rows).most_common(4) for i, h in enumerate(n)}; R.setdefault("form", {})[os.path.basename(p)] = {"kind": kind, "separator": s, "columns": n, "forms": ex}; say("FORM", os.path.basename(p), kind, "sep", repr(s), n, "|", json.dumps(ex, ensure_ascii=False)[:1200])
save()
def words(c):
    """the raw value as one number: three words of 16 bits ('1 2 3', high to low, as smartctl prints counter 188) are put together as in the first operator's record; otherwise the leading number"""
    w = [pl.col(c).str.extract(r"^(\d+) (\d+) (\d+)$", i).cast(pl.Int64, strict=False) for i in (1, 2, 3)]; return pl.when(w[0].is_not_null()).then(w[0] * 2**32 + w[1] * 2**16 + w[2]).otherwise(pl.col(c).str.extract(r"^(\d+)", 1).cast(pl.Int64, strict=False))
def keyed(t, c): u = t[c].unique().drop_nulls().to_list(); return t.with_columns(pl.col(c).replace_strict(u, D.number(u), default=None, return_dtype=pl.UInt64).alias("id"))
# 3 scans
B = []
for p in tables.get("base", []):
    n = head(p)[0]; hd, tm, ty, mo, ca, bu = pick(n, "keyhdid", "hdid"), pick(n, "keyscantime", "scantime"), pick(n, "type"), pick(n, "model"), pick(n, "capacity"), pick(n, "bureau"); use = [x for x in dict.fromkeys((hd, tm, ty, mo, ca, bu)) if x]; f = None; say("scans: columns", dict(disk=hd, time=tm, type=ty, model=mo, capacity=ca, site=bu))
    for t in stream(p, use):
        if f is None: f, sh = form(t[tm].to_list()); R.setdefault("time_form", {})[os.path.basename(p)] = [f, sh]; say("time form", f, sh)
        t = keyed(t, hd).with_columns(day(tm, f).alias("day")); B.append(t.select("id", "day", pl.col(mo).alias("model").cast(pl.Categorical), pl.col(ty).alias("class").cast(pl.Categorical), pl.col(bu).alias("site").cast(pl.Categorical) if bu else pl.lit(None).alias("site"), pl.col(ca).alias("capacity").cast(pl.Categorical) if ca else pl.lit(None).alias("capacity")))
with pl.StringCache(): b = pl.concat(B, how="vertical_relaxed") if len({str(x.schema) for x in B}) == 1 else pl.concat([x.with_columns([pl.col(c).cast(pl.String) for c in ("model", "class", "site", "capacity")]) for x in B])
b = b.with_columns([pl.col(c).cast(pl.String) for c in ("model", "class", "site", "capacity")]); R["scans"] = {"rows": b.height, "without_a_day": int(b["day"].is_null().sum()), "without_a_disk": int(b["id"].is_null().sum()), "disks": b["id"].n_unique(), "first_day": iso(b["day"].min()), "last_day": iso(b["day"].max()), "days": b["day"].n_unique(), "disks_with_two_models": b.group_by("id").agg(pl.col("model").n_unique().alias("k")).filter(pl.col("k") > 1).height, "sites": b["site"].n_unique(), "classes": dict(b.group_by("class").agg(pl.col("id").n_unique()).rows())}; say("scans", R["scans"])
day_rows = b.group_by("id", "day").len(); R["scans"]["disk_days"] = day_rows.height; R["scans"]["scans_on_one_disk_day"] = {str(k): v for k, v in sorted(day_rows["len"].value_counts().rows())[:8]}
s = b.drop_nulls(["id", "day"]).sort("id", "day").unique(subset=["id", "day"], keep="last", maintain_order=True); who = s.group_by("id").agg(pl.col("model").drop_nulls().mode().sort().first(), pl.col("class").drop_nulls().mode().sort().first(), pl.col("site").drop_nulls().last(), pl.col("capacity").drop_nulls().last(), pl.col("day").min().alias("a"), pl.col("day").max().alias("z"), pl.len().alias("n")); del b
g = s.select((pl.col("day") - pl.col("day").shift(1).over("id")).alias("g")).drop_nulls()["g"]; cut = [1, 2, 3, 7, 14, 30, 60, 400]; R["gaps_in_days"] = {f"up to {c}": round(float((g <= c).mean()), 4) for c in cut}; who = who.with_columns((pl.col("z") - pl.col("a") + 1).alias("span")); R["disks_by_span"] = {str(q): [int(who["span"].quantile(q)), int(who["n"].quantile(q)), round(float((who["n"] / who["span"]).quantile(q)), 3)] for q in (.05, .25, .5, .75, .95)}; say("gaps between scans", R["gaps_in_days"], "| quantiles of span, scan days, share of days with a scan", R["disks_by_span"]); perday = s.group_by("day").len().sort("day"); R["disks_scanned_by_day"] = [[iso(d), n] for d, n in perday.rows()][::7]; say("disks scanned on every seventh day", R["disks_scanned_by_day"])
mon = s.join(who.select("id", pl.col("model").alias("m")), on="id").with_columns(((pl.col("day").cast(pl.Date)).dt.strftime("%Y-%m")).alias("month")).group_by("m", "month").agg(pl.col("id").n_unique().alias("k")); months = sorted(mon["month"].unique().to_list()); M = {(m, q): k for m, q, k in mon.rows()}
# 4 offline disks
o = []
for p in tables.get("offline", []):
    n = head(p)[0]; hd, tm, mo, dt_ = pick(n, "hdid", "keyhdid"), pick(n, "lastlogtime"), pick(n, "hdnum", "model"), pick(n, "disktype", "devicetype"); t = pl.concat(list(stream(p, [x for x in dict.fromkeys((hd, tm, mo, dt_)) if x]))); f, sh = form(t[tm].to_list()); say("offline: columns", dict(disk=hd, time=tm, model=mo, type=dt_), "rows", t.height, "time form", f, sh); o.append(keyed(t, hd).with_columns(day(tm, f).alias("off")).select("id", "off", pl.col(mo).alias("model_there")))
o = pl.concat(o).unique(subset="id", keep="first", maintain_order=True); j = o.join(who, on="id", how="left").with_columns((pl.col("off") - pl.col("z")).alias("d")); R["offline"] = {"disks": o.height, "without_a_day": int(o["off"].is_null().sum()), "in_the_scans": int(j["n"].is_not_null().sum()), "first_day": iso(o["off"].min()), "last_day": iso(o["off"].max()), "model_as_in_the_scans": int((j["model_there"] == j["model"]).sum()), "offline_day_minus_last_scan": {k: int(v) for k, v in {"scanned later": (j["d"] < 0).sum(), "same day": (j["d"] == 0).sum(), "1": (j["d"] == 1).sum(), "2 to 7": ((j["d"] >= 2) & (j["d"] <= 7)).sum(), "8 to 30": ((j["d"] >= 8) & (j["d"] <= 30)).sum(), "more": (j["d"] > 30).sum()}.items()}, "scanned_later_by_days": [int(-x) for x in j.filter(pl.col("d") < 0)["d"].quantile(.5, "nearest") and [j.filter(pl.col("d") < 0)["d"].quantile(q, "nearest") for q in (.05, .5, .95)] or []]}; say("offline", R["offline"])
fm = collections.Counter((m, iso(d)[:7]) for m, d in j.filter(pl.col("off").is_not_null()).select(pl.coalesce("model", "model_there"), "off").rows())
# 5 counters, only their form
N = collections.Counter(); P = collections.defaultdict(collections.Counter); k = 0; parts = []; names = {}
for p in tables.get("param", []):
    n = head(p)[0]; hd, tm, si, sn, rv = pick(n, "keyhdid", "hdid"), pick(n, "keyscantime", "scantime"), pick(n, "smart_id"), pick(n, "smart_name"), pick(n, "rawvalue", "raw_value", "raw"); f = None; say("counters: columns", dict(disk=hd, time=tm, number=si, name=sn, raw=rv), os.path.basename(p))
    for t in stream(p, [x for x in (hd, tm, si, sn, rv) if x]):
        if f is None: f, sh = form(t[tm].to_list()); say("time form", f, sh)
        t = t.with_columns(pl.col(si).cast(pl.Int32, strict=False).alias("s"))
        for x, c in t.group_by("s").len().rows(): N[x] += c
        for x, nm in t.select("s", sn).unique().rows() if sn else []: names.setdefault(x, set()).add(nm)
        t = t.filter(pl.col("s").is_in(IDS))
        if not t.height: continue
        for x, m_, c in t.select("s", pl.col(rv).str.replace_all(r"\d+", "9").str.slice(0, 40).alias("m_")).group_by("s", "m_").len().rows(): P[x][m_] += c
        t = keyed(t, hd).with_columns(day(tm, f).alias("day"), words(rv).alias("raw"), pl.col(rv).str.contains(r"^\d+$").alias("plain")); q = f"{RAW}/part_{len(parts):05d}.parquet"; t.select("id", "day", pl.col(tm).alias("t"), pl.col("s").cast(pl.Int16), "raw", pl.col(rv).alias("text"), "plain").write_parquet(q, compression="zstd", compression_level=1); parts.append(q); k += t.height
R["counter_rows_by_number"] = {str(a): b for a, b in sorted(N.items(), key=lambda x: -x[1])}; R["names_of_the_six"] = {str(x): sorted(map(str, names.get(x, [])))[:6] for x in IDS}; R["form_of_the_raw_value"] = {str(x): P[x].most_common(8) for x in IDS}; say("rows by SMART number", R["counter_rows_by_number"]); say("form of the raw value, digits as 9", R["form_of_the_raw_value"], R["names_of_the_six"]); save()
wide = []
for a in sorted({(E0 + dt.timedelta(int(d))).replace(day=1) for d in range(int(s["day"].min()), int(s["day"].max()) + 1)}):
    z = (a.replace(day=28) + dt.timedelta(4)).replace(day=1); t = pl.scan_parquet(parts).filter((pl.col("day") >= (a - E0).days) & (pl.col("day") < (z - E0).days)).collect().sort("id", "day", "s", "t").unique(subset=["id", "day", "s"], keep="last", maintain_order=True); w = t.pivot(on="s", index=["id", "day"], values="raw", aggregate_function="first")
    wide.append(w.select("id", "day", *[(pl.col(str(x)) if str(x) in w.columns else pl.lit(None, dtype=pl.Int64)).alias(f"c{i}") for i, x in enumerate(IDS)]))
W = pl.concat(wide).sort("id", "day"); W.write_parquet(KEEP + "/counters.parquet", compression="zstd"); s.select("id", "day").join(who.select("id", "model", "class", "site"), on="id").sort("id", "day").write_parquet(KEEP + "/scans.parquet", compression="zstd"); o.select("id", "off").write_parquet(KEEP + "/offline.parquet"); u = s.select("id", "day").join(W, on=["id", "day"], how="left").join(who.select("id", "model"), on="id"); full = {r[0]: r[1:] for r in u.group_by("model").agg([pl.col(f"c{i}").is_not_null().mean() for i in range(6)]).rows()}; R["disk_days_with_counters"] = int(W.height); say("disk days with one of the six", W.height)
R["pack"] = [[x, os.path.getsize(f"{KEEP}/{x}")] for x in sorted(os.listdir(KEEP)) if x.endswith(".parquet")]
# 6 what a plan needs: fortnights that could be drawn, by type and quarter of the record; disks before they went offline
A = dt.date(2017, 3, 1); q0 = [(dt.date(2017, 3, 1) - E0).days, (dt.date(2017, 6, 1) - E0).days, (dt.date(2017, 9, 1) - E0).days, (dt.date(2017, 12, 1) - E0).days, (dt.date(2018, 3, 1) - E0).days]; first, last = int(s["day"].min()), int(s["day"].max()); off = dict(o.select("id", "off").drop_nulls().rows()); mod = dict(who.select("id", "model").rows()); S = {}
sd = s.select("id", "day"); strict, loose, cover = collections.Counter(), collections.Counter(), collections.defaultdict(list)
for qi in range(4):
    for f in range(6):
        x = q0[qi] + 14 * f
        if x - 7 < first or x + 13 > last: continue
        w = sd.filter((pl.col("day") >= x - 7) & (pl.col("day") <= x + 13)).with_columns((pl.col("day") >= x).alias("in")); v = w.group_by("id").agg((pl.col("day") == x).any().alias("on"), (pl.col("day") == x - 7).any().alias("before"), pl.col("in").sum().alias("n"), (~pl.col("in")).sum().alias("m")); i = v["id"].to_numpy(); v = v.filter(pl.Series(D.mix(i, 100 + qi, 11) % np.uint64(6) == f)).filter(pl.col("n") > 0)
        for r in v.rows():
            m = mod[r[0]]
            if r[1] and r[2]: strict[m, qi] += 1
            if r[4] > 0: loose[m, qi] += 1; cover[qi].append(r[3])
R["scan_days_in_a_fortnight"] = {str(q): {str(k): round(float(np.mean(np.array(v) >= k)), 3) for k in (1, 3, 5, 7, 10, 12, 14)} for q, v in cover.items()}; say("share of the fortnights with at least so many days with a scan", R["scan_days_in_a_fortnight"])
have = collections.defaultdict(set); [have[i].add(d) for i, d in sd.filter(pl.col("id").is_in(list(off))).rows()]; fr = {i: sum((d - x) in have[i] for x in range(1, 15)) for i, d in off.items()}; R["offline_disks_scan_days_in_the_14_days_before"] = {str(k): sum(v >= k for v in fr.values()) for k in (0, 1, 3, 7, 10, 14)}; say("offline disks with at least so many scan days in the 14 days before", R["offline_disks_scan_days_in_the_14_days_before"])
T = []
for m, c, si, sp in who.group_by("model").agg(pl.col("class").mode().sort().first(), pl.col("site").n_unique(), pl.col("n").sum()).sort("model").rows():
    ds = who.filter(pl.col("model") == m); of = [d for i, d in off.items() if mod.get(i) == m]; T.append({"type": m, "class": c, "disks": ds.height, "sites": si, "scan_days": sp, "filled": [round(float(x or 0), 3) for x in full.get(m, [0] * 6)], "disks_by_month": [M.get((m, q), 0) for q in months], "fortnights_strict": [strict[m, q] for q in range(4)], "fortnights_loose": [loose[m, q] for q in range(4)], "offline": len(of), "offline_by_quarter": [sum(a <= d < b for d in of) for a, b in zip(q0, q0[1:])], "offline_with_a_scan_before_by_quarter": [sum(a <= d < b and fr[i] > 0 for i, d in off.items() if mod.get(i) == m) for a, b in zip(q0, q0[1:])]})
R["months"], R["types"] = months, T; R["seconds"] = round(time.time() - T0); save(); say("months", months)
for r in sorted(T, key=lambda r: -r["disks"]): print(json.dumps(r, ensure_ascii=False))
shutil.rmtree(RAW, ignore_errors=True); say("kept", R["pack"])
