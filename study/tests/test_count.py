"""The count against plain loops over the tables of a made record. Usage: test_count.py SCRATCH_FOLDER"""
import collections, csv, datetime as dt, io, json, os, shutil, subprocess, sys, zipfile
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here, os.path.dirname(here)]
from make_record import make
def test(work):
    shutil.rmtree(work, ignore_errors=True); os.makedirs(work + "/run"); files, n = make(work + "/rec", 3, empty=(40, 200), odd=(60,), bare=(90,))
    env = dict(os.environ, NT_BASE=work + "/rec/", NT_FILES=" ".join(files), NT_WORKERS="2", NT_LEAST="150", NT_THERE="100", NT_AFTER="8", NT_TYPES="2", NT_FAMILIES="2", NT_YEAR="150", PYTHONPATH=os.path.dirname(here) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    subprocess.run([sys.executable, "-B", "-m", "newtype.count"], cwd=work + "/run", env=env, check=True, stdout=subprocess.DEVNULL); got = {r["type"]: r for r in json.load(open(work + "/run/out/count.json"))["table"]}
    n, fails, seen, full, rows = collections.defaultdict(collections.Counter), collections.defaultdict(list), set(), collections.defaultdict(lambda: [0, 0, 0]), collections.Counter()
    for q in files:
        z = zipfile.ZipFile(f"{work}/rec/{q}")
        for m in sorted(x for x in z.namelist() if x.endswith(".csv") and "MACOSX" not in x):
            d = dt.date.fromisoformat(m[-14:-4])
            for r in csv.DictReader(io.StringIO(z.read(m).decode(), newline=None)):
                if float(r["capacity_bytes"]) < 2e12: continue
                t = r["model"].split()[-1]; n[t][d] += 1; rows[t] += 1
                for i, c in enumerate(("smart_5_raw", "smart_197_raw", "smart_198_raw")): full[t][i] += r[c] != ""
                if r["failure"] == "1" and r["serial_number"] not in seen: seen.add(r["serial_number"]); fails[t].append(d)
    days = sorted({d for c in n.values() for d in c}); bad = []
    for t in n:
        if max(n[t].values()) < 150:
            if t in got: bad.append((t, "too small, but printed"))
            continue
        r, f = got[t], sorted(fails[t]); want = {"there_on_the_first_day": n[t][days[0]] >= 100, "day_of_500th_disk": str(min(d for d in n[t] if n[t][d] >= 150))}
        for k, v in want.items():
            if r[k] != v: bad.append((t, k, r[k], v))
        for k in (5, 10, 20, 30, 50):
            v = str(f[k - 1]) if len(f) >= k else None
            if r["failures"][str(k)] != v: bad.append((t, "failure", k, r["failures"][str(k)], v))
        for k in (30, 50):
            v = sum(f[k - 1] < d <= f[k - 1] + dt.timedelta(150) for d in f) if len(f) >= k else None
            if r["failures_in_the_365_days_after"][str(k)] != v: bad.append((t, "after", k))
            c = not want["there_on_the_first_day"] and min(d for d in n[t] if n[t][d] >= 150) > days[0] and min(full[t]) / rows[t] >= .9 and len(f) >= k and f[k - 1] + dt.timedelta(150) <= days[-1] and v >= 8
            if r["counts"][str(k)] != c: bad.append((t, "counts", k, r["counts"][str(k)], c))
        if any(abs(r["filled"][c] - full[t][i] / rows[t]) > 1e-4 for i, c in enumerate(("smart_5_raw", "smart_197_raw", "smart_198_raw"))): bad.append((t, "filled"))
        ends = {}
        for d in days: ends[f"{d.year}Q{(d.month - 1) // 3 + 1}"] = d
        if r["disks_at_the_end_of_each_quarter"] != {q: n[t][d] for q, d in ends.items() if n[t][d]}: bad.append((t, "quarters"))
    a = json.load(open(work + "/run/out/count.json")); print("types", len(got), "days not read", a["days_not_read"], "k", a["k"], "chosen", a["types"], "| different from the plain loops:", len(bad), bad[:4]); return not bad and len(got) >= 6 and len(a["days_not_read"]) == 3
if __name__ == "__main__": ok = test(sys.argv[1]); print("PASS" if ok else "FAIL", "test_count"); sys.exit(not ok)
