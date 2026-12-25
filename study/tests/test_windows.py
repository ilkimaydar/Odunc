"""The fortnights against plain loops over the tables of a made record. Usage: test_windows.py SCRATCH_FOLDER"""
import collections, csv, datetime as dt, io, json, math, os, shutil, subprocess, sys, zipfile
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here, os.path.dirname(here)]
from make_record import make
def test(work):
    import numpy as np
    from newtype import record as D
    shutil.rmtree(work, ignore_errors=True); os.makedirs(work + "/run"); files, n = make(work + "/rec", 4, days=300, empty=(40,), odd=(60,), bare=(68,))
    env = dict(os.environ, NT_BASE=work + "/rec/", NT_FILES=" ".join(files), NT_WORKERS="2", NT_LEAST="100", NT_MOST="120", PYTHONPATH=os.path.dirname(here) + os.pathsep + os.environ.get("PYTHONPATH", "")); subprocess.run([sys.executable, "-B", "-m", "newtype.windows", "fort"], cwd=work + "/run", env=env, check=True, stdout=subprocess.DEVNULL)
    Z = np.load(work + "/run/fort/fortnights.npz"); types = Z["types"].tolist(); R, flag, on = {}, {}, collections.defaultdict(set)
    for q in files:
        z = zipfile.ZipFile(f"{work}/rec/{q}")
        for m in sorted(x for x in z.namelist() if x.endswith(".csv") and "MACOSX" not in x):
            d = dt.date.fromisoformat(m[-14:-4]).toordinal()
            for r in csv.DictReader(io.StringIO(z.read(m).decode(), newline=None)):
                if float(r["capacity_bytes"]) < 2e12: continue
                s = r["serial_number"]; R[s, d] = [None if r[c] == "" else int(r[c]) for c in D.COUNTERS]; on[d].add((s, r["model"].split()[-1]))
                if r["failure"] == "1": flag.setdefault(s, d)
    serial = sorted({s for s, _ in R}); num = dict(zip(D.number(serial).tolist(), serial)); model = {s: t for v in on.values() for s, t in v}; first = min(on); last = max(on); bad = []
    small = lambda v: 0 if v is None or v < 0 else round(4 * math.log2(1 + v)); q4 = lambda d: d.year * 4 + (d.month - 1) // 3 + 1
    # the draw, by plain loops
    want = collections.defaultdict(list); big = collections.defaultdict(int)
    for d, v in on.items():
        c = collections.Counter(t for _, t in v)
        for t, k in c.items(): big[t, q4(dt.date.fromordinal(d))] = max(big[t, q4(dt.date.fromordinal(d))], k)
    for q in sorted({k[1] for k in big}):
        a = dt.date((q - 1) // 4, 3 * ((q - 1) % 4) + 1, 1).toordinal()
        for i, s in num.items():
            t = model[s]; f = int(D.mix(np.array([i], np.uint64), q, 11)[0] % np.uint64(6)); b = a + 14 * f
            if big[t, q] >= 100 and (s, t) in on[b] and (s, t) in on[b - 7] and b - 7 >= first and b + 13 <= last: want[t, q].append((int(D.mix(np.array([i], np.uint64), q, 12)[0]), i, b))
    plain = sorted((types.index(t), 0, b, i) for (t, q), v in want.items() for _, i, b in sorted(v)[:120]) + sorted((types.index(model[s]), 1, d - 14, i) for i, s in num.items() if (d := flag.get(s)) and max(v for (t, _), v in big.items() if t == model[s]) >= 100 and d - 21 >= first); plain.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    got = list(zip(Z["type"].tolist(), Z["fail"].tolist(), Z["start"].tolist())); print("fortnights", len(got), "plain loops", len(plain)); same = got == [p[:3] for p in plain]
    ptr = np.r_[0, np.cumsum(Z["stored"])]; keep = {}
    for w, (t, f, b, i) in enumerate(plain) if same else ():
        s = num[i]; rows = 0; x = {}
        for k in range(14):
            r = R.get((s, b + k))
            if r is None: continue
            rows += 1; o = R.get((s, b + k - 7)); v = [small(a) for a in r] + [0 if o is None or a is None or c is None else small(a - c) for a, c in zip(r, o or [None] * 6)]
            if any(v): x[k] = v
        g = {int(p): v.tolist() for p, v in zip(Z["pos"][ptr[w]:ptr[w + 1]], Z["X"][ptr[w]:ptr[w + 1]])}
        if g != x or rows != Z["rows"][w] or int(Z["flag"][w]) != flag.get(s, 0): bad.append((w, types[t], f, b, rows, int(Z["rows"][w]), g, x))
    print("different fortnights:", len(bad), bad[:1]); shutil.rmtree(work, ignore_errors=True); return same and not bad and len(got) > 500
if __name__ == "__main__": ok = test(sys.argv[1]); print("PASS" if ok else "FAIL", "test_windows"); sys.exit(not ok)
