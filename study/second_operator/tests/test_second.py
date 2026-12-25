"""The fortnights of the second operator against plain loops over a made record. Usage: test_second.py SCRATCH_FOLDER"""
import collections, datetime as dt, math, os, shutil, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); up = os.path.dirname(here); sys.path[:0] = [here, up + "/program", os.path.dirname(up)]
from make_second import make
def test(work):
    import numpy as np
    from newtype import record as D
    shutil.rmtree(work, ignore_errors=True); os.makedirs(work + "/run"); T = make(work + "/rec", 5, gap=.25); env = dict(os.environ, SO_LOCAL=work + "/rec", SO_MOST="150", PYTHONPATH=os.pathsep.join([os.path.dirname(up), up + "/program", os.environ.get("PYTHONPATH", "")])); go = lambda *a: subprocess.run([sys.executable, "-B", *a], cwd=work + "/run", env=env, check=True, stdout=subprocess.DEVNULL); go(up + "/program/count2.py", "keep"); go(up + "/program/second.py", "keep", "fort")
    Z = np.load(work + "/run/fort/fortnights.npz"); d0 = dt.date(2017, 3, 1).toordinal(); Q = [dt.date(*q).toordinal() for q in ((2017, 3, 1), (2017, 6, 1), (2017, 9, 1), (2017, 12, 1), (2018, 3, 1))]; last = Q[4] - 1; names = [t for t in T if T[t]["class"] == "SATA_HD"]; num = dict(zip(names, D.number(names).tolist())); types = sorted({D.kind(T[t]["type"]) for t in names}); small = lambda v: 0 if v < 0 else round(4 * math.log2(1 + v)); plain = []; seen = {t: {d0 + int(k): v for k, v in T[t]["seen"].items()} for t in names}
    for q in range(4):
        G = collections.defaultdict(list)
        for f in range(6):
            x = Q[q] + 14 * f
            if x - 7 < d0 or x + 13 > last: continue
            for t in names:
                if int(D.mix(np.array([num[t]], np.uint64), 100 + q, 11)[0] % np.uint64(6)) == f and any(x - 7 <= d < x for d in seen[t]) and any(x <= d < x + 14 for d in seen[t]): G[D.kind(T[t]["type"])].append((int(D.mix(np.array([num[t]], np.uint64), 100 + q, 12)[0]), num[t], x, t))
        for g, v in G.items(): plain += [(types.index(g), 0, x, i, t) for _, i, x, t in sorted(v)[:150]]
    plain += [(types.index(D.kind(T[t]["type"])), 1, d0 + T[t]["off"] - 14, num[t], t) for t in names if T[t]["off"] is not None and T[t]["off"] - 21 >= 0]; plain.sort(key=lambda p: p[:4]); same = list(zip(Z["type"].tolist(), Z["fail"].tolist(), Z["start"].tolist())) == [p[:3] for p in plain]; bad = []; ptr = np.r_[0, np.cumsum(Z["stored"], dtype=int)]
    for w, (g, f, x, i, t) in enumerate(plain) if same else ():
        rows = 0; want = {}
        for d in range(x, x + 14):
            v = seen[t].get(d)
            if v is None: continue
            rows += 1; old = max((e for e in seen[t] if d - 13 <= e <= d - 7), default=None); st = T[t]["type"].startswith("ST"); c = [a if st or k not in (1, 2) else 0 for k, a in enumerate(v)]; u = [0] * 6 if old is None else [a - b if st or k not in (1, 2) else 0 for k, (a, b) in enumerate(zip(v, seen[t][old]))]; n = [small(a) for a in c + u]
            if any(n): want[d - x] = n
        got = {int(p): r.tolist() for p, r in zip(Z["pos"][ptr[w]:ptr[w + 1]], Z["X"][ptr[w]:ptr[w + 1]])}; flag = 0 if T[t]["off"] is None else d0 + T[t]["off"]
        if got != want or rows != Z["rows"][w] or flag != Z["flag"][w]: bad.append((t, f, x, rows, int(Z["rows"][w]), got, want))
    print("fortnights", len(Z["type"]), "plain loops", len(plain), "same list", same, "| different:", len(bad), bad[:1], "| rows above zero", len(Z["X"])); shutil.rmtree(work, ignore_errors=True); return same and not bad and len(plain) > 500
if __name__ == "__main__": ok = test(sys.argv[1]); print("PASS" if ok else "FAIL", "test_second"); sys.exit(not ok)
