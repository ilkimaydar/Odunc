"""strict_recount.py FOLDER: the second count of results/strict_rows.csv (test 2 at a target of 0.1 percent, added_later/strict_limit.py) and of the two limits at one percent without the lot (results/rule_rows.csv, column strict), by a program that shares no code with the first or with the study's package.
FOLDER holds pack/, the packed windows of the main run; the plan and the first years come from results/main.json. Own are the reader, the solver (Newton steps on the joined rows), the limit (walk down the distinct scores), the calendar, the miss factor and the drawing of families (another seed).
Prints the largest difference of the shares and both readings of every value that we state, and stops if a share differs by more than one in ten million."""
import csv, datetime, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ROOT = sys.argv[1]; J = json.load(open(HERE + "/results/main.json")); PLAN = J["design"]; g = lambda n: np.load(f"{ROOT}/pack/{n}.npy"); names = json.load(open(ROOT + "/pack/pack.json"))["types"]; iso = lambda s: datetime.date.fromisoformat(s).toordinal()
kind, failing, reported, kept, weight = np.array(names)[g("type").astype(int)], g("fail") == 1, g("rows").astype(int), g("stored").astype(int), g("weight").astype(float); first = np.cumsum(g("start").astype(np.int64)); f = g("flag").astype(np.int64); flag = np.where(f == 0, 10 ** 9, f - 16000 + first); last = first + 13; end = np.cumsum(kept); n = len(kept); LAST = json.load(open(ROOT + "/pack/pack.json"))["days"][1]
x = g("x"); val = np.empty((x.shape[1], 12), np.uint8)
for k in range(12): run = np.cumsum(x[k].astype(np.int64)); val[:, k] = (run - np.repeat(np.concatenate([[0], run])[end - kept], kept)) % 256          # days of a window are stored as differences to the day before, modulo 256
key = np.zeros(len(val), np.uint64); rng = np.random.default_rng(1)
for k in range(12): key = key * np.uint64(1000003) + val[:, k].astype(np.uint64)
_, at, row = np.unique(key, return_index=True, return_inverse=True); D = val[at].astype(float); row = row.ravel(); assert (D[row[::997]] == val[::997]).all(); own_of = np.repeat(np.arange(n), kept); D = np.vstack([D, np.zeros(12)]); Z = len(D) - 1
def rows_of(mask): w = np.bincount(row, weights=mask[own_of] / np.maximum(reported, 1)[own_of], minlength=len(D)); w[Z] += ((reported - kept) / np.maximum(reported, 1))[mask].sum(); return w
def fit(fw, hw):
    """ridge regression as described in the paper: healthy rows weigh as much as failing ones, penalty a hundred times the number of failing windows, columns divided by their spread among the healthy rows"""
    mu = hw @ D / hw.sum(); sd = np.maximum(np.sqrt(hw @ (D - mu) ** 2 / hw.sum()), .05); u = (fw + hw) > 0; A = np.hstack([np.ones((u.sum(), 1)), (D[u] - mu) / sd]); a, b = fw[u], hw[u] * fw.sum() / hw.sum(); pen = np.r_[1e-4, np.full(12, 100 * fw.sum())]; c = np.zeros(13)
    for _ in range(100):
        p = 1 / (1 + np.exp(-A @ c)); d = np.linalg.solve((A * ((a + b) * p * (1 - p))[:, None]).T @ A + np.diag(pen), A.T @ (b * p - a * (1 - p)) + pen * c); c = c - d
        if np.abs(d).max() < 1e-13: break
    return (D - mu) / sd @ c[1:]
def score(v):
    z = np.full(n, -np.inf); m = kept > 0; z[m] = np.maximum.reduceat(v[row], (end - kept)[m]); s = reported > kept; z[s] = np.maximum(z[s], v[Z]); return np.round(z, 9)
def cut(z, w, share):
    v, i = np.unique(-z, return_inverse=True); m = np.bincount(i.ravel(), weights=w); left = share * m.sum()
    for a, b in zip(-v, m):
        if b > left * (1 + 1e-12): return a, left / b
        left -= b
quarter = lambda day, k: (lambda q: datetime.date(q // 4, 3 * (q % 4) + 1, 1).toordinal())((lambda d: 4 * d.year + (d.month - 1) // 3 + k)(datetime.date.fromordinal(day)))
O = {(r["type"], int(r["quarter"])): r for r in csv.DictReader(open(HERE + "/results/strict_rows.csv"))}; RR = {(r["type"], int(r["quarter"]), r["rule"]): r for r in csv.DictReader(open(HERE + "/results/rule_rows.csv"))}; far = {}; new = {}
fine = ~failing & (reported > 0) & (last + 30 <= LAST) & (flag > last + 30)
for t in sorted({k[0] for k in O}):
    day = iso(PLAN["types"][t]["day"]); me = kind == t; known = lambda d: ~failing & (reported > 0) & (last <= d - 30) & (flag > d); z = score(fit(rows_of(failing & ~me & (flag <= day) & (reported > 0)), rows_of(known(day) & ~me)))
    for q in sorted(k[1] for k in O if k[0] == t):
        a, b, c = quarter(day, q - 1), quarter(day, q), quarter(day, q + 1); judged = me & fine & (first >= b) & (first < c); src = known(b) & (first >= a); r = O[t, q]; assert (judged.sum(), (src & me).sum()) == (int(r["windows"]), int(r["own_windows"])), (t, q)
        for name, m, w in (("borrowed", src & ~me, weight), ("local", src & me, np.ones(n))):
            v, p = cut(z[m], w[m], .001); s = ((z[judged] > v).sum() + p * (z[judged] == v).sum()) / judged.sum(); far[name + ", 0.1 percent"] = max(far.get(name + ", 0.1 percent", 0), abs(s - float(r[name]))); new.setdefault(("strict", name, t), []).append(s)
            v, p = cut(z[m], w[m], .01); s = (z[judged] > v).sum() / judged.sum(); old = RR[t, q, "borrowed model, borrowed limit" if name == "borrowed" else "borrowed model, own limit"]; far[name + ", 1 percent without the lot"] = max(far.get(name + ", 1 percent without the lot", 0), abs(s - int(old["strict"]) / int(old["windows"]))); new.setdefault(("one", name, t), []).append(s)
for k, v in far.items(): print(f"largest difference  {k:36s} {v:.2e}")
assert max(far.values()) < 1e-7; fam = {r["type"]: r["family"] for r in O.values()}; tested = {r["type"]: r["strict_type"] == "1" for r in O.values()}
def factor(v, target): return sum(abs(math.log(max(s, target / 20) / target)) for s in v) / len(v)
def summary(what, ts, target):
    B, L = [np.array([factor(new[what, k, t], target) for t in ts]) for k in ("borrowed", "local")]; F = sorted({fam[t] for t in ts}); G = [[i for i, t in enumerate(ts) if fam[t] == q] for q in F]; r = np.random.default_rng(77); draw = lambda y: np.sort([np.mean(np.concatenate([y[G[j]] for j in r.integers(0, len(G), len(G))])) for _ in range(4000)])[[99, 3899]]
    return dict(types=len(ts), borrowed=math.exp(B.mean()), local=math.exp(L.mean()), ratio=math.exp((B - L).mean()), low_high=[round(math.exp(v), 3) for v in draw(B - L)], nearer=int((B > L).sum()))
T = sorted(fam); out = {"0.1 percent, 18 types": summary("strict", [t for t in T if tested[t]], .001), "0.1 percent, 20 types": summary("strict", T, .001), "1 percent without the lot, 20 types": summary("one", T, .01)}
for k, v in out.items(): print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()})
for d in (180, 365):          # part of the miss of a borrowed limit that goes with the age of the lending disks, from main.json
    NAMES3 = ("limit of all other types", "limit of other types in their first year", "limit of its own healthy disks so far"); v = [[abs(math.log(max(p["rules"][k][0], .0005) / .01)) for k in NAMES3] for u in J["first"].values() for p in u if p["from"] == d and all(k in p["rules"] for k in NAMES3)]; a, b, c = np.mean(v, 0); out[f"part that goes with age, from day {d}"] = dict(types=len(v), percent=100 * (a - b) / (a - c)); print(f"part that goes with age, from day {d}:", {k: round(x, 2) for k, x in out[f"part that goes with age, from day {d}"].items()})
json.dump(out, open(HERE + "/results/recount_strict.json", "w"), indent=1)
