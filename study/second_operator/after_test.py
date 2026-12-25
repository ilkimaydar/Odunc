"""Looked at AFTER the test (25 December 2026, 23 h UTC), for description only; no verdict rests on it. Writes after_test.json.
  halves    the limit of the same quarter, drawn 200 times instead of once: is its large miss only the small number of windows in a half?
  still     what an own limit would miss if nothing changed between the quarters: the windows that set it and those that test it are mixed and dealt out again, same numbers, 200 times
  fifteen   the ratio of H2b without the type that the planning count had not expected
  signs     how many failing and healthy windows show each counter above zero, here and at the first operator (failures up to February 2017)
  gain      in which types and with which signs the model with own failures finds more than the borrowed one
Usage: after_test.py PACK_FIRST FOLDER_OF_THE_RUN first_operator.npz plan.json OUT.json (needs .. and program on the path)"""
import csv, json, sys
import numpy as np
from judge import FIRST, HALVES, NN, OO, OWN, families, interval
from newtype import record as D
from newtype.models import Linear, called, limit, ridge
from newtype.pack import read
from newtype.settings import fit_o
from second import Q0
first, run, npz, plan, out = sys.argv[1:6]; S, A, B, G = read(run + "/pack"), read(first), np.load(npz), json.load(open(plan)); R = json.load(open(run + "/result2.json")); n = len(S.type); T = [t for t, r in R["types"].items() if sum("rules" in q for q in r["quarters"]) >= 2]; Z = {}; z = S.scores(Linear((B["before_mean"], B["before_sd"]), B["before_ridge"]), 0, n); fine = S.healthy(); rng = np.random.default_rng(20261226); far = lambda x: abs(np.log(max(x, .0005) / .01)); DR = 200
code = {t: i for i, t in enumerate(S.types)}; H, L, O_ = {}, {}, {}
for t in T:
    me = S.type == code[t]; H[t], L[t], O_[t] = [], [], []
    for q in R["types"][t]["quarters"]:
        if "rules" not in q: continue
        a, d, e = Q0[q["quarter"] - 1], Q0[q["quarter"]], Q0[q["quarter"] + 1]; own = z[me & S.healthy(d) & (S.start >= a)]; g = z[me & fine & (S.start >= d) & (S.start < e)]; assert (len(own), len(g)) == (q["own_disks"], q["healthy"]); both = np.r_[own, g]; O_[t].append(far(called(g, limit(own, .01)).mean())); assert abs(np.exp(O_[t][-1]) - np.exp(far(q["rules"][OWN]["false"]))) < 1e-9; h, l = [], []
        for _ in range(DR): j = rng.permutation(len(g)); h.append(far(called(g[j[::2]], limit(g[j[1::2]], .01)).mean())); j = rng.permutation(len(both)); l.append(far(called(both[j[len(own):]], limit(both[j[:len(own)]], .01)).mean()))
        H[t].append(h); L[t].append(l)
size = {t: sum(q["healthy"] for q in R["types"][t]["quarters"] if "rules" in q) for t in T}; big = [t for t in T if size[t] >= 10000]; small = [t for t in T if size[t] < 10000]; typical = lambda X, U: np.exp(np.mean([np.mean(X[t], axis=0) for t in U], axis=0))         # one value for each draw
for name, X in (("halves", H), ("still", L)):
    for w, U in (("all", T), ("types with 10,000 healthy windows or more", big), ("smaller types", small)): v = typical(X, U); Z[f"{name}, {w}"] = {"types": len(U), "median": float(np.median(v)), "low": float(np.quantile(v, .025)), "high": float(np.quantile(v, .975))}
for w, U in (("all", T), ("types with 10,000 healthy windows or more", big), ("smaller types", small)): Z[f"own limit, {w}"] = float(np.exp(np.mean([np.mean(O_[t]) for t in U])))
rows = {r["type"]: r for r in csv.DictReader(open(run + "/types2.csv"))}
def ratio(U): l = np.log([float(rows[t]["miss " + FIRST]) / float(rows[t]["miss " + OWN]) for t in U]); s = families([rows[t]["family"] for t in U]); return [float(np.exp(x)) for x in interval(s(l) / s(np.ones(len(U))), l.mean())]
Z["fifteen types, ratio"] = ratio([t for t in T if t != "WD2004FBYZ-01YCBB0"]); Z["sixteen types, ratio"] = ratio(T); Z["without the type whose own limit failed (HUS726040ALE610), ratio"] = ratio([t for t in T if t != "HUS726040ALE610"])
# signs: windows with a counter above zero on any day (C) or risen within a week (U)
NAMES = ("5", "187", "188", "197", "198", "199")
def above(P):
    a = np.zeros((len(P.type), 12), bool); at = np.repeat(np.arange(len(P.type)), P.stored)
    for k in range(12): a[np.unique(at[P.X[:, k] > 0]), k] = True
    return a
aS, aA = above(S), above(A); half = {t: [h for h in r["halves"] if "calls" in h] for t, r in R["types"].items()}; use = [t for t, h in half.items() if h]; lo, hi = HALVES[0][0], HALVES[1][1]; inH = np.zeros(n, bool)
for t in use:
    for h in half[t]: a, d = HALVES[h["half"]]; inH |= (S.type == code[t]) & (S.fail == 1) & (S.flag >= a) & (S.flag < d)
g = fine & np.isin(S.type, [code[t] for t in use]); e1 = (A.fail == 1) & (A.flag <= Q0[0] - 1) & (A.rows > 0); g1 = A.healthy(Q0[0] - 1); weight = np.array([inH[S.type == code[t]].sum() for t in use], float); mix = lambda f: float(np.average([f(g & (S.type == code[t])) for t in use], weights=weight)); seen = inH & (S.rows > 0)
Z["signs"] = {"failures here": int(inH.sum()), "of these without any scan in the window": int((inH & (S.rows == 0)).sum()), "failures at the first operator": int(e1.sum()), "share with a sign, failures here": float(aS[inH][:, :6].any(1).mean()), "share with a sign, failures here with a scan": float(aS[seen][:, :6].any(1).mean()), "share with a sign, failures of the first operator": float(aA[e1][:, :6].any(1).mean()), "share with a sign, healthy here (types weighted by failures)": mix(lambda m: aS[m][:, :6].any(1).mean()), "counters": {c: {"failures here": float(aS[seen][:, k].mean()), "failures of the first operator": float(aA[e1][:, k].mean()), "healthy here": mix(lambda m: aS[m][:, k].mean()), "risen, failures here": float(aS[seen][:, 6 + k].mean()), "risen, failures of the first operator": float(aA[e1][:, 6 + k].mean()), "risen, healthy here": mix(lambda m: aS[m][:, 6 + k].mean())} for k, c in enumerate(NAMES)}}
# gain: the model with own failures again, and what stands in the windows that only it calls
F, W = (B["F_rows"], B["F_weights"]), (B["H_rows"], B["H_weights"]); sc = (B["before_mean"], B["before_sd"]); base = ridge(F, W, sc, .01 * F[1].sum()).b; Z["gain"] = {}; won = []
for k, (a, d) in enumerate(HALVES):
    l_, h_ = HALVES[1 - k]; f, h = S.table(np.flatnonzero((S.fail == 1) & (S.flag >= l_) & (S.flag < h_) & (S.rows > 0))), S.table(np.flatnonzero(S.healthy(h_) & (S.start >= l_))); y = S.scores(fit_o(("both", "trees", 15, 150, 1, 10), f, h, F, W, sc, base), 0, n)
    for t in use:
        me = S.type == code[t]; r = [x for x in half[t] if x["half"] == k]
        if not r: continue
        t0 = me & fine & (S.start >= a) & (S.start < d); e = np.flatnonzero(me & (S.fail == 1) & (S.flag >= a) & (S.flag < d)); p, q = called(z[e], limit(z[t0], .01)), called(y[e], limit(y[t0], .01)); assert abs(p.sum() - sum(r[0]["calls"][NN])) < .01 and abs(q.sum() - sum(r[0]["calls"][OO])) < .01, (t, k); x = Z["gain"].setdefault(t, {"failures": 0, "N": 0., "O": 0.}); x["failures"] += len(e); x["N"] += float(p.sum()); x["O"] += float(q.sum()); won += [(t, i, float(v)) for i, v in zip(e, q - p) if abs(v) > .5]
Z["gain"] = dict(sorted(Z["gain"].items(), key=lambda x: x[1]["N"] - x[1]["O"])); pat = lambda i: "+".join([c for k, c in enumerate(NAMES) if aS[i, k]]) or "none"; Z["windows that only one of the two calls"] = {w: {} for w in ("only with own failures", "only borrowed")}
for t, i, v in won: c = Z["windows that only one of the two calls"]["only with own failures" if v > 0 else "only borrowed"]; key = f"{t}: counters above zero {pat(i)}"; c[key] = c.get(key, 0) + 1
tot = {t: x["O"] - x["N"] for t, x in Z["gain"].items()}; nf = {t: x["failures"] for t, x in Z["gain"].items()}; Z["difference without one type"] = {t: 100 * (sum(tot.values()) - tot[t]) / (sum(nf.values()) - nf[t]) for t in sorted(tot, key=lambda t: -abs(tot[t]))[:4]}
# the type whose own limit failed: healthy windows with each counter above zero, quarter by quarter
for t in ("HUS726040ALE610", "WD4000FYYZ-01UL1B2"): Z[f"healthy {t}, share with counter above zero or risen, by quarter"] = {str(q): {"windows": int(m.sum()), **{c: round(float(aS[m][:, k].mean()), 4) for k, c in enumerate(NAMES) if aS[m][:, k].any()}, **{c + " risen": round(float(aS[m][:, 6 + k].mean()), 4) for k, c in enumerate(NAMES) if aS[m][:, 6 + k].any()}} for q in range(4) for m in [(S.type == code[t]) & fine & (S.start >= Q0[q]) & (S.start < Q0[q + 1])]}
json.dump(Z, open(out, "w"), indent=1); print(json.dumps(Z, indent=1))
