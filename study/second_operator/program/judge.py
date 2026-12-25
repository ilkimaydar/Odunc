"""The two claims on the second operator. Reads its fortnights, what the first operator hands over (first_operator.npz) and plan.json; writes result2.json, types2.csv, rules2.csv, models2.csv, verdicts2.json.
  limits  every disk type, each of the last three quarters: false calls of the model learned on the first operator's disks before March 2017, with a limit that the first operator had at the end of the quarter before, with his limit of February 2017, with a limit from the other types of the second operator, and with the type's own limit of the quarter before. Of every share the part that is drawn by lot (ties at the limit) is kept apart
  rules   the same quarters: failures found and false calls by the first error, by equal weights with the type's own limit, by the borrowed model with the first operator's limit and with the type's own
  models  failures of each half-year, limit of one false call per 100 healthy fortnights of the type in that half-year: found by models that have seen the first operator only, and by models that may also learn from the second operator's failures and healthy disks of the other half-year
Usage: python judge.py FOLDER_OF_THE_PACK first_operator.npz plan.json OUT_FOLDER"""
import csv, json, os, sys, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np
from newtype import record as D
from newtype.main import Boost
from newtype.models import Linear, Trees, called, limit, ridge
from newtype.pack import read
from newtype.settings import O, fit_o
from second import Q0
warnings.filterwarnings("ignore"); FLOOR, DRAWS = .0005, 4000; HALVES = [(Q0[0], Q0[2]), (Q0[2], Q0[4])]; NN, OO = "first operator before March 2017, ridge regression (N)", "both operators, trees (O)"
OWN, FIRST, FEB, OTHER = "its own disks, quarter before", "first operator, quarter before", "first operator, February 2017", "other types of the second operator"
def share(v): return float(np.mean(v)) if len(v) else None
def miss(x): return float(np.exp(np.mean(np.abs(np.log(np.maximum(np.array(x, float), FLOOR) / .01)))))
def families(f, seed=20261225): u = np.unique(f, return_inverse=True)[1]; k = u.max() + 1; i = np.random.default_rng(seed).integers(0, k, (DRAWS, k)); return lambda v: np.bincount(u, v, k)[i].sum(1)
def interval(b, at): b = b[np.isfinite(b)]; return [float(at), float(np.quantile(b, .025)), float(np.quantile(b, .975))]
def verdict(b, bar, sign):
    """held: the drawn values lie on the wanted side of the bar (sign -1 below, +1 above). p: twice the share on the other side."""
    b = b[np.isfinite(b)]; p = lambda x: min(1.0, 2 * max(float(np.mean(x)), 1 / DRAWS)); return {"held": p(sign * (b - bar) <= 0), "refuted": p(sign * (b - bar) >= 0)}
class Count:
    def score(s, X): return (X[:, :5] > 0).sum(1).astype(float)
def main(fort, first, plan, out):
    S = read(fort); G = json.load(open(plan)); B = np.load(first); os.makedirs(out, exist_ok=True); later = np.load(fort + "/later.npy"); fine = S.healthy(); n = len(S.type); b = np.searchsorted(S.type, np.arange(len(S.types) + 1)); A = {t: slice(int(b[i]), int(b[i + 1])) for i, t in enumerate(S.types)}; mask = lambda t: (np.arange(n) >= A[t].start) & (np.arange(n) < A[t].stop)
    line = lambda k, w: Linear((B[k + "_mean"], B[k + "_sd"]), B[k + "_ridge"] if w == "ridge" else np.ones(12)); Z = {k: S.scores(line(*k.split()), 0, n) for k in ("before ridge", "before equal", "all ridge")}; cnt = S.scores(Count(), 0, n); R = {"plan": G, "types": {t: {"family": D.family(t), "quarters": [], "halves": []} for t in S.types}}; z = Z["before ridge"]
    for t in S.types:
        me = mask(t)
        for q in (1, 2, 3):
            a, d, e = Q0[q - 1], Q0[q], Q0[q + 1]; own = np.flatnonzero(me & S.healthy(d) & (S.start >= a)); g = np.flatnonzero(me & fine & (S.start >= d) & (S.start < e)); f = np.flatnonzero(me & (S.fail == 1) & (S.flag >= d) & (S.flag < e)); r = {"quarter": q, "own_disks": len(own), "healthy": len(g), "failures": len(f)}; R["types"][t]["quarters"].append(r)
            if len(own) < G["need_set"] or len(g) < G["need_test"]: continue
            oth = np.flatnonzero(~me & S.healthy(d) & (S.start >= a)); w = Z["before equal"]; v = Z["all ridge"]; L = {OWN: (z, limit(z[own], .01)), FIRST: (z, tuple(B["before_ridge_limits"][q])), FEB: (z, tuple(B["before_ridge_limits"][0])), OTHER: (z, limit(z[oth], .01, S.weight[oth])), "equal weights, its own disks": (w, limit(w[own], .01)), "whole record of the first operator, its own disks": (v, limit(v[own], .01)), "whole record of the first operator, his limit": (v, tuple(B["all_ridge_limits"][q])), "first error": (cnt, (0., 0.))}
            r["rules"] = {k: {"false": share(called(y[g], l)), "false_sure": share(y[g] > l[0]), "found": float(called(y[f], l).sum()), "found_sure": float((y[f] > l[0]).sum())} for k, (y, l) in L.items()}; j = np.random.default_rng([3, q]).permutation(g); r["same_quarter"] = share(called(z[j[::2]], limit(z[j[1::2]], .01)))
    F, H = (B["F_rows"], B["F_weights"]), (B["H_rows"], B["H_weights"]); sc = (B["before_mean"], B["before_sd"]); base = ridge(F, H, sc, .01 * F[1].sum()).b; R["learned_from"] = []
    for k, (a, d) in enumerate(HALVES):
        lo, hi = HALVES[1 - k]; own_f = np.flatnonzero((S.fail == 1) & (S.flag >= lo) & (S.flag < hi) & (S.rows > 0)); own_h = np.flatnonzero(S.healthy(hi) & (S.start >= lo)); f, h = S.table(own_f), S.table(own_h); R["learned_from"].append({"tested": k, "own_failures": len(own_f), "own_healthy": len(own_h), "failures_of_the_first_operator": round(float(F[1].sum()))})
        M = {NN: z, "first operator before March 2017, trees": S.scores(Trees(F, H, 15, 150, 1), 0, n), "first operator, whole record, ridge regression": Z["all ridge"], "equal weights": Z["before equal"], "number of the five counters above zero": cnt}
        if len(own_f) >= 5:
            for name, s in ((OO, ("both", "trees", 15, 150, 1, 10)), ("both operators, ridge regression", ("both", "ridge to zero", .01, "all")), ("second operator only, ridge regression", ("own", "ridge to zero", 100)), ("second operator only, trees", ("own", "trees", 15, 150, 1, 20))): assert s in O; M[name] = S.scores(fit_o(s, f, h, F, H, sc, base), 0, n)
            M["both operators, transfer by weights"] = S.scores(Boost(f, h, F, H), 0, n)
        for t in S.types:
            me = mask(t); g = np.flatnonzero(me & fine & (S.start >= a) & (S.start < d)); e = np.flatnonzero(me & (S.fail == 1) & (S.flag >= a) & (S.flag < d)); r = {"half": k, "healthy": len(g), "failures": len(e), "without_a_scan": int((S.rows[e] == 0).sum()), "scanned_again": later[e].astype(int).tolist()}; R["types"][t]["halves"].append(r)
            if len(g) >= G["need_half"] and len(e): r["calls"] = {m: np.round(called(y[e], limit(y[g], .01)), 4).tolist() for m, y in M.items()}; r["first_error"] = [share(cnt[g] > 0), (cnt[e] > 0).astype(int).tolist()]
    json.dump(R, open(out + "/result2.json", "w")); return evaluate(R, G, out)
def evaluate(R, G, out):
    V, T = {}, []; P = lambda c, k=1: "%.2f [%.2f, %.2f]" % tuple(k * x for x in c)
    for t, r in R["types"].items():
        Q = [q for q in r["quarters"] if "rules" in q]
        if len(Q) >= 2: T.append({"type": t, "family": r["family"], "quarters": len(Q), "healthy": sum(q["healthy"] for q in Q), "failures": sum(q["failures"] for q in Q), "miss same quarter": miss([q["same_quarter"] for q in Q]), **{f"{w} {k}": (miss([q["rules"][k]["false"] for q in Q]) if w == "miss" else miss([q["rules"][k]["false_sure"] for q in Q]) if w == "miss without lot" else float(np.mean([q["rules"][k][w] for q in Q])) if w.startswith("false") else sum(q["rules"][k][w] for q in Q)) for k in Q[0]["rules"] for w in ("miss", "miss without lot", "false", "false_sure", "found", "found_sure")}})
    fam = [x["family"] for x in T]; col = lambda k: np.array([x[k] for x in T], float); print(f"H2b {len(T)} types in {len(set(fam))} families; {int(col('failures').sum()) if T else 0} failures in their quarters")
    if len(set(fam)) >= 2:
        s = families(fam); one = s(np.ones(len(T))); K = [k[5:] for k in T[0] if k.startswith("miss ") and not k.startswith("miss without lot") and k != "miss same quarter"]; print("    limit or rule | typical miss | the same without lot | false calls per 100, mean over types | of these by lot | types above 1.5 and below 0.67 of 100 | found of 100 failures"); rules = []
        for k in K:
            m, w = np.log(col("miss " + k)), np.log(col("miss without lot " + k)); f, u, h = col("false " + k), col("false_sure " + k), col("found " + k); nf = col("failures"); c = interval(s(h) / s(nf), h.sum() / nf.sum()); rules.append({"rule": k, "miss": float(np.exp(m.mean())), "miss_low": float(np.exp(np.quantile(s(m) / one, .025))), "miss_high": float(np.exp(np.quantile(s(m) / one, .975))), "miss_without_lot": float(np.exp(w.mean())), "false_mean": float(f.mean()), "false_low": float(f.min()), "false_high": float(f.max()), "by_lot": float((f - u).sum() / f.sum()) if f.sum() else 0., "types_above": int((f > .015).sum()), "types_below": int((f < .0067).sum()), "found": c[0], "found_low": c[1], "found_high": c[2], "found_without_lot": float(col("found_sure " + k).sum() / nf.sum())}); r = rules[-1]; print(f"    {k:52s} {r['miss']:.2f} | {r['miss_without_lot']:.2f} | {100 * r['false_mean']:.2f} (from {100 * r['false_low']:.2f} to {100 * r['false_high']:.2f}) | {r['by_lot']:.2f} | {r['types_above']} {r['types_below']} | {P(c, 100)}")
        print(f"    limit of the same quarter, typical miss {np.exp(np.log(col('miss same quarter')).mean()):.2f}")
        for name, a, c, w in (("h2b", FIRST, OWN, "miss "), ("h2b without lot", FIRST, OWN, "miss without lot "), ("h2b, limit of February 2017", FEB, OWN, "miss "), ("h2b, model and limits of the whole record", "whole record of the first operator, his limit", "whole record of the first operator, its own disks", "miss "), ("other types of the second operator against own", OTHER, OWN, "miss ")): l = np.log(col(w + a) / col(w + c)); d = s(l) / one; e = [float(np.exp(v)) for v in interval(d, l.mean())]; V[name] = {"ratio": e, "types": len(T), "families": len(set(fam)), "nearer": int((l > 0).sum()), "p": verdict(d, 0, 1)}; print(f"    {name}: ratio {P(e)}; own nearer in {V[name]['nearer']} of {len(T)}; p {V[name]['p']}")
        table(out + "/rules2.csv", rules)
    X = [(t, r["family"], h) for t, r in R["types"].items() for h in r["halves"] if "calls" in h]; rows = []; print("H1b learned from", R["learned_from"])
    for part, Y in (("both half-years, each judged with own failures of the other", X), ("in the order of time: second half-year, own failures of the first", [x for x in X if x[2]["half"] == 1]), ("first half-year, own failures of the second", [x for x in X if x[2]["half"] == 0])):
        if not Y or len({f for _, f, _ in Y}) < 2: continue
        names = [m for m in Y[0][2]["calls"] if all(m in h["calls"] for *_, h in Y)]; n = np.array([h["failures"] for *_, h in Y], float); C = {m: np.array([sum(h["calls"][m]) for *_, h in Y]) for m in names}; s = families([f for _, f, _ in Y]); N_ = s(n); print(f"  {part}: {int(n.sum())} failures, {len({t for t, *_ in Y})} types, {len({f for _, f, _ in Y})} families")
        for m in names: c = interval(s(C[m]) / N_, C[m].sum() / n.sum()); d = interval((s(C[m]) - s(C[NN])) / N_, (C[m].sum() - C[NN].sum()) / n.sum()); rows.append({"part": part, "model": m, "failures": int(n.sum()), "found": c[0], "found_low": c[1], "found_high": c[2], "minus_N": d[0], "low": d[1], "high": d[2]}); print(f"    {m:56s} {P(c, 100)} of 100 | minus N {P(d, 100)}")
        e = np.array([sum(h["first_error"][1]) for *_, h in Y]); fe = np.array([h["first_error"][0] for *_, h in Y]); c = interval(s(e) / N_, e.sum() / n.sum()); rows.append({"part": part, "model": "first error, no limit", "failures": int(n.sum()), "found": c[0], "found_low": c[1], "found_high": c[2], "minus_N": "", "low": "", "high": ""}); print(f"    {'first error, no limit':56s} {P(c, 100)} of 100 | false calls per 100, mean {100 * fe.mean():.2f}, from {100 * fe.min():.2f} to {100 * fe.max():.2f}")
        if OO in C:
            d = (s(C[OO]) - s(C[NN])) / N_; key = "h1b" if part.startswith("both") else "h1b, " + part; V[key] = {"difference": interval(d, (C[OO].sum() - C[NN].sum()) / n.sum()), "failures": int(n.sum()), "types": len({t for t, *_ in Y}), "families": len({f for _, f, _ in Y}), "p": verdict(d, G["bar"], -1)}
        for word, w in (("never scanned again after their day in the list", 0), ("scanned again", 1), ):
            k = [(np.array(h["scanned_again"]) == w) for *_, h in Y]; a = [sum(np.array(h["calls"][m])[i].sum() for i, (*_, h) in zip(k, Y)) for m in names if m in (NN, OO)]; q = sum(i.sum() for i in k); print(f"    of the {q} disks {word}: found by N and O", [round(100 * x / max(1, q), 1) for x in a]); V.setdefault("by_scans_after", {})[f"{part} | {word}"] = [int(q), *[float(x / max(1, q)) for x in a]]
    table(out + "/models2.csv", rows); P_ = sorted(((min(V[h]["p"].items(), key=lambda x: x[1])), h) for h in G["tests"] if h in V); P_.sort(key=lambda x: x[0][1]); worst = 0
    for m, ((w, p), h) in enumerate(P_): worst = max(worst, min(1, p * (len(P_) - m))); V[h]["verdict"] = w if worst <= .05 else "open"; V[h]["p_holm"] = worst; print(f"    {h.upper()}: {V[h]['verdict'].upper()} | p after Holm {worst:.4f}")
    for t, r in R["types"].items():
        for x in T:
            if x["type"] == t:
                h = [h for h in r["halves"] if "calls" in h]; k = sum(y["failures"] for y in h); x["failures in both half-years"] = k; [x.update({w: sum(sum(y["calls"][m]) for y in h) / k if k else ""}) for w, m in (("share found by N", NN), ("share found by O", OO)) if not h or m in h[0]["calls"]]
    if T: table(out + "/types2.csv", T)
    json.dump(V, open(out + "/verdicts2.json", "w"), indent=1); return V
def table(path, rows):
    K = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f: w = csv.DictWriter(f, K); w.writeheader(); w.writerows(rows)
if __name__ == "__main__": main(*sys.argv[1:5])
