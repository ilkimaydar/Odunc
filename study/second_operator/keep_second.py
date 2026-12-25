"""After the test on the second operator: keeps the scores behind it, so that everybody can count its numbers again without a scan of a disk.
For every disk type and quarter of the limit test: the scores of the healthy windows that set the own limit, of the healthy windows that are judged, and of the failures, for the four scores that a rule there uses; of the
other types of the operator the highest part of the weights score by score, the rest as one sum. For every type and half-year of the model test: for each of the ten models the highest healthy scores with their number,
the rest as one number, and the score of every failure. Healthy scores are kept as different values with their number.
Usage: python keep_second.py FOLDER_OF_THE_PACK first_operator.npz plan.json result2.json scores_second_operator.npz      Ends with an error if one share or one call differs from the run."""
import json, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
import numpy as np
from judge import FEB, FIRST, HALVES, NN, OO, OTHER, OWN, Count
from newtype.main import Boost
from newtype.models import Linear, Trees, called, limit, ridge
from newtype.pack import read
from newtype.settings import fit_o
from second import Q0
TOP, HEAD = .20, .04                                                       # so much of the weight of the other types, and of the healthy windows of a half-year, is kept score by score


def few(z, w=None):
    """different values from high to low, with their number (or weight)"""
    v, i = np.unique(-np.asarray(z, float), return_inverse=True)
    return -v, np.bincount(i.ravel(), w, len(v))


def head(z, share, w=None):
    """the highest values with their number, and the sum of all lower ones"""
    v, n = few(z, w)
    cut = min(len(v), int(np.searchsorted(np.cumsum(n), share * n.sum())) + 2)
    return v[:cut], n[:cut].astype(np.float32), np.array([n[cut:].sum()], np.float32)


def main(fort, first, plan, result, out):
    S, G, B, R, T = read(fort), json.load(open(plan)), np.load(first), json.load(open(result)), time.time()
    fine, n, keep, far = S.healthy(), len(S.type), {}, 0.0
    b = np.searchsorted(S.type, np.arange(len(S.types) + 1))
    mask = lambda t: (np.arange(n) >= b[S.types.index(t)]) & (np.arange(n) < b[S.types.index(t) + 1])
    line = lambda k, w: Linear((B[k + "_mean"], B[k + "_sd"]), B[k + "_ridge"] if w == "ridge" else np.ones(12))
    Z = {"before": S.scores(line("before", "ridge"), 0, n), "equal": S.scores(line("before", "equal"), 0, n), "whole": S.scores(line("all", "ridge"), 0, n), "errors": S.scores(Count(), 0, n)}
    his = {"before": B["before_ridge_limits"], "whole": B["all_ridge_limits"]}
    keep["limits/before"], keep["limits/whole"] = his["before"], his["whole"]
    RULES = {OWN: ("before", "own"), FIRST: ("before", "his"), FEB: ("before", "first"), OTHER: ("before", "others"), "equal weights, its own disks": ("equal", "own"), "whole record of the first operator, its own disks": ("whole", "own"), "whole record of the first operator, his limit": ("whole", "his"), "first error": ("errors", "none")}
    for t, r in R["types"].items():
        me = mask(t)
        for x in r["quarters"]:
            if "rules" not in x: continue
            q = x["quarter"]; a, d, e = Q0[q - 1:q + 2]; k = f"{t}/quarter{q}"
            own, g, f, oth = (np.flatnonzero(m) for m in (me & S.healthy(d) & (S.start >= a), me & fine & (S.start >= d) & (S.start < e), me & (S.fail == 1) & (S.flag >= d) & (S.flag < e), ~me & S.healthy(d) & (S.start >= a)))
            assert (len(own), len(g), len(f)) == (x["own_disks"], x["healthy"], x["failures"]), k
            for w, z in Z.items():
                for name, i in (("sets", own), ("healthy", g)): keep[f"{k}/{w}/{name}"], keep[f"{k}/{w}/{name}_number"] = few(z[i])
                keep[f"{k}/{w}/failures"] = np.sort(z[f])[::-1]
            keep[k + "/others"], keep[k + "/others_weight"], keep[k + "/others_rest"] = head(Z["before"][oth], TOP, S.weight[oth])
            for rule, (w, how) in RULES.items():
                z = Z[w]; lim = {"own": lambda: limit(z[own], .01), "his": lambda: tuple(his[w][q]), "first": lambda: tuple(his[w][0]), "others": lambda: limit(z[oth], .01, S.weight[oth]), "none": lambda: (0., 0.)}[how]()
                far = max(far, abs(float(np.mean(called(z[g], lim))) - x["rules"][rule]["false"]), abs(float(called(z[f], lim).sum()) - x["rules"][rule]["found"]))
    print(f"limits: {len(keep)} arrays, largest difference to the run {far:.2e}, {time.time() - T:.0f} s", flush=True)
    F, H = (B["F_rows"], B["F_weights"]), (B["H_rows"], B["H_weights"]); sc = (B["before_mean"], B["before_sd"]); base = ridge(F, H, sc, .01 * F[1].sum()).b
    trees = S.scores(Trees(F, H, 15, 150, 1), 0, n); names = None; worst = 0.0
    for k, (a, d) in enumerate(HALVES):
        lo, hi = HALVES[1 - k]; f, h = S.table(np.flatnonzero((S.fail == 1) & (S.flag >= lo) & (S.flag < hi) & (S.rows > 0))), S.table(np.flatnonzero(S.healthy(hi) & (S.start >= lo)))
        M = {NN: Z["before"], "first operator before March 2017, trees": trees, "first operator, whole record, ridge regression": Z["whole"], "equal weights": Z["equal"], "number of the five counters above zero": Z["errors"]}
        for name, s in ((OO, ("both", "trees", 15, 150, 1, 10)), ("both operators, ridge regression", ("both", "ridge to zero", .01, "all")), ("second operator only, ridge regression", ("own", "ridge to zero", 100)), ("second operator only, trees", ("own", "trees", 15, 150, 1, 20))): M[name] = S.scores(fit_o(s, f, h, F, H, sc, base), 0, n)
        M["both operators, transfer by weights"] = S.scores(Boost(f, h, F, H), 0, n); names = list(M)
        for t, r in R["types"].items():
            x = next((x for x in r["halves"] if x["half"] == k and "calls" in x), None)
            if not x: continue
            me = mask(t); g = np.flatnonzero(me & fine & (S.start >= a) & (S.start < d)); e = np.flatnonzero(me & (S.fail == 1) & (S.flag >= a) & (S.flag < d)); assert (len(g), len(e)) == (x["healthy"], x["failures"]) and list(M) == list(x["calls"])
            for j, (m, y) in enumerate(M.items()):
                p = f"{t}/half{k}/{j}"; keep[p + "/healthy"], keep[p + "/healthy_number"], keep[p + "/healthy_rest"] = head(y[g], HEAD); keep[p + "/failures"] = y[e].astype(float)
                worst = max(worst, float(np.abs(np.round(called(y[e], limit(y[g], .01)), 4) - x["calls"][m]).max()))
        print(f"half-year {k}: {time.time() - T:.0f} s, largest difference of a call so far {worst:.2e}", flush=True)
    assert far < 1e-9 and worst < 1.1e-4, (far, worst)
    keep["models"] = np.array(names)
    for k, v in keep.items():
        if v.dtype == np.float64 and k.endswith("_number"): keep[k] = v.astype(np.int32)
        elif k.endswith("healthy_rest"): keep[k] = v.astype(np.int32)
    np.savez_compressed(out, **keep); print(len(keep), "arrays,", os.path.getsize(out), "bytes; largest difference of a share", far, "of a call", worst)


if __name__ == "__main__": main(*sys.argv[1:6])
