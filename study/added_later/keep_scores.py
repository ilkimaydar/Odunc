"""After the sealed run: keeps the scores behind the two tests, so that everybody can count them again without the daily tables of the operator.
For each of the 24 types the two models are learned as in newtype/main.py (same functions, same data), and the scores of its fortnights are written down: every failure of the
test year with its score, healthy fortnights as different values with their number; the same for the twelve quarters behind the 50th failure (own healthy fortnights that
set a limit, healthy fortnights that are called or not, failures), and for the first four quarters the scores of the healthy fortnights of all other types, weighted by their disks
in service: the highest part of them one by one, the rest as one sum.
Usage: python keep_scores.py FOLDER_WITH_THE_FORTNIGHTS design.json main.json scores.npz      Ends with an error if one share differs from the run."""
import json, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
import numpy as np
from newtype import main as M
from newtype.settings import N, O, fit_n, fit_o
TOP = .20                                                                  # so much of the weight of the other types is kept score by score


def few(z, w=None):
    """different values from high to low, with their number (or weight)"""
    v, i = np.unique(-np.asarray(z), return_inverse=True)
    return -v, np.bincount(i.ravel(), w, len(v))


def main(folder, design, result, out):
    M.load(folder, json.load(open(design))); S, G, R = M.S, M.G, json.load(open(result))["types"]; keep, far, T = {}, 0.0, time.time()
    for t in sorted(G["types"]):
        day = M.num(G["types"][t]["day"]); a, b = M.A[t]; f, h, _ = M.year(t, day); oth = M.others(t)
        mine = a + np.flatnonzero((S.fail[a:b] == 1) & (S.flag[a:b] <= day)); mine = mine[np.lexsort((mine, S.flag[mine]))]; own = np.flatnonzero(S.healthy(day)[a:b]) + a
        F, H, scale, _, _ = M.lent(day, oth); i = mine[:G["k"]]; i = i[S.rows[i] > 0]
        n = fit_n(N[G["N"]], F, H, scale); base = M.ridge(F, H, scale, .01 * F[1].sum()).b; o = fit_o(O[G["O"]], S.table(np.sort(i)), S.table(own), F, H, scale, base)
        z = S.scores(n, 0, len(S.type)); order = np.flatnonzero(f)[np.argsort(S.flag[a:b][f], kind="stable")]
        for name, y in (("borrowed", z[a:b]), ("own50", S.scores(o, a, b))):
            keep[f"{t}/year/{name}/failures"] = y[order]; keep[f"{t}/year/{name}/healthy"], keep[f"{t}/year/{name}/number"] = few(y[h])
            m = R[t]["model"]["found"]["N" if name == "borrowed" else f"O, {G['k']} failures"][0]; far = max(far, abs(float(np.mean(M.called(y[f], M.limit(y[h], .01)))) - m))
        keep[f"{t}/year/days"] = (S.flag[a:b][order] - day).astype(np.int16)
        me = np.zeros(len(S.type), bool); me[a:b] = True; Q = M.quarters(day, 13)
        for q in range(len(R[t]["limits"]["age"])):
            before, start, stop = Q[q:q + 3]; g = me & M.FINE & (S.start >= start) & (S.start < stop); e = me & (S.fail == 1) & (S.flag >= start) & (S.flag < stop); c = M.known(start, me, before); k = f"{t}/quarter{q + 1}"
            keep[k + "/sets"], keep[k + "/sets_number"] = few(z[c]); keep[k + "/healthy"], keep[k + "/healthy_number"] = few(z[g]); keep[k + "/failures"] = np.sort(z[e])[::-1]
            r = R[t]["limits"]["quarters"][q] if q < 4 else None
            if r: far = max(far, abs(float(np.mean(M.called(z[g], M.limit(z[c], .01)))) - r["own"][0]))
            if q < 4:
                c = M.known(start, oth, before); v, w = few(z[c], S.weight[c]); cut = int(np.searchsorted(np.cumsum(w), TOP * w.sum())) + 1
                keep[k + "/others"], keep[k + "/others_weight"], keep[k + "/others_rest"] = v[:cut], w[:cut].astype(np.float32), np.array([w[cut:].sum()], np.float32)
                far = max(far, abs(float(np.mean(M.called(z[g], M.limit(z[c], .01, S.weight[c])))) - r["common"][0]))
        print(f"{t:18s} {time.time() - T:6.0f} s, largest difference so far {far:.2e}", flush=True)
    assert far < 1e-9, far
    for k, v in keep.items():
        if v.dtype == np.float64 and "number" in k: keep[k] = v.astype(np.int32)
    np.savez_compressed(out, **keep); print(len(keep), "arrays,", os.path.getsize(out), "bytes; largest difference to the run", far)


if __name__ == "__main__": main(*sys.argv[1:5])
