"""After the sealed run: keeps the scores behind the table of the first two years of a type (five periods after its 500th disk, thirty types), so that everybody can set a limit
on them for any promised share of false alarms. The model is learned anew at the start of each period from all other types, as in newtype/main.py (same functions, same data).
For each period: healthy fortnights and failures of the type with their scores, part by part (a part ends where a quarter ends, because the type's own limit is set anew there); behind the
limits the healthy fortnights of all other types, of other types in their first year (both weighted by disks in service, the highest part score by score and the rest as one sum), and the type's
own ones so far. Beside it how many healthy fortnights and which failures have one of the five error counters above zero.
Usage: python keep_first.py FOLDER_WITH_THE_FORTNIGHTS design.json main.json first.npz      Ends with an error if one share or one call differs from the run."""
import json, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
import numpy as np
from newtype import main as M
from newtype.settings import N, fit_n
from keep_scores import few
TOP = .20


def top(z, w, keep, k):
    v, w = few(z, w); cut = int(np.searchsorted(np.cumsum(w), TOP * w.sum())) + 1
    keep[k], keep[k + "_weight"], keep[k + "_rest"] = v[:cut], w[:cut].astype(np.float32), np.array([w[cut:].sum()], np.float32)


def main(folder, design, result, out):
    M.load(folder, json.load(open(design))); S, G, J = M.S, M.G, json.load(open(result))["first"]; keep, far, T = {}, 0.0, time.time(); note = {}
    for t in sorted(J):
        d0 = M.num(G["begin"][t]); a, b = M.A[t]; oth = M.others(t); me = np.zeros(len(S.type), bool); me[a:b] = True; young = np.zeros(len(S.type), bool); note[t] = []
        for x, v in G["begin"].items():
            if x != t and x in M.A and v: c, d = M.A[x]; young[c:d] = (S.start[c:d] >= M.num(v)) & (S.end[c:d] <= M.num(v) + 365)
        for r in J[t]:
            p, q = d0 + r["from"], d0 + r["to"]; g = me & M.FINE & (S.start >= p) & (S.start < q); e = me & (S.fail == 1) & (S.flag >= p) & (S.flag < q)
            if "left out" in r: note[t].append({"from": r["from"], "to": r["to"], "left out": True}); continue
            F, H, scale, _, _ = M.lent(p, oth); z = S.scores(fit_n(N[G["N"]], F, H, scale), 0, len(S.type)); n = S.scores(M.Count(), a, b); some = np.zeros(len(S.type), bool); some[a:b] = n > 0; k = f"{t}/{r['from']}"
            c, y = M.known(p, oth, p - 120), np.flatnonzero(young & S.healthy(p)); top(z[c], S.weight[c], keep, k + "/others")
            if len(y) >= M.NEEDH: top(z[y], S.weight[y], keep, k + "/young")
            cut = [p] + [x for x in M.quarters(p, 5) if p < x < q] + [q]; parts = []; calls = {"others": np.zeros(len(S.type)), "own": np.zeros(len(S.type))}; false = {"others": 0.0, "own": 0.0}; lim = M.limit(z[c], .01, S.weight[c])
            for i, (u, v) in enumerate(zip(cut, cut[1:])):
                gi, ei = np.flatnonzero(g & (S.start >= u) & (S.start < v)), np.flatnonzero(e & (S.flag >= u) & (S.flag < v)); ei = ei[np.argsort(S.flag[ei], kind="stable")]; own = M.known(u, me, 0)
                keep[f"{k}/{i}/healthy"], keep[f"{k}/{i}/healthy_number"] = few(z[gi]); keep[f"{k}/{i}/failures"], keep[f"{k}/{i}/days"], keep[f"{k}/{i}/any"] = z[ei], (S.flag[ei] - d0).astype(np.int16), some[ei]
                if r["from"] >= 30 and len(own) >= 100: keep[f"{k}/{i}/own"], keep[f"{k}/{i}/own_number"] = few(z[own])
                parts.append({"until": int(v - d0), "healthy": len(gi), "healthy with an error count": int(some[gi].sum()), "own healthy fortnights so far": len(own)}); false["others"] += M.called(z[gi], lim).sum(); calls["others"][ei] = M.called(z[ei], lim)
                if len(own) >= 100: l = M.limit(z[own], .01); false["own"] += M.called(z[gi], l).sum(); calls["own"][ei] = M.called(z[ei], l)
            note[t].append({"from": r["from"], "to": r["to"], "parts": parts}); R = r["rules"]
            for name, rule in (("others", "limit of all other types"), ("own", "limit of its own healthy disks so far")):
                if rule in R: far = max(far, abs(false[name] / g.sum() - R[rule][0]), abs(calls[name][e].sum() - R[rule][1]))
        print(f"{t:18s} {time.time() - T:6.0f} s, largest difference so far {far:.2e}", flush=True)
    assert far < 1e-6, far
    for k, v in keep.items():
        if v.dtype == np.float64 and k.endswith("_number"): keep[k] = v.astype(np.int32)
    np.savez_compressed(out, **keep); json.dump(note, open(out.replace(".npz", ".json"), "w")); print(len(keep), "arrays,", os.path.getsize(out), "bytes; largest difference to the run", far)


if __name__ == "__main__": main(*sys.argv[1:5])
