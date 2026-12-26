"""equal_rate.py PACK: the first-error rule against the borrowed model at the same false-alarm rate. Counted after the tests, for the quarters of test 2 at the first operator, with the program of the study.
For every type and quarter the model gets the limit that gives exactly the false-alarm rate of the rule on the healthy windows of this quarter (ties by lot, as in test 1); no operator knows this limit beforehand, it only makes the two comparable.
A program that shares no code with this one gave the same numbers, and recount_from_scores.py counts them again from the stored scores. Writes results/equal_rate.csv (one row for each type)."""
import csv, importlib.util, json, os, sys, types
import numpy as np
if importlib.util.find_spec("polars") is None: sys.modules["polars"] = types.ModuleType("polars")          # only the reader of the archives needs it
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
from newtype import main as M  # noqa: E402
if not hasattr(sys.modules.get("polars"), "DataFrame"): sys.modules.pop("polars", None)
from newtype.models import called, equal, limit  # noqa: E402
from newtype.settings import N, fit_n  # noqa: E402
J = json.load(open(os.path.join(P, "results", "main.json"))); M.load(sys.argv[1], J["design"]); S, G, A = M.S, M.G, M.A; o0, o1 = (M.num(x) for x in G["open"]); out = []
sign = np.zeros(len(S.type), bool); sign[np.repeat(np.arange(len(S.type)), S.stored)[(S.X[:, :5] > 0).any(1)]] = True          # one of the five counters above zero on some day of the window
for t in sorted(G["types"]):
    stored = J["types"][t]["limits"]["quarters"]; use = [i for i, q in enumerate(stored) if not o0 <= M.num(q["first_day"]) <= o1]
    if len(use) < 2: continue                                                                                                   # not one of the twenty tested types
    day = M.num(G["types"][t]["day"]); a, b = A[t]; me = np.zeros(len(S.type), bool); me[a:b] = True; F, H, scale, _, _ = M.lent(day, M.others(t)); Q = M.quarters(day, 5); total = np.zeros(6)
    zs = [S.scores(m, 0, len(S.type)) for m in (fit_n(N[G["N"]], F, H, scale), equal(scale))]
    for i in use:
        start, stop = Q[i + 1:i + 3]; g = me & M.FINE & (S.start >= start) & (S.start < stop); e = me & (S.fail == 1) & (S.flag >= start) & (S.flag < stop); r = sign[g].mean(); got = []
        for z in zs: l = limit(z[g], r) if r > 0 else (np.inf, 0.); assert r == 0 or abs(called(z[g], l).mean() - r) < 1e-9, (t, i); got.append(float(called(z[e], l).sum()))
        total += [e.sum(), sign[e].sum(), *got, r, 1]
    out.append(dict(type=t, family=J["types"][t]["family"], failures=int(total[0]), rate=round(100 * total[4] / total[5], 6), rule=round(100 * total[1] / total[0], 6), model=round(100 * total[2] / total[0], 6), equal_weights=round(100 * total[3] / total[0], 6)))
assert len(out) == 20
with open(os.path.join(P, "results", "equal_rate.csv"), "w", newline="") as f: w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
print("found, mean over 20 types:", {k: round(float(np.mean([r[k] for r in out])), 2) for k in ("rule", "model", "equal_weights")}, "| median rate", round(float(np.median([r["rate"] for r in out])), 2))
