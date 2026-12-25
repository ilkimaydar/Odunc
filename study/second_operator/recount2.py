"""A second count of the main numbers on the second operator, with the reader, solver and limits of the first study's second count (../second_program/recount.py) and nothing of the package.
The first operator's model and limits are computed again from his packed fortnights. Usage: recount2.py PACK_FIRST PACK_SECOND result2.json plan.json"""
import datetime as dt, json, os, sys, tempfile
import numpy as np, pandas as pd
first, second, result, plan = sys.argv[1:5]; J, G = json.load(open(result)), json.load(open(plan)); up = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "second_program"); sys.path.insert(0, up); tmp = tempfile.mkdtemp(); [json.dump({"k": 50}, open(f"{tmp}/{n}.json", "w")) for n in "ab"]
def reader(pack):
    """a fresh copy of recount.py bound to one pack"""
    import importlib.util
    old = sys.argv; sys.argv = ["x", pack, tmp + "/a.json", tmp + "/b.json"]; s = importlib.util.spec_from_file_location("r_" + os.path.basename(os.path.dirname(pack)) + str(len(sys.modules)), up + "/recount.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); sys.argv = old; return m
A, B = reader(first), reader(second); day = lambda s: dt.date.fromisoformat(s).toordinal(); D0 = day("2017-02-28"); Q = [day(x) for x in ("2016-12-01", "2017-03-01", "2017-06-01", "2017-09-01", "2017-12-01", "2018-03-01")]; ALL = sorted(A.F["type"].unique()); lF, lH = A.F["fail"] & (A.F["flag"] <= D0) & (A.F["rows"] > 0), A.known(D0, ALL); mean, sd = A.sums(lH); a, g = A.table(lF); b, h = A.table(lH); w = A.ridge(a, g, b, h, mean, sd, 100 * g.sum())
def cut(cal, g=None, p=.01):
    """limit and the part of the ties that is called"""
    c = pd.DataFrame({"z": cal, "g": 1.0 if g is None else g}).groupby("z")["g"].sum().sort_index(ascending=False); need = p * c.sum(); up = c.cumsum(); i = min(int((up <= need + 1e-9).sum()), len(c) - 1); return c.index[i], float(np.clip((need - (up.iloc[i] - c.iloc[i])) / c.iloc[i], 0, 1))
zA, z = A.worst(w, sd), B.worst(w, sd); his = {}
for q in (2, 3, 4): i = A.known(Q[q], ALL) & (A.F["start"] >= Q[q - 1]); his[q] = cut(zA[i], A.F["weight"][i].to_numpy())
F = B.F; use = lambda y, l: ((y > l[0]) + l[1] * (y == l[0])).astype(float); worst = 0; T = []; n = 0
for t, r in J["types"].items():
    me = F["type"] == t; m = {"own": [], "his": [], "own_sure": [], "his_sure": []}
    for x in r["quarters"]:
        q = x["quarter"] + 1; own = B.known(Q[q], [t]) & (F["start"] >= Q[q - 1]); test = me & B.clean & (F["start"] >= Q[q]) & (F["start"] < Q[q + 1]); e = me & F["fail"] & (F["flag"] >= Q[q]) & (F["flag"] < Q[q + 1]); assert (int(own.sum()), int(test.sum()), int(e.sum())) == (x["own_disks"], x["healthy"], x["failures"]), (t, q)
        if own.sum() < G["need_set"] or test.sum() < G["need_test"]: assert "rules" not in x; continue
        for k, l, name in (("own", cut(z[own]), "its own disks, quarter before"), ("his", his[q], "first operator, quarter before")): s = use(z[test], l).mean(); m[k].append(s); m[k + "_sure"].append((z[test] > l[0]).mean()); y = x["rules"][name]; worst = max(worst, abs(s - y["false"]), abs(m[k + "_sure"][-1] - y["false_sure"]), abs(use(z[e], l).sum() - y["found"])); n += 3
    far = lambda v: np.exp(np.mean(np.abs(np.log(np.maximum(v, .0005) / .01))))
    if len(m["own"]) >= 2: T.append((t, r["family"], *(far(m[k]) for k in ("his", "own", "his_sure", "own_sure"))))
T = pd.DataFrame(T, columns=["type", "family", "his", "own", "his_sure", "own_sure"]); print(T.round(3).to_string()); from scipy.stats import t as student
def jack(v, fam): f = sorted(set(fam)); j = np.array([v[fam != x].mean() for x in f]); s = np.sqrt((len(f) - 1) / len(f) * ((j - j.mean()) ** 2).sum()) * student.ppf(.975, len(f) - 1); return np.exp([v.mean(), v.mean() - s, v.mean() + s])
print("H2b: ratio %.2f [%.2f, %.2f]" % tuple(jack(np.log(T["his"] / T["own"]).to_numpy(), T["family"].to_numpy())), "| without lot %.2f [%.2f, %.2f]" % tuple(jack(np.log(T["his_sure"] / T["own_sure"]).to_numpy(), T["family"].to_numpy())), "jackknife over families")
# models: N, and O with own trees on tables of its own making
from sklearn.ensemble import HistGradientBoostingClassifier
H = [(Q[1], Q[3]), (Q[3], Q[5])]; N = O = k = 0; per = []
for half in (0, 1):
    (s0, s1), (o0, o1) = H[half], H[1 - half]; of = F["fail"] & (F["flag"] >= o0) & (F["flag"] < o1) & (F["rows"] > 0); oh = B.known(o1, sorted(F["type"].unique())) & (F["start"] >= o0); c, u = B.table(of); d, v = B.table(oh); u = 10 * u; v = v * (u.sum() / g.sum()) * (h.sum() / v.sum())
    def rows(p, r): (x1, w1), (x2, w2) = p, r; return np.vstack([x1, x2[:-1], np.zeros((200, 12))]), np.r_[w1, w2[:-1], np.full(200, w2[-1] / 200)]
    (fx, fw), (hx, hw) = rows((c, u), (a, g)), rows((d, v), (b, h)); hw = hw * fw.sum() / hw.sum(); X, Y, W = np.vstack([fx, hx]).astype(np.float32), np.r_[np.ones(len(fw)), np.zeros(len(hw))], np.r_[fw, hw]; keep = W > 0; M = HistGradientBoostingClassifier(max_iter=150, learning_rate=.08, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1, early_stopping=False, random_state=0).fit(X[keep], Y[keep], sample_weight=W[keep] * len(W) / W.sum()); zo = B.worst_of(lambda x: M.decision_function(x.astype(np.float32)), pd.Series(True, index=F.index))
    for t, r in J["types"].items():
        me = F["type"] == t; y = r["halves"][half]; test = me & B.clean & (F["start"] >= s0) & (F["start"] < s1); e = me & F["fail"] & (F["flag"] >= s0) & (F["flag"] < s1); assert (int(test.sum()), int(e.sum())) == (y["healthy"], y["failures"]), (t, half)
        if "calls" not in y: continue
        p, q = use(z[e], cut(z[test])).sum(), use(zo[e], cut(zo[test])).sum(); worst = max(worst, abs(p - sum(y["calls"]["first operator before March 2017, ridge regression (N)"])), abs(q - sum(y["calls"]["both operators, trees (O)"]))); n += 2; N += p; O += q; k += int(e.sum()); per.append((r["family"], q - p, int(e.sum())))
P = pd.DataFrame(per, columns=["f", "d", "n"]).groupby("f").sum(); j = np.array([(P["d"].sum() - P["d"][x]) / (P["n"].sum() - P["n"][x]) for x in P.index]); s = np.sqrt((len(P) - 1) / len(P) * ((j - j.mean()) ** 2).sum()) * student.ppf(.975, len(P) - 1); print(f"H1b: {k} failures; found by N {100 * N / k:.2f}, by O {100 * O / k:.2f} of 100; difference {100 * (O - N) / k:+.2f} [{100 * ((O - N) / k - s):+.2f}, {100 * ((O - N) / k + s):+.2f}] jackknife over families"); print("numbers compared", n, "| largest difference to the run", round(worst, 6))
