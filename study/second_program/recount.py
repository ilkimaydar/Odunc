"""A second count of the main numbers, written without looking at models.py, main.py or evaluate.py: own reader of the packed fortnights, own scores, own limits, own solver (scipy), own intervals.
Usage: recount.py FOLDER_OF_THE_PACK design.json main.json     Prints, type by type, both counts and the largest difference."""
import datetime as dt, json, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize
P, G, J = sys.argv[1], json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
note = json.load(open(P + "/pack.json")); get = lambda n: np.load(f"{P}/{n}.npy")
F = pd.DataFrame({"type": np.array(note["types"])[get("type")], "fail": get("fail").astype(bool), "rows": get("rows").astype(int), "stored": get("stored").astype(int), "start": np.cumsum(get("start").astype(np.int64)), "weight": get("weight").astype(float)})
f = get("flag").astype(np.int64); F["flag"] = np.where(f == 0, 10**9, F["start"] + f - 16000); F["end"] = F["start"] + 13; LAST = note["days"][1]
w = np.repeat(np.arange(len(F)), F["stored"]); X = pd.DataFrame(get("x").T.astype(np.int64)).groupby(w).cumsum().to_numpy() % 256          # differences from day to day, added up again
day = lambda s: dt.date.fromisoformat(s).toordinal(); K = G["k"]
def known(d, types): return F["type"].isin(types) & ~F["fail"] & (F["rows"] > 0) & (F["end"] <= d - 30) & (F["flag"] > d)
clean = ~F["fail"] & (F["rows"] > 0) & (F["end"] + 30 <= LAST) & (F["flag"] > F["end"] + 30)
def sums(mask):
    """every fortnight counts one: mean and spread of the twelve columns"""
    m = mask.to_numpy()[w]; g = 1 / F["rows"].to_numpy()[w[m]]; n = mask.sum(); a = (X[m] * g[:, None]).sum(0) / n; q = (X[m] ** 2 * g[:, None]).sum(0) / n; return a, np.maximum(np.sqrt(q - a * a), .05)
def worst(b, sd):
    """score of a fortnight: its worst day; a day without any count gives zero; without rows: never called"""
    v = X @ (b / sd); s = pd.Series(v).groupby(w).max().reindex(range(len(F))).to_numpy(); s = np.where(F["stored"] == 0, 0.0, s); s = np.where((F["rows"] > F["stored"]) & (s < 0), 0.0, s); s[F["rows"] == 0] = -np.inf; return np.round(s, 8)
def worst_of(score, mask):
    """the same for any model, only for the fortnights in the mask; score takes rows of twelve numbers"""
    m = mask.to_numpy(); r = m[w]; s = np.full(len(F), -np.inf); v = pd.Series(score(X[r])).groupby(w[r]).max(); s[v.index.to_numpy()] = v.to_numpy(); zero = float(score(np.zeros((1, 12)))[0]); some = m & (F["rows"] > F["stored"]).to_numpy(); s[some] = np.maximum(s[some], zero); return np.round(s, 8)
def share(cal, z, p=.01, g=None):
    """expected share of z that is called when p of the disks in cal are called, ties by lot"""
    c = pd.DataFrame({"z": cal, "g": 1.0 if g is None else g}).groupby("z")["g"].sum().sort_index(ascending=False); need = p * c.sum(); up = c.cumsum(); i = int((up <= need + 1e-9).sum()); i = min(i, len(c) - 1); v = c.index[i]; part = (need - (up.iloc[i] - c.iloc[i])) / c.iloc[i]; return ((z > v) + np.clip(part, 0, 1) * (z == v)).astype(float)
def table(mask, extra=None):
    """rows of these fortnights, zero rows included, each fortnight with weight one (or extra)"""
    m = mask.to_numpy()[w]; g = (1 / F["rows"].to_numpy())[w[m]] * (1 if extra is None else extra[w[m]]); zero = ((F["rows"] - F["stored"]) / F["rows"].clip(lower=1) * (1 if extra is None else extra))[mask & (F["rows"] > 0)].sum(); d = pd.DataFrame(X[m]); d["g"] = g; d = d.groupby(list(range(12)))["g"].sum().reset_index(); A = np.vstack([d[list(range(12))].to_numpy(float), np.zeros(12)]); return A, np.r_[d["g"].to_numpy(), zero]
def ridge(A1, g1, A0, g0, mean, sd, penalty, target=None):
    """weights that minimise the logistic loss plus half the penalty times the squared distance from a free multiple of the target"""
    Z = (np.vstack([A1, A0]) - mean) / sd; y = np.r_[np.ones(len(g1)), np.zeros(len(g0))]; g = np.r_[g1, g0 * g1.sum() / g0.sum()]; C = [np.ones(len(Z))]
    if target is not None: u = Z @ target; size = max(np.sqrt((g * u * u).sum() / g.sum()), 1e-9); C.append(u / size)
    M = np.column_stack(C + [Z]); q = np.r_[np.full(len(C), 1e-4), np.full(12, float(penalty))]
    def loss(b): t = M @ b; p = 1 / (1 + np.exp(-t)); return (g * (np.logaddexp(0, t) - y * t)).sum() + .5 * (q * b * b).sum(), M.T @ (g * (p - y)) + q * b
    def hess(b): t = M @ b; p = 1 / (1 + np.exp(-t)); return (M * (g * p * (1 - p))[:, None]).T @ M + np.diag(q)
    r = minimize(loss, np.zeros(M.shape[1]), jac=True, hess=hess, method="trust-exact", options={"gtol": 1e-7, "maxiter": 500}).x; return r[len(C):] + (target * r[1] / size if target is not None else 0)
from importlib import import_module
def main(settings):
    N, O = settings; TYPES = sorted(F["type"].unique()); R = J["types"]; out = []; worst_gap = 0
    for t in sorted(G["types"]):
        mine = F["type"] == t; fails = F[mine & F["fail"]].sort_values(["flag", "start"], kind="stable"); d = day(G["types"][t]["day"]); fails = fails[fails["flag"] <= d].head(K); assert int(fails["flag"].iloc[-1]) == d, (t, "day of the failure differs"); rest = [x for x in TYPES if x != t]; mean, sd = sums(known(d, rest))
        yF, yH = mine & F["fail"] & (F["flag"] > d) & (F["flag"] <= d + 365), mine & clean & (F["start"] > d) & (F["end"] <= d + 365); a, b = map(day, G["open"]); cut = yF & ((F["flag"] < a) | (F["flag"] > b))
        if cut.sum() < yF.sum() and cut.sum() >= 30: yF, yH = cut, yH & ((F["end"] < a) | (F["start"] > b))
        lF, lH = F["type"].isin(rest) & F["fail"] & (F["flag"] <= d) & (F["rows"] > 0), known(d, rest); first = pd.Series(False, index=F.index); first[fails.index] = True; own = known(d, [t])
        zn = N(t, mean, sd, lF, lH); zo = O(t, mean, sd, lF, lH, first & (F["rows"] > 0), own); fn, fo = (share(z[yH], z[yF]).mean() for z in (zn, zo)); m = R[t]["model"]["found"]; gap = [abs(fn - m["N"][0]), abs(fo - m[f"O, {K} failures"][0])]
        q0 = pd.Period(dt.date.fromordinal(d), "Q"); miss = {"own": [], "common": []}
        for q in range(1, 5):
            lo, hi, nxt = ((q0 + q + i).start_time.date().toordinal() for i in (-1, 0, 1)); test = mine & clean & (F["start"] >= hi) & (F["start"] < nxt); mo, co = known(hi, [t]) & (F["start"] >= lo), known(hi, rest) & (F["start"] >= lo)
            if test.sum() < 100 or mo.sum() < 100: break
            miss["own"].append((hi, share(zn[mo], zn[test]).mean())); miss["common"].append((hi, share(zn[co], zn[test], g=F["weight"][co].to_numpy()).mean()))
        for name in miss:
            for (_, x), r in zip(miss[name], R[t]["limits"]["quarters"]): gap.append(abs(x - r[name][0]))
        far = {n: np.exp(np.mean([abs(np.log(max(x, .0005) / .01)) for hi, x in ([v for v in miss[n] if not a <= v[0] <= b] if sum(not a <= v[0] <= b for v in miss[n]) >= 2 else miss[n])])) if miss[n] else np.nan for n in miss}; worst_gap = max(worst_gap, *gap); out.append((t, R[t]["family"], fn, fo, far["common"], far["own"])); print(f"{t:18s} failures {yF.sum():4d} healthy {yH.sum():6d} | N {fn:.4f} O {fo:.4f} | miss common {far['common']:.2f} own {far['own']:.2f} | largest difference to the run {max(gap):.6f}", flush=True)
    T = pd.DataFrame(out, columns=["type", "family", "N", "O", "common", "own"]); print("largest difference of all", worst_gap)
    # intervals of another kind: t interval over the means of the families, and a jackknife over families
    from scipy.stats import t as student
    for name, v in (("O minus N, points", 100 * (T["O"] - T["N"])), ("log of the ratio of the misses", np.log(T["common"] / T["own"]))):
        v = v.dropna(); fam = T["family"][v.index]; g = v.groupby(fam); n = g.ngroups; tot, cnt = g.sum(), g.size(); m = v.mean(); jack = [(tot.sum() - tot[x]) / (cnt.sum() - cnt[x]) for x in tot.index]; se = np.sqrt((n - 1) / n * ((np.array(jack) - np.mean(jack)) ** 2).sum()); h = student.ppf(.975, n - 1) * se; r = (m, m - h, m + h); print(name, "%.3f [%.3f, %.3f]" % r, "| as a factor %.2f [%.2f, %.2f]" % tuple(np.exp(r)) if "log" in name else "", f"| {len(v)} types, {n} families, jackknife over families")
    return T
if __name__ == "__main__":
    sys.path.insert(0, __file__.rsplit("/", 1)[0]); main(import_module("chosen").settings(sys.modules["__main__"]))
