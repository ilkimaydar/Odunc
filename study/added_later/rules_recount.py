"""rules_recount.py FOLDER: the second count of results/rule_rows.csv, two_years.csv, two_years_wait.csv and two_years_calls.csv, by a program that shares no code with the first (added_later/rules_table.py, added_later/two_years.py) or with the study's package.
FOLDER holds pack/, the packed windows of the main run: they are read with numpy alone, the days of the 500th disk and of the 50th failure come from the plan in results/main.json.
Own are the reader, the joining of equal days, the solver of the ridge regression (L-BFGS, then Newton steps), the limit (from the sorted distinct scores) and the calendar. From scikit-learn come only the boosted trees of the operator who waits.
Prints the largest difference for each file and stops if one is larger than a hundredth of an alarm or failure (trees: half of one)."""
import datetime, json, os, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ROOT = sys.argv[1]; PLAN = json.load(open(HERE + "/results/main.json"))["design"]; FIRST = json.load(open(HERE + "/results/main.json"))["first"]; ld = lambda n: np.load(f"{ROOT}/pack/{n}.npy")
note = json.load(open(ROOT + "/pack/pack.json")); NAME = np.array(note["types"]); LASTDAY = note["days"][1]; tp, bad, reported, kept, mass = ld("type").astype(int), ld("fail") == 1, ld("rows").astype(int), ld("stored").astype(int), ld("weight").astype(float)
begin = ld("start").astype(np.int64).cumsum(); f = ld("flag").astype(np.int64); flagged = np.where(f == 0, 0, f - 16000 + begin); finish = begin + 13; n = len(tp)
# ---- the days: undo the differences window by window, then number the distinct rows of twelve
delta = ld("x").T.astype(np.int64); owner = np.repeat(np.arange(n), kept); start_of = np.concatenate([[0], np.cumsum(kept)]); total = np.vstack([np.zeros((1, 12), np.int64), np.cumsum(delta, axis=0)]); value = (total[1:] - total[start_of[owner]]) % 256
word = value[:, :6] @ (256 ** np.arange(6)); word2 = value[:, 6:] @ (256 ** np.arange(6)); _, keep, code = np.unique(np.rec.fromarrays([word, word2]), return_index=True, return_inverse=True); U = value[keep].astype(float); code = code.ravel(); ZERO = np.flatnonzero((U == 0).all(1)); U = np.vstack([U, np.zeros((1, 12))]) if len(ZERO) == 0 else U; ZERO = len(U) - 1 if len(ZERO) == 0 else int(ZERO[0]); m = len(U)
share = 1.0 / np.maximum(reported, 1)
def bag(mask):
    """weight of every distinct row in a set of windows: each window counts one, spread evenly over its reported days"""
    w = np.bincount(code, weights=share[owner] * mask[owner], minlength=m); w[ZERO] += ((reported - kept) * share)[mask].sum(); return w
def known_healthy(day): return ~bad & (reported > 0) & (finish <= day - 30) & ((flagged == 0) | (flagged > day))
COUNTED = ~bad & (reported > 0) & (finish + 30 <= LASTDAY) & ((flagged == 0) | (flagged > finish + 30))
first_row, has = start_of[:-1], kept > 0
def window_scores(per_row):
    z = np.full(n, -np.inf); z[has] = np.maximum.reduceat(per_row[code], first_row[has]); rest = reported > kept; z[rest] = np.maximum(z[rest], per_row[ZERO]); return z
def center(w): mu = (w[:, None] * U).sum(0) / w.sum(); return mu, np.maximum(np.sqrt((w[:, None] * (U - mu) ** 2).sum(0) / w.sum()), .05)
def ridge_weights(fw, hw, mu, sd):
    """logistic regression, both groups with the same total weight, a hundred times the number of failures as penalty on the squared weights"""
    use = (fw > 0) | (hw > 0); Z = np.hstack([np.ones((use.sum(), 1)), (U[use] - mu) / sd]); a, b = fw[use], hw[use] * fw.sum() / hw.sum(); D = np.concatenate([[1e-4], np.full(12, 100.0 * fw.sum())])
    def loss(c): t = Z @ c; return (a * np.logaddexp(0, -t) + b * np.logaddexp(0, t)).sum() + .5 * (D * c * c).sum(), Z.T @ (b / (1 + np.exp(-t)) - a / (1 + np.exp(t))) + D * c
    c = minimize(loss, np.zeros(13), jac=True, method="L-BFGS-B", options=dict(maxiter=5000, ftol=1e-15, gtol=1e-9)).x
    for _ in range(4): p = 1 / (1 + np.exp(-(Z @ c))); c = c - np.linalg.solve((Z * ((a + b) * p * (1 - p))[:, None]).T @ Z + np.diag(D), loss(c)[1])
    return c[1:]
def cut_at(z, w=None, target=.01):
    """the limit: distinct scores from the top, until more than the target share is reached; the lot takes the part that is still missing"""
    s = pd.Series(np.ones(len(z)) if w is None else w).groupby(np.round(z, 9)).sum().sort_index(ascending=False); c = s.cumsum(); i = int((c.to_numpy() <= target * s.sum() * (1 + 1e-12)).sum()); i = min(i, len(s) - 1); return s.index[i], float(np.clip((target * s.sum() - (c.iloc[i] - s.iloc[i])) / s.iloc[i], 0, 1))
def hits(z, lim): z = np.round(z, 9); up, tie = z > lim[0], z == lim[0]; return up.sum() + lim[1] * tie.sum(), lim[1] * tie.sum(), up.sum()
dayno = lambda s: datetime.date.fromisoformat(s).toordinal()
def border(day, k): return (pd.Timestamp.fromordinal(int(day)).to_period("Q") + k).start_time.toordinal()
def maker(t): return "S" if t[:2] == "ST" else "W" if t[:2] == "WU" or t[:2] == "WD" else "H" if t[0] == "H" else "T"
def kin(t): return t[:next(i for i in range(2, len(t)) if not t[i].isdigit()) + 2] if t[:2] == "ST" else t[:9]
error = np.zeros(n, bool); np.logical_or.at(error, owner, (value[:, :5] > 0).any(1)); spotless = np.ones(n, bool); np.logical_and.at(spotless, owner, (value[:, :6] == 0).all(1)); KIN = np.array([kin(t) for t in NAME])
def borrowed(day, mine): fw, hw = bag(bad & (flagged <= day) & (reported > 0) & ~mine), bag(known_healthy(day) & ~mine); mu, sd = center(hw); return window_scores((U - mu) / sd @ ridge_weights(fw, hw, mu, sd)), window_scores(((U - mu) / sd).sum(1)), (fw, hw)
# ---- the quarters of test 2
A = pd.read_csv(HERE + "/results/rule_rows.csv").set_index(["type", "quarter", "rule"]); worst = {}; o0, o1 = map(dayno, PLAN["open"]); count = 0
def compare(name, new, old):
    d = abs(float(new) - float(old)); worst[name] = max(worst.get(name, 0), d); assert d < (.5 if name.startswith("waits") else .01), (name, new, old)
for t in sorted(PLAN["types"]):
    mine = NAME[tp] == t; day = dayno(PLAN["types"][t]["day"]); zb, ze, _ = borrowed(day, mine); family = (KIN[tp] == kin(t)) & ~mine
    for q in sorted({i[1] for i in A.index if i[0] == t}):
        lo, hi, nx = border(day, q - 1), border(day, q), border(day, q + 1); g = mine & COUNTED & (begin >= hi) & (begin < nx); e = mine & bad & (flagged >= hi) & (flagged < nx); k = known_healthy(hi) & (begin >= lo); own, com, fam = k & mine, k & ~mine, k & family
        R = {"equal weights, own limit": (ze, cut_at(ze[own])), "borrowed model, borrowed limit": (zb, cut_at(zb[com], mass[com])), "borrowed model, own limit": (zb, cut_at(zb[own])), "borrowed model, own limit at 0.33 percent": (zb, cut_at(zb[own], target=.0033))}
        if (t, q, "borrowed model, limit of the same family") in A.index: R["borrowed model, limit of the same family"] = (zb, cut_at(zb[fam], mass[fam]))
        for rule, (z, l) in R.items():
            r = A.loc[(t, q, rule)]; x, y = hits(z[g], l), hits(z[e], l); clean = l[1] * ((np.round(z, 9) == l[0]) & g & spotless).sum(); count += 1
            for a, b in ((g.sum(), "windows"), (e.sum(), "failures"), (x[0], "alarms"), (x[1], "lot"), (clean, "lot_clean"), (x[2], "strict"), (y[0], "found"), (y[1], "found_lot"), (y[2], "found_strict"), (mass[g].sum() * 91.25 / 14, "fleet")): compare("quarters: " + b, a, r[b])
        r = A.loc[(t, q, "error-count rule")]; count += 1; compare("quarters: error-count rule, alarms", (error & g).sum(), r["alarms"]); compare("quarters: error-count rule, found", (error & e).sum(), r["found"])
assert count == len(A), (count, len(A)); print(count, "rows of rule_rows.csv counted again")
# ---- the first two years
B = pd.read_csv(HERE + "/results/two_years.csv").set_index(["type", "day", "rule"]); count = 0; DAYS = [1, 30, 90, 180, 365, 730]; CALLS = pd.read_csv(HERE + "/results/two_years_calls.csv"); mine_calls = []; above = lambda z, l: np.round(z, 9) > l[0]
for t in sorted(FIRST):
    mine = NAME[tp] == t; d0 = dayno(PLAN["begin"][t]); there = sorted({i[1] for i in B.index if i[0] == t})
    for lo, hi in zip(DAYS, DAYS[1:]):
        if lo not in there: continue
        p, q = d0 + lo, d0 + hi; z, _, _ = borrowed(p, mine); c = known_healthy(p) & ~mine & (begin >= p - 120); com = cut_at(z[c], mass[c]); marks = [p] + [x for x in (border(p, i) for i in range(1, 6)) if p < x < q] + [q]
        for u, v in zip(marks, marks[1:]):
            g, e, own = mine & COUNTED & (begin >= u) & (begin < v), mine & bad & (flagged >= u) & (flagged < v), known_healthy(u) & mine; R = {"error-count rule": ((error & g).sum(),) * 2 + ((error & e).sum(),) * 2}; x, y = hits(z[g], com), hits(z[e], com); R["borrowed limit"] = (x[0], x[2], y[0], y[2])
            if own.sum() >= 100: l = cut_at(z[own]); x, y = hits(z[g], l), hits(z[e], l); R["local limit"] = (x[0], x[2], y[0], y[2]); R["procedure"] = (x[2], x[2], y[2], y[2])
            else: R["procedure"] = R["error-count rule"]
            if t in set(CALLS.type):
                for rule, hit in (("error-count rule", error), ("borrowed limit", above(z, com)), ("procedure", above(z, l) if own.sum() >= 100 else error)): mine_calls += [(t, rule, int(flagged[i] - d0), int(hit[i])) for i in np.flatnonzero(e)]
            for rule, v4 in R.items():
                r = B.loc[(t, u - d0, rule)]; count += 1; compare("two years: windows", g.sum(), r["windows"]); compare("two years: failures", e.sum(), r["failures"]); compare("two years: known", own.sum(), r["known"])
                for a, b in zip(v4, ("alarms", "strict", "found", "found_strict")): compare("two years: " + b, a, r[b])
assert count == len(B), (count, len(B)); print(count, "rows of two_years.csv counted again")
# ---- the operator who waits for fifty failures of the type
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
for r in pd.read_csv(HERE + "/results/two_years_wait.csv").to_dict("records"):
    t = r["type"]; mine = NAME[tp] == t; d0, day = dayno(PLAN["begin"][t]), dayno(PLAN["types"][t]["day"]); _, _, (fw, hw) = borrowed(day, mine); own_f = np.flatnonzero(mine & bad & (flagged <= day)); own_f = own_f[np.lexsort((own_f, flagged[own_f]))][:50]; pick = np.zeros(n, bool); pick[own_f] = True; pick &= reported > 0; gf, gh = 10 * bag(pick), bag(known_healthy(day) & mine); gh = gh * (gf.sum() / fw.sum() * hw.sum() / gh.sum())
    X, y, w = [], [], []
    for parts, lab in (((gf, fw), 1), ((gh, hw), 0)):
        zero = sum(p[ZERO] for p in parts); [(X.append(U[(p > 0) & (np.arange(m) != ZERO)]), w.append(p[(p > 0) & (np.arange(m) != ZERO)])) for p in parts]; X.append(np.zeros((200, 12))); w.append(np.full(200, zero / 200)); y.append(np.full(sum(len(i) for i in X) - sum(len(i) for i in y), lab))
    X, y, w = np.vstack(X), np.concatenate(y), np.concatenate(w); w = np.where(y == 1, w, w * w[y == 1].sum() / w[y == 0].sum()); tree = HistGradientBoostingClassifier(max_iter=150, learning_rate=.08, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1, early_stopping=False, random_state=0).fit(X.astype(np.float32), y, sample_weight=w * len(w) / w.sum()); z = window_scores(tree.decision_function(U.astype(np.float32)))
    end = d0 + 730; low = d0 + min(i[1] for i in B.index if i[0] == t); marks = [day + 1] + [x for x in (border(day, i) for i in range(1, 9)) if day + 1 < x < end] + [end]; s = np.zeros(4)
    for u, v in zip(marks, marks[1:]): l = cut_at(z[known_healthy(u) & mine]); a, b = hits(z[mine & COUNTED & (begin >= u) & (begin < v)], l), hits(z[mine & bad & (flagged >= u) & (flagged < v)], l); s += (a[0], a[2], b[0], b[2]); mine_calls += [(t, "waits", int(flagged[i] - d0), int(np.round(z[i], 9) > l[0])) for i in np.flatnonzero(mine & bad & (flagged >= u) & (flagged < v))]
    e = mine & bad & (flagged > d0) & (flagged >= low) & (flagged < end); mine_calls += [(t, "waits", int(flagged[i] - d0), 0) for i in np.flatnonzero(e & (flagged <= day))]; compare("waits: failures", e.sum(), r["failures"]); compare("waits: before", (e & (flagged <= day)).sum(), r["before"]); print(t, "waits: alarms, strict, found, found_strict", [round(x, 2) for x in s], "first count", [round(r[k], 2) for k in ("alarms", "strict", "found", "found_strict")])
    for a, k in zip(s, ("alarms", "strict", "found", "found_strict")): worst["waits: " + k] = max(worst.get("waits: " + k, 0), abs(a - r[k]))
assert sorted(mine_calls) == sorted(CALLS[["type", "rule", "day", "found"]].itertuples(index=False, name=None)); print(len(CALLS), "failures of two_years_calls.csv judged again, all alike")
for k, v in worst.items(): print(f"largest difference  {k:42s} {v:.6f}")
