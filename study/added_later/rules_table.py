"""rules_table.py FOLDER_OF_THE_PACK: what an operator gets from each rule in the quarters of test 2 (up to four after the 50th failure, outside the settings months). Counted after the tests, from the packed windows of the main run
(the folder that newtype/pack.py writes), with the program of the study. added_later/rules_recount.py counts the same again and shares no code with this file.
Writes results/rule_rows.csv: one row for each type, rule and quarter.
  windows, fleet   healthy windows counted, and the windows of all disks of the type that they stand for
  alarms           healthy windows above the limit, plus the part of those exactly at the limit that the lot takes (so that the target share is met on the data that set the limit)
  lot, lot_clean   of these: taken by the lot; taken by the lot although every counter of the window stands at zero
  strict           healthy windows above the limit only
  failures, found, found_lot, found_strict   the same for the failures of the quarter
The program stops if a number differs from the sealed run (limits of all types: borrowed, family, own) or from the check of the study (equal weights, results/simplest_rule.csv)."""
import csv, importlib.util, json, os, sys, types
import numpy as np
if importlib.util.find_spec("polars") is None: sys.modules["polars"] = types.ModuleType("polars")          # only the reader of the archives needs it, and no archive is read here
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); NEW = P; sys.path.insert(0, P)
from newtype import main as M  # noqa: E402
if not hasattr(sys.modules.get("polars"), "DataFrame"): sys.modules.pop("polars", None)          # the stand-in must not be seen by other packages
from newtype.models import called, equal, limit  # noqa: E402
from newtype.settings import N, fit_n  # noqa: E402
J = json.load(open(os.path.join(P, "results", "main.json"))); M.load(sys.argv[1], J["design"]); S, G, A = M.S, M.G, M.A; o0, o1 = (M.num(x) for x in G["open"]); rows = []; CHECK = {r["type"]: r for r in csv.DictReader(open(os.path.join(NEW, "results", "simplest_rule.csv")))}
five = np.zeros(len(S.type), bool); at = np.repeat(np.arange(len(S.type)), S.stored); five[np.unique(at[(S.X[:, :5] > 0).any(1)])] = True                                 # a window in which one of the five counters stands above zero
clean = np.ones(len(S.type), bool); clean[np.unique(at[(S.X[:, :6] > 0).any(1)])] = False                                                                                 # a window in which all six stand at zero
for t in sorted(G["types"]):
    day = M.num(G["types"][t]["day"]); a, b = A[t]; me = np.zeros(len(S.type), bool); me[a:b] = True; oth = M.others(t); kin = oth & ~M.others(t, "family"); F, H, scale, _, _ = M.lent(day, oth); Q = M.quarters(day, 5)
    score = {"borrowed": S.scores(fit_n(N[G["N"]], F, H, scale), 0, len(S.type)), "equal": S.scores(equal(scale), 0, len(S.type))}; stored = J["types"][t]["limits"]["quarters"]; use = [i for i, q in enumerate(stored) if not o0 <= M.num(q["first_day"]) <= o1]; use = use if len(use) >= 2 else list(range(len(stored))); eq = []
    for i in use:
        before, start, stop = Q[i:i + 3]; q = stored[i]; g = np.flatnonzero(me & M.FINE & (S.start >= start) & (S.start < stop)); e = np.flatnonzero(me & (S.fail == 1) & (S.flag >= start) & (S.flag < stop)); assert (len(g), len(e)) == (q["healthy"], q["failures"]), t
        own, common, near = M.known(start, me, before), M.known(start, oth, before), M.known(start, kin, before); w = S.weight[g].astype(float); base = dict(type=t, family=J["types"][t]["family"], tested=int(sum(not o0 <= M.num(x["first_day"]) <= o1 for x in stored) >= 2), quarter=i + 1, windows=len(g), fleet=round(float(w.sum()) * 91.25 / 14, 3), failures=len(e))
        def put(rule, z, src, weights, target=.01):
            v, p = limit(z[src], target, weights); up, tie = z[g] > v, np.isfinite(z[g]) & (z[g] == v); fu, ft = z[e] > v, np.isfinite(z[e]) & (z[e] == v); assert abs(called(z[g], (v, p)).sum() - up.sum() - p * tie.sum()) < 1e-6
            rows.append(dict(base, rule=rule, alarms=round(up.sum() + p * tie.sum(), 6), lot=round(p * tie.sum(), 6), lot_clean=round(p * (tie & clean[g]).sum(), 6), strict=int(up.sum()), found=round(fu.sum() + p * ft.sum(), 6), found_lot=round(p * ft.sum(), 6), found_strict=int(fu.sum()))); return rows[-1]
        rows.append(dict(base, rule="error-count rule", alarms=int(five[g].sum()), lot=0, lot_clean=0, strict=int(five[g].sum()), found=int(five[e].sum()), found_lot=0, found_strict=int(five[e].sum())))
        eq.append(put("equal weights, own limit", score["equal"], own, None)); r = put("borrowed model, borrowed limit", score["borrowed"], common, S.weight[common]); assert abs(r["alarms"] / len(g) - q["common"][0]) < 1e-9 and abs(r["found"] - q["common"][1]) < 1e-5, (t, i)
        if "same family" in q: r = put("borrowed model, limit of the same family", score["borrowed"], near, S.weight[near]); assert abs(r["alarms"] / len(g) - q["same family"][0]) < 1e-9 and abs(r["found"] - q["same family"][1]) < 1e-5, (t, i)
        put("borrowed model, own limit at 0.33 percent", score["borrowed"], own, None, .0033)          # as many false alarms in the whole fleet as the borrowed limit
        r = put("borrowed model, own limit", score["borrowed"], own, None); assert abs(r["alarms"] / len(g) - q["own"][0]) < 1e-9 and abs(r["found"] - q["own"][1]) < 1e-5, (t, i)
    assert abs(sum(r["found"] for r in eq) / sum(r["failures"] for r in eq) - float(CHECK[t]["equal_found"])) < 1e-6 and abs(np.mean([r["alarms"] / r["windows"] for r in eq]) - float(CHECK[t]["equal_false_calls"])) < 1e-8, t
with open(os.path.join(P, "results", "rule_rows.csv"), "w", newline="") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "rows; all limits of the sealed run and the check with equal weights came out again")
