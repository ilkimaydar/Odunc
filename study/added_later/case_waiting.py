"""One more row for the picture of one type, computed for the picture only (not in the design): the operator who waits for the 50th failure of the type. Until that day nothing is called; from then on the model that may use these 50 failures calls (O), with the limit of the type's own healthy disks so far, set anew every quarter as in rule (d).
Usage: case_waiting.py FOLDER_OF_THE_PACK design.json TYPE FIGURE_DATA_FOLDER"""
import csv, json, os, sys
import numpy as np
from newtype import main as M
from newtype.models import called, limit, ridge
from newtype.settings import O, fit_o
pack, design, t, data = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3], sys.argv[4]; M.load(pack, design); S, num = M.S, M.num; v = design["types"][t]; d0, day = num(v["begin"]), num(v["day"]); a, b = M.A[t]; me = np.zeros(len(S.type), bool); me[a:b] = True
F, H, scale, _, _ = M.lent(day, M.others(t)); mine = a + np.flatnonzero((S.fail[a:b] == 1) & (S.flag[a:b] <= day)); mine = mine[np.lexsort((mine, S.flag[mine]))][:design["k"]]; own = np.flatnonzero(me & S.healthy(day)); m = fit_o(O[design["O"]], S.table(np.sort(mine[S.rows[mine] > 0])), S.table(own), F, H, scale, ridge(F, H, scale, .01 * F[1].sum()).b); z = np.full(len(S.type), -np.inf); z[a:b] = S.scores(m, a, b)
out, false, healthy = [], 0.0, 0; end = d0 + 730; e = np.flatnonzero(me & (S.fail == 1) & (S.flag > d0) & (S.flag < end)); hit = {int(i): 0.0 for i in e}; cut = [day + 1] + [x for x in M.quarters(day, 8) if day + 1 < x < end] + [end]
for u, w in zip(cut, cut[1:]):
    l = limit(z[M.known(u, me, 0)], .01); g = np.flatnonzero(me & M.FINE & (S.start >= u) & (S.start < w)); false += called(z[g], l).sum(); healthy += len(g)
    for i in e[(S.flag[e] >= u) & (S.flag[e] < w)]: hit[int(i)] = float(called(z[i:i + 1], l)[0])
rows = [[int(S.flag[i] - d0), "wait for 50 failures of its own", round(c, 3)] for i, c in sorted(hit.items(), key=lambda x: (S.flag[x[0]], x[0]))]; early = int(sum(S.flag[i] <= day for i in e))
with open(data + "/case_calls.csv", newline="") as f: old = [r for r in csv.reader(f) if r[1] != "wait for 50 failures of its own"]
with open(data + "/case_calls.csv", "w", newline="") as f: csv.writer(f).writerows(old + rows)
with open(data + "/case_rules.csv", newline="") as f: old = [r for r in csv.reader(f) if r[0] != "wait for 50 failures of its own"]
with open(data + "/case_rules.csv", "w", newline="") as f: csv.writer(f).writerows(old + [["wait for 50 failures of its own", day - d0, 730, len(e), sum(hit.values()), healthy, false]])
print(t, "50th failure on day", day - d0, "| failures until then", early, "| after it", len(e) - early, "called", round(sum(hit.values()), 1), "| of all", round(sum(hit.values()) / len(e), 3), "| false calls per 100 since then", round(100 * false / healthy, 2))
