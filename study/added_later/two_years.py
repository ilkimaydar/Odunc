"""two_years.py FOLDER_OF_THE_PACK: the first two years of every disk type whose beginning is visible (30 types), rule by rule, with and without the lot at ties. Counted after the tests, from the stored windows of the sealed run,
with the program of the study. added_later/rules_recount.py counts the same again and shares no code with this file.
As in the study the borrowed model is learned anew on days 1, 30, 90, 180 and 365 after the 500th disk, and a limit from the type itself is set on these days and at every quarter border between them, on all its healthy windows so far.
Writes results/two_years.csv: one row for each type, stretch of days between two such limits, and rule. The rule of the package is called 'procedure': the error-count rule until 100 healthy windows are known, then an alarm above the local limit, none at a tie.
Writes results/two_years_wait.csv: the operator who waits for the 50th failure of the type, for two types, and results/two_years_calls.csv: for these types every failure and whether a rule had raised an alarm before (none at a tie).
The program stops if a share of the sealed run (rules 'any count', limit of all other types, limit of its own healthy disks) does not come out again."""
import csv, importlib.util, json, os, sys, types
import numpy as np
if importlib.util.find_spec("polars") is None: sys.modules["polars"] = types.ModuleType("polars")          # only the reader of the archives needs it, and no archive is read here
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
from newtype import main as M  # noqa: E402
if not hasattr(sys.modules.get("polars"), "DataFrame"): sys.modules.pop("polars", None)          # the stand-in must not be seen by other packages
from newtype.models import called, limit, ridge  # noqa: E402
from newtype.settings import N, O, fit_n, fit_o  # noqa: E402
J = json.load(open(os.path.join(P, "results", "main.json"))); M.load(sys.argv[1], J["design"]); S, G, A, num = M.S, M.G, M.A, M.num; at = np.repeat(np.arange(len(S.type)), S.stored); rows, wait, calls = [], [], []; PAIR = ("WUH722222ALE6L4", "ST4000DM000")
five = np.zeros(len(S.type), bool); five[np.unique(at[(S.X[:, :5] > 0).any(1)])] = True; STEPS = [1, 30, 90, 180, 365, 730]
def split(z, lim): return z > lim[0], np.isfinite(z) & (z == lim[0])
for t in sorted(J["first"]):
    d0 = num(G["begin"][t]); a, b = A[t]; oth = M.others(t); me = np.zeros(len(S.type), bool); me[a:b] = True
    for k, (lo, hi) in enumerate(zip(STEPS, STEPS[1:])):
        if k >= len(J["first"][t]) or "left out" in J["first"][t][k]: continue
        old = J["first"][t][k]; p, q = d0 + lo, d0 + hi; F, H, scale, _, _ = M.lent(p, oth); z = S.scores(fit_n(N[G["N"]], F, H, scale), 0, len(S.type)); c = M.known(p, oth, p - 120); common = limit(z[c], .01, S.weight[c]); cut = [p] + [x for x in M.quarters(p, 5) if p < x < q] + [q]; seen = {}
        for u, v in zip(cut, cut[1:]):
            g = np.flatnonzero(me & M.FINE & (S.start >= u) & (S.start < v)); e = np.flatnonzero(me & (S.fail == 1) & (S.flag >= u) & (S.flag < v)); own = M.known(u, me, 0); base = dict(type=t, family=M.D.family(t), step=f"{lo}-{hi}", day=u - d0, windows=len(g), failures=len(e), known=len(own))
            def note(rule, hit):
                if t in PAIR: calls.extend(dict(type=t, rule=rule, day=int(S.flag[i] - d0), found=int(h)) for i, h in zip(e, hit))
            def put(rule, al, st, fo, fs): rows.append(dict(base, rule=rule, alarms=round(float(al), 6), strict=int(st), found=round(float(fo), 6), found_strict=int(fs))); seen.setdefault(rule, []).append(rows[-1])
            put("error-count rule", five[g].sum(), five[g].sum(), five[e].sum(), five[e].sum()); (gu, _), (eu, _) = split(z[g], common), split(z[e], common); put("borrowed limit", called(z[g], common).sum(), gu.sum(), called(z[e], common).sum(), eu.sum()); note("error-count rule", five[e]); note("borrowed limit", eu)
            if len(own) >= 100:
                l = limit(z[own], .01); (gu, _), (eu, _) = split(z[g], l), split(z[e], l); put("local limit", called(z[g], l).sum(), gu.sum(), called(z[e], l).sum(), eu.sum()); put("procedure", gu.sum(), gu.sum(), eu.sum(), eu.sum()); note("procedure", eu)
            else: put("procedure", five[g].sum(), five[g].sum(), five[e].sum(), five[e].sum()); note("procedure", five[e])
        for rule, name in (("error-count rule", "any count"), ("borrowed limit", "limit of all other types"), ("local limit", "limit of its own healthy disks so far")):
            if name in old["rules"]: x = seen[rule]; assert abs(sum(r["alarms"] for r in x) / old["healthy"] - old["rules"][name][0]) < 1e-7 and abs(sum(r["found"] for r in x) - old["rules"][name][1]) < 1e-4, (t, lo, rule)
for t in PAIR:
    v = G["types"][t]; d0, day = num(v["begin"]), num(v["day"]); a, b = A[t]; me = np.zeros(len(S.type), bool); me[a:b] = True; F, H, scale, _, _ = M.lent(day, M.others(t)); mine = a + np.flatnonzero((S.fail[a:b] == 1) & (S.flag[a:b] <= day)); mine = mine[np.lexsort((mine, S.flag[mine]))][:G["k"]]; own = np.flatnonzero(me & S.healthy(day))
    m = fit_o(O[G["O"]], S.table(np.sort(mine[S.rows[mine] > 0])), S.table(own), F, H, scale, ridge(F, H, scale, .01 * F[1].sum()).b); z = np.full(len(S.type), -np.inf); z[a:b] = S.scores(m, a, b); end = d0 + 730; first = d0 + next(int(r["day"]) for r in rows if r["type"] == t)
    cut = [day + 1] + [x for x in M.quarters(day, 8) if day + 1 < x < end] + [end]; e = np.flatnonzero(me & (S.fail == 1) & (S.flag > d0) & (S.flag >= first) & (S.flag < end)); n = dict(type=t, wait=day - d0, failures=len(e), before=int((S.flag[e] <= day).sum()), windows=0, alarms=0.0, strict=0, found=0.0, found_strict=0)
    for u, w in zip(cut, cut[1:]):
        l = limit(z[M.known(u, me, 0)], .01); g = np.flatnonzero(me & M.FINE & (S.start >= u) & (S.start < w)); f = e[(S.flag[e] >= u) & (S.flag[e] < w)]; n["windows"] += len(g); n["alarms"] += float(called(z[g], l).sum()); n["strict"] += int((z[g] > l[0]).sum()); n["found"] += float(called(z[f], l).sum()); n["found_strict"] += int((z[f] > l[0]).sum()); calls += [dict(type=t, rule="waits", day=int(S.flag[i] - d0), found=int(z[i] > l[0])) for i in f]
    calls += [dict(type=t, rule="waits", day=int(S.flag[i] - d0), found=0) for i in e[S.flag[e] <= day]]; wait.append({k: round(x, 6) if isinstance(x, float) else x for k, x in n.items()})
calls.sort(key=lambda r: (r["type"], r["rule"], r["day"], r["found"]))
for name, r in (("two_years.csv", rows), ("two_years_wait.csv", wait), ("two_years_calls.csv", calls)):
    with open(os.path.join(P, "results", name), "w", newline="") as f: w = csv.DictWriter(f, list(r[0])); w.writeheader(); w.writerows(r)
print(len(rows), "rows; the shares of the sealed run came out again"); [print(x) for x in wait]
