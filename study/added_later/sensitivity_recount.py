"""Second count of A1 to A6: its own reading, limit, miss factor and resampling; no line shared with analyses.py.
Usage, in study/: python3 -I -B added_later/sensitivity_recount.py . results/sensitivity/analyses.json          (needs scipy)"""
import bisect
import csv
import json
import math
import sys

import numpy as np
from scipy.stats import rankdata

root, first_result = sys.argv[1], sys.argv[2]
main = json.load(open(root + "/results/main.json"))
types_ = main["types"]
opened = main["design"]["open"]
npz = {"first": np.load(root + "/results/scores_tests.npz"), "second": np.load(root + "/results/scores_second_operator.npz")}
other = json.load(open(root + "/results/second_operator/result2.json"))["types"]


def curve(values, weights, unseen=0.0):
    """descending list of (score, weight), total weight"""
    d = {}
    for v, w in zip(values.tolist(), weights.tolist()):
        d[v] = d.get(v, 0.0) + w
    pairs = sorted(d.items(), reverse=True)
    return pairs, sum(w for _, w in pairs) + unseen


def cut(c, r):
    pairs, total = c
    goal, have = r * total, 0.0
    for v, w in pairs:
        if have + w > goal:
            return v, (goal - have) / w
        have += w
    return pairs[-1][0], 1.0


def alarms(scores, weights, lim):
    v, p = lim
    return float(weights[scores > v].sum() + p * weights[scores == v].sum())


def frac(q, lim):
    return alarms(q["h"], q["hw"], lim) / float(q["hw"].sum())


data = {"first": {}, "second": {}}
for name in sorted(types_):
    qs = types_[name]["limits"]["quarters"]
    keep = [i + 1 for i, q in enumerate(qs) if q["first_day"] < opened[0] or q["first_day"] > opened[1]]
    if len(keep) < 2:
        continue
    rows = []
    for i in keep:
        z, k = npz["first"], f"{name}/quarter{i}/"
        rows.append(dict(q=i, day=qs[i - 1]["first_day"], s=z[k + "sets"], sw=z[k + "sets_number"].astype(float), h=z[k + "healthy"], hw=z[k + "healthy_number"].astype(float),
                         f=z[k + "failures"], o=z[k + "others"], ow=z[k + "others_weight"].astype(float), rest=float(z[k + "others_rest"][0])))
    data["first"][name] = rows
for name in sorted(other):
    z = npz["second"]
    idx = [q["quarter"] for q in other[name]["quarters"] if f"{name}/quarter{q['quarter']}/others" in z.files]
    if len(idx) < 2:
        continue
    rows = []
    for i in idx:
        k = f"{name}/quarter{i}/before/"
        rows.append(dict(q=i, s=z[k + "sets"], sw=z[k + "sets_number"].astype(float), h=z[k + "healthy"], hw=z[k + "healthy_number"].astype(float), f=z[k + "failures"],
                         stored=(float(z["limits/before"][i][0]), float(z["limits/before"][i][1])),
                         err=z[f"{name}/quarter{i}/errors/healthy"], errw=z[f"{name}/quarter{i}/errors/healthy_number"].astype(float)))
    data["second"][name] = rows
family = {"first": [types_[t]["family"] for t in data["first"]], "second": [other[t]["family"] for t in data["second"]]}


def own_limit(q, r):
    return cut(curve(q["s"], q["sw"]), r)


def lent_limit(q, r, op):
    if op == "second":
        return q["stored"]
    return cut(curve(q["o"], q["ow"], q["rest"]), r)


def factor(shares, aim=0.01, floor=20.0):
    return math.exp(sum(abs(math.log(max(x, aim / floor) / aim)) for x in shares) / len(shares))


def boot(values, fam, stat):
    names = sorted(set(fam))
    draw = np.random.default_rng(20261225).integers(0, len(names), (4000, len(names)))
    groups = [[i for i, f in enumerate(fam) if f == n] for n in names]
    out = []
    for row in draw:
        members = [i for g in row for i in groups[g]]
        out.append(stat([values[i] for i in members]))
    out = np.array(out, float)
    out = out[np.isfinite(out)]
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


mean = lambda v: sum(v) / len(v)
geo = lambda v: math.exp(mean([math.log(x) for x in v]))
shares = {}
for op in data:
    for which in ("local", "borrowed"):
        shares[op, which] = [[frac(q, own_limit(q, .01) if which == "local" else lent_limit(q, .01, op)) for q in rows] for rows in data[op].values()]

got = {}
names = list(data["first"])
for target in (.001, .002, .005, .01, .02, .05, .10):
    lo_ = [[frac(q, own_limit(q, target)) for q in data["first"][t]] for t in names]
    bo_ = [[frac(q, lent_limit(q, target, "first")) for q in data["first"][t]] for t in names]
    for label in ("all", "strict"):
        pick = [i for i, t in enumerate(names) if label == "all" or types_[t]["model"]["found"]["N"][1] is not None]
        b, l = [factor(bo_[i], target) for i in pick], [factor(lo_[i], target) for i in pick]
        logs = [math.log(x / y) for x, y in zip(b, l)]
        fam = [family["first"][i] for i in pick]
        a, z = boot(logs, fam, mean)
        got["a1", round(100 * target, 3), label] = [geo(b), geo(l), math.exp(mean(logs)), math.exp(a), math.exp(z)]

measures = {
    "miss, floor of a tenth": lambda v: factor(v, floor=10.0),
    "miss, floor of a hundredth": lambda v: factor(v, floor=100.0),
    "distance in points": lambda v: 100 * mean([abs(x - .01) for x in v]),
    "quarters within a factor of 1.5": lambda v: 100 * mean([1.0 if .01 / 1.5 <= x <= .015 else 0.0 for x in v]),
    "quarters within a factor of 2": lambda v: 100 * mean([1.0 if .005 <= x <= .02 else 0.0 for x in v]),
    "quarters above twice the target": lambda v: 100 * mean([1.0 if x > .02 else 0.0 for x in v]),
    "quarters above the target": lambda v: 100 * mean([1.0 if x > .01 else 0.0 for x in v]),
}
for op in data:
    for name, f in measures.items():
        b, l = [f(v) for v in shares[op, "borrowed"]], [f(v) for v in shares[op, "local"]]
        if name.startswith("miss"):
            d = [math.log(x / y) for x, y in zip(b, l)]
            a, z = boot(d, family[op], mean)
            got["a2", op, name] = [geo(b), geo(l), math.exp(mean(d)), math.exp(a), math.exp(z)]
        else:
            d = [x - y for x, y in zip(b, l)]
            a, z = boot(d, family[op], mean)
            got["a2", op, name] = [mean(b), mean(l), mean(d), a, z]


def rank_corr(pairs):
    x, y = rankdata([p[0] for p in pairs]), rankdata([p[1] for p in pairs])
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


rules = list(csv.DictReader(open(root + "/results/rule_rows.csv", newline="")))
for op in data:
    pairs = []
    for i, (t, rows) in enumerate(data[op].items()):
        if op == "first":
            want = {str(q["q"]) for q in rows}
            back = [float(r["alarms"]) / float(r["windows"]) for r in rules if r["type"] == t and r["rule"] == "error-count rule" and r["quarter"] in want]
        else:
            back = [float(q["errw"][q["err"] > 0].sum() / q["errw"].sum()) for q in rows]
        rate = math.exp(mean([math.log(max(s, .01 / 20)) for s in shares[op, "borrowed"][i]]))
        pairs.append((mean(back), rate))
    a, z = boot(pairs, family[op], rank_corr)
    got["a3", op] = [rank_corr(pairs), a, z]

for number in (100, 200, 500, 1000, "all"):
    pick = [t for t in names if number == "all" or min(q["sw"].sum() for q in data["first"][t]) >= number]
    res = {m: [] for m in ("local", 100, 500, 2000)}
    for t in pick:
        per = {m: [] for m in res}
        for q in data["first"][t]:
            full = np.repeat(q["s"], q["sw"].astype(int))
            inner = {m: [] for m in res}
            for draw in range(1 if number == "all" else 20):
                own = full if number == "all" else np.random.default_rng([20270101, q["q"], number, draw]).choice(full, number, replace=False)
                ones = np.ones(len(own))
                lims = {"local": cut(curve(own, ones), .01)}
                lent_total = float(q["ow"].sum() + q["rest"])
                for m in (100, 500, 2000):
                    scale = m / lent_total
                    lims[m] = cut(curve(np.concatenate([own, q["o"]]), np.concatenate([ones, q["ow"] * scale]), q["rest"] * scale), .01)
                for m, lim in lims.items():
                    inner[m].append(abs(math.log(max(frac(q, lim), .0005) / .01)))
            for m in res:
                per[m].append(mean(inner[m]))
        for m in res:
            res[m].append(mean(per[m]))
    fam = [types_[t]["family"] for t in pick]
    for m in (100, 500, 2000):
        d = [x - y for x, y in zip(res[m], res["local"])]
        a, z = boot(d, fam, mean)
        got["a4", str(number), m] = [math.exp(mean(res["local"])), math.exp(mean(res[m])), math.exp(mean(d)), math.exp(a), math.exp(z)]

for op in data:
    exact, found_e, found_o = [], [], []
    for t, rows in data[op].items():
        v, fe, fo, nf = [], 0.0, 0.0, 0
        for q in rows:
            ordered = sorted(np.repeat(q["s"], q["sw"].astype(int)).tolist())
            n = len(ordered)

            def chance(x):
                above = n - bisect.bisect_right(ordered, x)
                same = bisect.bisect_right(ordered, x) - bisect.bisect_left(ordered, x)
                return min(1.0, max(0.0, (.01 * (n + 1) - above) / (same + 1)))

            v.append(sum(chance(x) * w for x, w in zip(q["h"].tolist(), q["hw"].tolist())) / float(q["hw"].sum()))
            fe += sum(chance(x) for x in q["f"].tolist())
            fo += alarms(q["f"], np.ones(len(q["f"])), own_limit(q, .01))
            nf += len(q["f"])
        exact.append(v)
        if nf:
            found_e.append(100 * fe / nf)
            found_o.append(100 * fo / nf)
    o, e = [factor(v) for v in shares[op, "local"]], [factor(v) for v in exact]
    d = [math.log(x / y) for x, y in zip(e, o)]
    a, z = boot(d, family[op], mean)
    got["a5", op] = [geo(o), geo(e), math.exp(mean(d)), math.exp(a), math.exp(z), 100 * mean([mean(v) for v in shares[op, "local"]]), 100 * mean([mean(v) for v in exact]), mean(found_o), mean(found_e)]

choices = {f"quarter {k} after the 50th failure": (lambda q, k=k: q["q"] == k) for k in (1, 2, 3, 4)}
choices["quarters that start before 2020"] = lambda q: q["day"] < "2020-01-01"
choices["quarters that start in 2020 or later"] = lambda q: q["day"] >= "2020-01-01"
for name, f in choices.items():
    b, l, fam = [], [], []
    for i, t in enumerate(names):
        rows = data["first"][t]
        sel = [j for j, q in enumerate(rows) if f(q)]
        if sel:
            b.append(factor([shares["first", "borrowed"][i][j] for j in sel]))
            l.append(factor([shares["first", "local"][i][j] for j in sel]))
            fam.append(family["first"][i])
    d = [math.log(x / y) for x, y in zip(b, l)]
    a, z = boot(d, fam, mean)
    got["a6", name] = [geo(b), geo(l), math.exp(mean(d)), math.exp(a), math.exp(z)]

# compare with the first program
A = json.load(open(first_result))
want = {}
for r in A["a1"]:
    want["a1", round(r["target"], 3), r["set"]] = [r["borrowed"], r["local"], r["ratio"], r["lo"], r["hi"]]
for r in A["a2"]:
    want["a2", r["operator"], r["measure"]] = [r["borrowed"], r["local"], r["difference"], r["lo"], r["hi"]]
for op, r in A["a3"].items():
    want["a3", op] = [r["rho"], r["lo"], r["hi"]]
for r in A["a4"]:
    want["a4", str(r["n"]), r["m"]] = [r["local"], r["blend"], r["ratio"], r["lo"], r["hi"]]
for op, r in A["a5"].items():
    want["a5", op] = [r[k] for k in ("ours", "exact", "ratio", "lo", "hi", "mean_share_ours", "mean_share_exact", "found_ours", "found_exact")]
for r in A["a6"]:
    want["a6", r["group"]] = [r["borrowed"], r["local"], r["ratio"], r["lo"], r["hi"]]
assert set(want) == set(got), set(want) ^ set(got)
n = sum(len(v) for v in want.values())
bad = [(k, i, x, y) for k in want for i, (x, y) in enumerate(zip(want[k], got[k])) if not abs(x - y) <= 1e-8 * max(1.0, abs(x))]
print("second count:", n, "numbers compared,", len(bad), "differ")
for b in bad[:20]:
    print("  ", b)
sys.exit(1 if bad else 0)
