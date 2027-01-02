"""Analyses A1 to A6 of ../plans/PLAN_SENSITIVITY.md, from the stored scores of the public package; no daily row is read. Counted after the tests.
Usage, in study/: python3 -B added_later/sensitivity.py . OUT_FOLDER          (what it wrote is in results/sensitivity/)
The program stops unless the stored false-alarm share of both limits comes out again in every type and quarter of test 2."""
import csv
import hashlib
import json
import math
import os
import sys

import numpy as np

AIM, DRAWS, SEED = 0.01, 4000, 20261225
P, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
J = json.load(open(os.path.join(P, "results", "main.json")))
G = J["design"]
R = J["types"]
Z = np.load(os.path.join(P, "results", "scores_tests.npz"))
Z2 = np.load(os.path.join(P, "results", "scores_second_operator.npz"))
R2 = json.load(open(os.path.join(P, "results", "second_operator", "result2.json")))
RULE_ROWS = list(csv.DictReader(open(os.path.join(P, "results", "rule_rows.csv"), newline="")))
OPEN = G["open"]


def limit(value, number, share, rest=0.0):
    """value: different scores from high to low with number or weight, rest: weight of all lower ones -> (score at the limit, part of its ties)"""
    want = share * (float(np.sum(number, dtype=float)) + rest)
    above = np.cumsum(np.asarray(number, float))
    i = int(np.searchsorted(above, want, side="right"))
    if i >= len(value):
        return float(value[-1]), 1.0
    before = float(above[i - 1]) if i else 0.0
    return float(value[i]), (want - before) / float(number[i])


def called(z, lim, number=None):
    number = np.ones(len(z)) if number is None else np.asarray(number, float)
    return float(number[z > lim[0]].sum() + lim[1] * number[z == lim[0]].sum())


def miss_of(shares, target=AIM, floor=20):
    return math.exp(float(np.mean([abs(math.log(max(x, target / floor) / target)) for x in shares])))


def drawn(families):
    names, u = np.unique(families, return_inverse=True)
    i = np.random.default_rng(SEED).integers(0, len(names), (DRAWS, len(names)))

    def mean_of(v):
        s = np.bincount(u, v, len(names))
        n = np.bincount(u, minlength=len(names)).astype(float)
        return s[i].sum(1) / n[i].sum(1)
    return mean_of


def interval(values, families):
    values = np.asarray(values, float)
    b = drawn(families)(values)
    return float(values.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))


def ratio_interval(log_ratio, families):
    return tuple(math.exp(x) for x in interval(log_ratio, families))


# ---------------------------------------------------------------- the types and quarters of test 2
def quarters_of(t):
    first = [x["first_day"] for x in R[t]["limits"]["quarters"]]
    use = [q for q in range(1, len(first) + 1) if not OPEN[0] <= first[q - 1] <= OPEN[1]]
    return (use, first) if len(use) >= 2 else ([], first)


FIRST_OP = {}
for t in sorted(R):
    use, first = quarters_of(t)
    if not use:
        continue
    rows = []
    for q in use:
        k = f"{t}/quarter{q}"
        rows.append(dict(q=q, first_day=first[q - 1],
                         sets=Z[k + "/sets"], sets_n=Z[k + "/sets_number"].astype(float),
                         healthy=Z[k + "/healthy"], healthy_n=Z[k + "/healthy_number"].astype(float),
                         failures=Z[k + "/failures"],
                         others=Z[k + "/others"], others_w=Z[k + "/others_weight"].astype(float),
                         rest=float(Z[k + "/others_rest"][0])))
    FIRST_OP[t] = rows
TYPES = sorted(FIRST_OP)
FAMILY = [R[t]["family"] for t in TYPES]


def share(r, lim):
    return called(r["healthy"], lim, r["healthy_n"]) / r["healthy_n"].sum()


def local(r, target=AIM):
    return limit(r["sets"], r["sets_n"], target)


def borrowed(r, target=AIM):
    return limit(r["others"], r["others_w"], target, r["rest"])


# gate: the stored shares of the sealed run
for t in TYPES:
    for r in FIRST_OP[t]:
        stored = R[t]["limits"]["quarters"][r["q"] - 1]
        assert abs(share(r, local(r)) - stored["own"][0]) < 1e-9, (t, r["q"], "own")
        assert abs(share(r, borrowed(r)) - stored["common"][0]) < 1e-9, (t, r["q"], "common")
print("gate: both stored shares came out again in", sum(len(v) for v in FIRST_OP.values()), "quarters of", len(TYPES), "types")

# second operator: borrowed limit of the first operator (stored at 1 percent only), local limit from the type itself
SECOND = {}
for t, x in sorted(R2["types"].items()):
    q = [y["quarter"] for y in x["quarters"] if f"{t}/quarter{y['quarter']}/others" in Z2.files]
    if len(q) < 2:
        continue
    rows = []
    for i in q:
        k = f"{t}/quarter{i}/before"
        rows.append(dict(q=i, sets=Z2[k + "/sets"], sets_n=Z2[k + "/sets_number"].astype(float),
                         healthy=Z2[k + "/healthy"], healthy_n=Z2[k + "/healthy_number"].astype(float),
                         failures=Z2[k + "/failures"], stored_borrowed=tuple(float(v) for v in Z2["limits/before"][i]),
                         errors=(Z2[f"{t}/quarter{i}/errors/healthy"], Z2[f"{t}/quarter{i}/errors/healthy_number"].astype(float))))
    SECOND[t] = rows
TYPES2 = sorted(SECOND)
FAMILY2 = [R2["types"][t]["family"] for t in TYPES2]
out = {"types_first": len(TYPES), "types_second": len(TYPES2)}


def per_type_shares(data, types, which, target=AIM):
    o = []
    for t in types:
        v = []
        for r in data[t]:
            if which == "local":
                lim = local(r, target)
            elif data is SECOND:
                assert target == AIM
                lim = r["stored_borrowed"]
            else:
                lim = borrowed(r, target)
            v.append(share(r, lim))
        o.append(v)
    return o


BASE = {("first", w): per_type_shares(FIRST_OP, TYPES, w) for w in ("local", "borrowed")}
BASE.update({("second", w): per_type_shares(SECOND, TYPES2, w) for w in ("local", "borrowed")})
typical = lambda v: math.exp(float(np.mean(np.log(v))))
for op in ("first", "second"):
    for w in ("local", "borrowed"):
        out[f"check.{op}.{w}.miss"] = typical([miss_of(v) for v in BASE[op, w]])
STORED = json.load(open(os.path.join(P, "results", "tables", "verdicts.json")))["h2"]
assert abs(out["check.first.borrowed.miss"] - STORED["common"]) < 1e-6 and abs(out["check.first.local.miss"] - STORED["own"]) < 1e-6, out


# ---------------------------------------------------------------- A1 target sweep
def strict_type(t):
    return R[t]["model"]["found"]["N"][1] is not None


a1 = []
for target in (.001, .002, .005, .01, .02, .05, .10):
    # the stored part of the lenders' scores must reach the limit
    for t in TYPES:
        for r in FIRST_OP[t]:
            assert r["others_w"].sum() >= target * (r["others_w"].sum() + r["rest"]), (t, target)
    own = per_type_shares(FIRST_OP, TYPES, "local", target)
    bor = per_type_shares(FIRST_OP, TYPES, "borrowed", target)
    for label, keep in (("all", [True] * len(TYPES)), ("strict", [strict_type(t) for t in TYPES])):
        mo = [miss_of(v, target) for v, k in zip(own, keep) if k]
        mb = [miss_of(v, target) for v, k in zip(bor, keep) if k]
        fam = [f for f, k in zip(FAMILY, keep) if k]
        m, lo, hi = ratio_interval(np.log(mb) - np.log(mo), fam)
        a1.append(dict(target=100 * target, set=label, types=len(mo), borrowed=typical(mb), local=typical(mo), ratio=m, lo=lo, hi=hi,
                       local_nearer=int(sum(x > y for x, y in zip(mb, mo)))))
out["a1"] = a1


# ---------------------------------------------------------------- A2 other measures of the error of a limit
MEASURES = {
    "miss, floor of a tenth": lambda v: miss_of(v, floor=10),
    "miss, floor of a hundredth": lambda v: miss_of(v, floor=100),
    "distance in points": lambda v: 100 * float(np.mean([abs(x - AIM) for x in v])),
    "quarters within a factor of 1.5": lambda v: 100 * float(np.mean([AIM / 1.5 <= x <= 1.5 * AIM for x in v])),
    "quarters within a factor of 2": lambda v: 100 * float(np.mean([AIM / 2 <= x <= 2 * AIM for x in v])),
    "quarters above twice the target": lambda v: 100 * float(np.mean([x > 2 * AIM for x in v])),
    "quarters above the target": lambda v: 100 * float(np.mean([x > AIM for x in v])),
}
HIGHER_IS_BETTER = {"quarters within a factor of 1.5", "quarters within a factor of 2"}
a2 = []
for op, types, fam in (("first", TYPES, FAMILY), ("second", TYPES2, FAMILY2)):
    for name, f in MEASURES.items():
        b = [f(v) for v in BASE[op, "borrowed"]]
        l = [f(v) for v in BASE[op, "local"]]
        if name.startswith("miss"):
            value_b, value_l = typical(b), typical(l)
            m, lo, hi = ratio_interval(np.log(b) - np.log(l), fam)
            favors = "local" if lo > 1 else "borrowed" if hi < 1 else "neither"
        else:
            value_b, value_l = float(np.mean(b)), float(np.mean(l))
            m, lo, hi = interval(np.array(b) - np.array(l), fam)
            worse_b = "low" if name in HIGHER_IS_BETTER else "high"
            if lo > 0:
                favors = "borrowed" if worse_b == "low" else "local"
            elif hi < 0:
                favors = "local" if worse_b == "low" else "borrowed"
            else:
                favors = "neither"
        a2.append(dict(operator=op, measure=name, borrowed=value_b, local=value_l, difference=m, lo=lo, hi=hi, favors=favors))
out["a2"] = a2


# ---------------------------------------------------------------- A3 does the background explain the direction?
def ranks(v):
    v = np.asarray(v, float)
    order = np.argsort(v, kind="stable")
    r = np.empty(len(v))
    r[order] = np.arange(1, len(v) + 1)
    for x in np.unique(v):
        r[v == x] = r[v == x].mean()
    return r


def spearman(x, y):
    a, b = ranks(x), ranks(y)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman_interval(x, y, fam):
    names, u = np.unique(fam, return_inverse=True)
    members = [np.flatnonzero(u == k) for k in range(len(names))]
    i = np.random.default_rng(SEED).integers(0, len(names), (DRAWS, len(names)))
    x, y = np.asarray(x), np.asarray(y)
    b = []
    for row in i:
        j = np.concatenate([members[k] for k in row])
        b.append(spearman(x[j], y[j]))
    b = np.array(b)
    b = b[np.isfinite(b)]
    return spearman(x, y), float(np.quantile(b, .025)), float(np.quantile(b, .975))


def geometric_rate(v, target=AIM):
    return math.exp(float(np.mean([math.log(max(x, target / 20)) for x in v])))


bg = {}
for r in RULE_ROWS:
    if r["rule"] == "error-count rule" and r["type"] in FIRST_OP and int(r["quarter"]) in [x["q"] for x in FIRST_OP[r["type"]]]:
        bg.setdefault(r["type"], []).append(float(r["alarms"]) / int(r["windows"]))
assert sorted(bg) == TYPES and all(len(bg[t]) == len(FIRST_OP[t]) for t in TYPES)
a3_rows = []
x = [float(np.mean(bg[t])) for t in TYPES]
y = [geometric_rate(v) for v in BASE["first", "borrowed"]]
a3_rows += [dict(operator="first", type=t, family=f, background=100 * a, borrowed=100 * b, local=100 * geometric_rate(v)) for t, f, a, b, v in zip(TYPES, FAMILY, x, y, BASE["first", "local"])]
rho = spearman_interval(x, y, FAMILY)
x2 = []
for t in TYPES2:
    v = []
    for r in SECOND[t]:
        h, n = r["errors"]
        v.append(float(n[h > 0].sum()) / float(n.sum()))
    x2.append(float(np.mean(v)))
y2 = [geometric_rate(v) for v in BASE["second", "borrowed"]]
a3_rows += [dict(operator="second", type=t, family=f, background=100 * a, borrowed=100 * b, local=100 * geometric_rate(v)) for t, f, a, b, v in zip(TYPES2, FAMILY2, x2, y2, BASE["second", "local"])]
rho2 = spearman_interval(x2, y2, FAMILY2)
out["a3"] = {"first": dict(rho=rho[0], lo=rho[1], hi=rho[2], types=len(TYPES)), "second": dict(rho=rho2[0], lo=rho2[1], hi=rho2[2], types=len(TYPES2))}


# ---------------------------------------------------------------- A4 partial pooling
def pooled(values_own, r, m):
    """weighted limit of own windows (weight 1 each) and the lenders' windows scaled to total weight m; returns (limit, True if the lenders' unstored part could matter)"""
    total = r["others_w"].sum() + r["rest"]
    v = np.concatenate([values_own, r["others"]])
    w = np.concatenate([np.ones(len(values_own)), r["others_w"] * (m / total)])
    u, inv = np.unique(v, return_inverse=True)
    n = np.bincount(inv, w)[::-1]
    u = u[::-1]
    lim = limit(u, n, AIM, r["rest"] * (m / total))
    return lim, lim[0] < float(r["others"].min())


NUMBERS, MS, TIMES = (100, 200, 500, 1000, "all"), (100, 500, 2000), 20
a4, unsure = [], 0
for number in NUMBERS:
    keep = [k for k, t in enumerate(TYPES) if number == "all" or all(r["sets_n"].sum() >= number for r in FIRST_OP[t])]
    logs = {key: [] for key in ("local",) + MS}
    for k in keep:
        per = {key: [] for key in logs}
        for r in FIRST_OP[TYPES[k]]:
            full = np.repeat(r["sets"], r["sets_n"].astype(int))
            quarter_logs = {key: [] for key in logs}
            for draw in range(1 if number == "all" else TIMES):
                own = full if number == "all" else np.random.default_rng([20270101, r["q"], number, draw]).choice(full, number, replace=False)
                u, n = np.unique(own, return_counts=True)
                lim = limit(u[::-1], n[::-1].astype(float), AIM)
                quarter_logs["local"].append(abs(math.log(max(share(r, lim), AIM / 20) / AIM)))
                for m in MS:
                    lim, low = pooled(own, r, m)
                    unsure += int(low)
                    quarter_logs[m].append(abs(math.log(max(share(r, lim), AIM / 20) / AIM)))
            for key in logs:
                per[key].append(float(np.mean(quarter_logs[key])))
        for key in logs:
            logs[key].append(float(np.mean(per[key])))
    fam = [FAMILY[k] for k in keep]
    for m in MS:
        d = np.array(logs[m]) - np.array(logs["local"])
        value, lo, hi = ratio_interval(d, fam)
        a4.append(dict(n=number, m=m, types=len(keep), local=math.exp(np.mean(logs["local"])), blend=math.exp(np.mean(logs[m])), ratio=value, lo=lo, hi=hi,
                       reading="helps" if hi < 1 else "hurts" if lo > 1 else "no clear difference"))
out["a4"] = a4
out["a4_limits_below_the_stored_lenders"] = unsure


# ---------------------------------------------------------------- A5 exact rank (smoothed conformal) in place of ours
def conformal_share(r, values, numbers, target=AIM):
    """expected share of the given windows that get an alarm when the local limit is the smoothed conformal one"""
    sets, sets_n = r["sets"], r["sets_n"]
    n = float(sets_n.sum())
    asc = sets[::-1]
    cum_above = np.concatenate([[0.0], np.cumsum(sets_n)])          # cum_above[i]: setting windows above sets[i] (sets from high to low)
    # number of distinct setting scores strictly above z
    k = len(sets) - np.searchsorted(asc, values, side="right")
    above = cum_above[k]
    equal = np.where((k < len(sets)) & (sets[np.minimum(k, len(sets) - 1)] == values), sets_n[np.minimum(k, len(sets) - 1)], 0.0)
    p = np.clip((target * (n + 1) - above) / (equal + 1), 0, 1)
    return float((p * numbers).sum())


a5 = {}
for op, data, types, fam in (("first", FIRST_OP, TYPES, FAMILY), ("second", SECOND, TYPES2, FAMILY2)):
    shares, ours_n, found, found_ours, per_n = [], [], [], [], []
    for t in types:
        v, f_c, f_o, n_f = [], 0.0, 0.0, 0
        for r in data[t]:
            v.append(conformal_share(r, r["healthy"], r["healthy_n"]) / r["healthy_n"].sum())
            f_c += conformal_share(r, r["failures"], np.ones(len(r["failures"])))
            f_o += called(r["failures"], local(r))
            n_f += len(r["failures"])
            per_n.append(float(r["sets_n"].sum()))
        shares.append(v)
        if n_f:
            found.append(100 * f_c / n_f)
            found_ours.append(100 * f_o / n_f)
    mo = [miss_of(v) for v in BASE[op, "local"]]
    mc = [miss_of(v) for v in shares]
    value, lo, hi = ratio_interval(np.log(mc) - np.log(mo), fam)
    a5[op] = dict(ours=typical(mo), exact=typical(mc), ratio=value, lo=lo, hi=hi,
                  mean_share_ours=100 * float(np.mean([np.mean(v) for v in BASE[op, "local"]])), mean_share_exact=100 * float(np.mean([np.mean(v) for v in shares])),
                  found_ours=float(np.mean(found_ours)), found_exact=float(np.mean(found)), setting_windows_median=float(np.median(per_n)), setting_windows_min=float(min(per_n)))
out["a5"] = a5


# ---------------------------------------------------------------- A6 stability over time
def a6_group(name, choose):
    d, fam, mb_all, mo_all = [], [], [], []
    for k, t in enumerate(TYPES):
        b = [x for x, r in zip(BASE["first", "borrowed"][k], FIRST_OP[t]) if choose(t, r)]
        l = [x for x, r in zip(BASE["first", "local"][k], FIRST_OP[t]) if choose(t, r)]
        if b:
            mb_all.append(miss_of(b))
            mo_all.append(miss_of(l))
            d.append(math.log(mb_all[-1] / mo_all[-1]))
            fam.append(FAMILY[k])
    value, lo, hi = ratio_interval(d, fam)
    return dict(group=name, types=len(d), borrowed=typical(mb_all), local=typical(mo_all), ratio=value, lo=lo, hi=hi)


a6 = []
first_q = {t: {r["q"]: i + 1 for i, r in enumerate(FIRST_OP[t])} for t in TYPES}
for q in (1, 2, 3, 4):
    a6.append(a6_group(f"quarter {q} after the 50th failure", lambda t, r, q=q: r["q"] == q))
a6.append(a6_group("quarters that start before 2020", lambda t, r: r["first_day"] < "2020-01-01"))
a6.append(a6_group("quarters that start in 2020 or later", lambda t, r: r["first_day"] >= "2020-01-01"))
out["a6"] = a6


def dump(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


dump("a1_targets.csv", a1)
dump("a2_measures.csv", a2)
dump("a3_background.csv", a3_rows)
dump("a4_pooling.csv", a4)
dump("a6_time.csv", a6)
json.dump(out, open(os.path.join(OUT, "analyses.json"), "w"), indent=1, sort_keys=True)
print(json.dumps(out, indent=1))
for n in sorted(os.listdir(OUT)):
    print(hashlib.sha256(open(os.path.join(OUT, n), "rb").read()).hexdigest(), n)
