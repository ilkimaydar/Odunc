"""Every number of results/numbers.json once more, from the stored rows, one line each: PASS or FAIL. Half a minute.
What is counted from scores (results/scores_tests.npz, results/scores_first_years.npz): both tests type by type, the four limits of the first two years, the age of a limit; the numbers of the second operator
come from recount_second_operator.py. What is counted from the rows of
the run (results/main.json: one share for each type, model and draw; one call for each failure): the further models, limits from fewer disks, relatives, silent failures.
This program shares no code with newtype/evaluate.py; only the way in which whole families are drawn (4,000 draws, seed 20261225) is the same, because the intervals depend on it.
Usage: python recount_from_scores.py [--quiet]      --quiet: only the summary and what differs"""
import collections
import csv
import datetime as dt
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AIM, FLOOR = 0.01, 0.0005                                                    # promised share of false alarms; a share below one twentieth of it is read as one twentieth

OPERATOR = (("plain", "error-count rule", "alarms", "found"), ("package", "borrowed model, own limit", "strict", "found_strict"), ("own", "borrowed model, own limit", "alarms", "found"), ("equal", "equal weights, own limit", "alarms", "found"),
         ("others", "borrowed model, borrowed limit", "alarms", "found"), ("family", "borrowed model, limit of the same family", "alarms", "found"), ("own_third", "borrowed model, own limit at 0.33 percent", "alarms", "found"))      # name here, name in the rows, columns: with the ties by lot, or without them

def path(*p):
    return os.path.join(HERE, *p)


def load(*p):
    with open(path(*p), encoding="utf-8") as f:
        return json.load(f)


def rows(*p):
    with open(path(*p), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def day(s):
    return dt.date.fromisoformat(s).toordinal()


def limit(value, number, share, rest=0.0):
    """value: different scores from high to low with their number (or weight), rest: the weight of all lower ones. Returns the score at the limit and the part of the ties that belongs to the share."""
    want, above = share * (float(np.sum(number, dtype=float)) + rest), 0.0
    for v, n in zip(value.tolist(), number.tolist()):
        if above + n > want:
            return v, (want - above) / n
        above += n
    return float(value[-1]), 1.0


def called(z, lim, number=None):
    """expected number of cases above the limit, ties by lot"""
    number = np.ones(len(z)) if number is None else number
    return float(number[z > lim[0]].sum() + lim[1] * number[z == lim[0]].sum())


def miss(shares):
    return math.exp(sum(abs(math.log(max(x, FLOOR) / AIM)) for x in shares) / len(shares))


def interval(d, families):
    """mean with the 95 percent interval when whole families are drawn"""
    names = sorted(set(families))
    total, count = [sum(x for x, f in zip(d, families) if f == n) for n in names], [families.count(n) for n in names]
    i = np.random.default_rng(20261225).integers(0, len(names), (4000, len(names)))
    m = np.array(total)[i].sum(1) / np.array(count)[i].sum(1)
    return sum(d) / len(d), float(np.quantile(m, .025)), float(np.quantile(m, .975)), m


def mean(v):
    v = list(v)
    return sum(v) / len(v)


def count():
    J, Z, G = load("results", "main.json"), np.load(path("results", "scores_tests.npz")), load("data", "design.json")
    R, k50, got = J["types"], f"O, {G['k']} failures", {}
    T = sorted(R)
    opened = G["open"]
    fam = {t: R[t]["family"] for t in T}
    inside = {t: R[t]["model"]["state"] != "partly seen" for t in T}         # the test year lies outside of the months on which the settings were chosen
    main = [t for t in T if inside[t]]

    # ---- first test, from the scores of the year after the 50th failure
    found, strict = {}, {}
    for t in T:
        for name, key in (("borrowed", "N"), ("own50", k50)):
            k = f"{t}/year/{name}"
            v, n, f = Z[k + "/healthy"], Z[k + "/number"], Z[k + "/failures"]
            found[t, key] = called(f, limit(v, n, AIM)) / len(f)
            strict[t, key] = called(f, limit(v, n, AIM / 10)) / len(f) if n.sum() >= 10000 else None
    row = lambda t, name: found[t, name] if (t, name) in found else R[t]["model"]["found"].get(name, [None])[0]      # noqa: E731  the further models: from the run

    def put(key, d, families=None, extra=()):
        m = interval(d, families) if families else d
        for n, v in zip(("mean", "low", "high") if "h2" not in key else ("ratio", "low", "high"), m):
            got[f"{key}.{n}"] = math.exp(v) if "h2" in key else v
        got[f"{key}.types"] = len(d)
        return m
    gain = [found[t, k50] - found[t, "N"] for t in main]
    m1 = put("h1", gain, [fam[t] for t in main])
    got.update({"h1.families": len({fam[t] for t in main}), "h1.five": sum(x >= .05 for x in gain), "h1.n": mean(found[t, "N"] for t in main), "h1.o": mean(found[t, k50] for t in main)})
    side = lambda m, bar, sign: max(float(np.mean(sign * (m - bar) <= 0)), 1 / 4000) * 2      # noqa: E731  share of the draws on the wrong side of the bar, twice

    def beside(name, types, a=k50, b="N"):
        types = [t for t in types if row(t, a) is not None and row(t, b) is not None]
        put("h1.beside." + name, [row(t, a) - row(t, b) for t in types], [fam[t] for t in types])
    makers = sorted({R[t]["maker"] for t in T})
    beside("all types, with those tested in the open months", T)
    beside("test year without a single open day", [t for t in T if R[t]["model"]["state"] == "closed"])
    for m in makers:
        beside("without " + m, [t for t in main if R[t]["maker"] != m])
    beside("types tested in the pilots", [t for t in main if t in G["seen"]])
    beside("types not tested in the pilots", [t for t in main if t not in G["seen"]])
    for w in ("family", "maker"):
        beside(f"lenders without the {w} of the type, both sides", main, f"{k50}, lenders without its {w}", f"N, lenders without its {w}")
        beside(f"N with lenders without its {w}, minus N", main, f"N, lenders without its {w}")
    for k in G["ks"]:
        beside(f"O with {k} failures minus N", main, f"O, {k} failures")
    s = [t for t in main if strict[t, "N"] is not None]
    put("h1.beside.one of 1,000", [strict[t, k50] - strict[t, "N"] for t in s], [fam[t] for t in s])

    # ---- second test and the age of a limit, from the scores of the quarters
    false, quarters, age = {}, {}, collections.defaultdict(list)
    for t in T:
        n = len(R[t]["limits"]["age"])
        own = [limit(Z[f"{t}/quarter{q}/sets"], Z[f"{t}/quarter{q}/sets_number"], AIM) for q in range(1, n + 1)]
        share = lambda q, lim: called(Z[f"{t}/quarter{q}/healthy"], lim, Z[f"{t}/quarter{q}/healthy_number"]) / Z[f"{t}/quarter{q}/healthy_number"].sum()      # noqa: B023, E731
        for q in range(1, n + 1):
            age[q].append((share(q, own[0]), share(q, own[(q - 1) // 4 * 4]), share(q, own[q - 1])))
        first = [x["first_day"] for x in R[t]["limits"]["quarters"]]
        use = [q for q in range(1, len(first) + 1) if not opened[0] <= first[q - 1] <= opened[1]]
        quarters[t] = (use, True) if len(use) >= 2 else (list(range(1, len(first) + 1)), False)
        for q in quarters[t][0]:
            k = f"{t}/quarter{q}"
            others = limit(Z[k + "/others"], Z[k + "/others_weight"], AIM, float(Z[k + "/others_rest"][0]))
            for name, lim in (("own", own[q - 1]), ("common", others)):
                false.setdefault((t, name), []).append((share(q, lim), called(Z[k + "/failures"], lim), len(Z[k + "/failures"])))
    two = [t for t in T if quarters[t][1]]
    m = {(t, n): miss([x[0] for x in v]) for (t, n), v in false.items()}
    ratio = {t: math.log(m[t, "common"] / m[t, "own"]) for t in T}
    typical = lambda v: math.exp(mean(map(math.log, v)))                     # noqa: E731
    m2 = put("h2", [ratio[t] for t in two], [fam[t] for t in two])
    same = lambda t: miss([R[t]["limits"]["quarters"][q - 1]["same_quarter"] for q in quarters[t][0]])      # noqa: E731
    got.update({"h2.nearer": sum(ratio[t] > 0 for t in two), "h2.common": typical(m[t, "common"] for t in two), "h2.own": typical(m[t, "own"] for t in two), "h2.same": typical(map(same, two))})
    put("h2.all_types", [ratio[t] for t in T], [fam[t] for t in T])
    for x in makers:
        put("h2.without " + x, [ratio[t] for t in two if R[t]["maker"] != x], [fam[t] for t in two if R[t]["maker"] != x])
    p1, p2 = side(m1[3], .03, -1), side(m2[3], 0, 1)                          # Holm: the smaller one twice, the larger one at least as large
    first, second = min(p1, p2) * 2, max(min(p1, p2) * 2, max(p1, p2))
    got.update({"h1.p_holm": first if p1 <= p2 else second, "h2.p_holm": first if p2 < p1 else second})
    got.update({"h1.verdict": "held" if got["h1.p_holm"] <= .05 and m1[2] < .03 else "open", "h2.verdict": "held" if got["h2.p_holm"] <= .05 and m2[1] > 0 else "open"})
    for q, v in sorted(age.items()):
        got[f"age.{q}.types"] = len(v)
        for i, n in enumerate(("once", "yearly", "quarterly")):
            got[f"age.{q}.{n}"] = mean(x[i] for x in v)

    # ---- where a limit comes from
    def of(t, name):
        return [x[name][0] for x in (R[t]["limits"]["quarters"][q - 1] for q in quarters[t][0]) if name in x]
    lines = {"all other types": {t: m[t, "common"] for t in two}, "its own, quarter before": {t: m[t, "own"] for t in two}, "its own, same quarter": {t: same(t) for t in two}}
    for w in ("maker", "family"):
        lines["other types of the same " + w] = {t: miss(of(t, "same " + w)) for t in two if len(of(t, "same " + w)) >= 2}
    for n, v in lines.items():
        got[f"limit.{n}.types"], got[f"limit.{n}.miss"] = len(v), typical(v.values())
    draws = {t: [R[t]["limits"]["quarters"][q - 1]["by_number"] for q in quarters[t][0]] for t in two}
    full = [t for t in two if all("2000" in d for d in draws[t])]
    for n in ("100", "200", "500", "1000", "2000"):
        far = [[[abs(math.log(max(x, FLOOR) / AIM)) for x in d[n]] for d in draws[t]] for t in full]
        got[f"limit.its own, quarter before.{n}.types"], got[f"limit.its own, quarter before.{n}.miss"] = len(full), math.exp(mean(mean(map(mean, v)) for v in far))
        got[f"limit.its own, quarter before.{n}.within_1.5"] = mean(mean(x <= math.log(1.5) for x in d) for v in far for d in v)

    # ---- all models, from the shares of the run
    for name in R[T[0]]["model"]["found"]:
        if "lenders without" in name:
            continue
        a, _, b = name.rpartition(", ")
        key, k = (a, int(b.split()[0])) if b.endswith("failures") else (name, 0)
        y = [t for t in main if row(t, name) is not None]
        x = interval([row(t, name) - row(t, "N") for t in y], [fam[t] for t in y])
        got.update({f"method.{key}.{k}.found": mean(row(t, name) for t in y), **{f"method.{key}.{k}.{n}": v for n, v in zip(("minus_N", "low", "high"), x)}})
    F = lambda t, n: row(t, n)                                               # noqa: E731
    got.update({"range_of_the_difference.low": min(gain), "range_of_the_difference.high": max(gain)})
    low = [t for t in main if found[t, "N"] < 1 / 3]
    got.update({"types_with_less_than_a_third_found": low, "types_with_less_than_a_third_found.gain": mean(found[t, k50] - found[t, "N"] for t in low)})
    e = {t: F(t, "N: equal weights") - F(t, "N") for t in main}
    got.update({"equal_weights_minus_N.without_ST4000DM000": mean(v for t, v in e.items() if t != "ST4000DM000"), "equal_weights_minus_N.ST4000DM000": e["ST4000DM000"], "same_trees.O_minus_borrowed_trees": mean(F(t, k50) - F(t, "N: trees 15 150 1 1") for t in main)})
    g = {t: F(t, k50 + ", lenders without its maker") - F(t, "N, lenders without its maker") for t in main}
    for name, test in (("Seagate", True), ("other", False)):
        v = [x for t, x in g.items() if (R[t]["maker"] == "Seagate") == test]
        got.update({f"lenders_of_other_makers.{name}_types.O_minus_N": mean(v), f"lenders_of_other_makers.{name}_types.gain_of_four_points_or_more": sum(x >= .04 for x in v)})
    for n in ("common", "own"):
        v = {t: mean(x[0] for x in false[t, n]) for t in main}
        got.update({f"false_{n}.min": min(v.values()), f"false_{n}.max": max(v.values()), f"false_{n}.mean": mean(v.values()), f"found_{n}.mean": mean(sum(x[1] for x in false[t, n]) / sum(x[2] for x in false[t, n]) for t in main)})
    got["failures_tested"] = sum(len(Z[f"{t}/year/borrowed/failures"]) for t in main)
    got["healthy_fortnights_tested"] = int(sum(Z[f"{t}/year/borrowed/number"].sum() for t in main))
    fleet = {t: R[t]["model"]["healthy_fortnights_of_the_fleet"] for t in T}
    each = lambda ts, f, s: float(np.median([fleet[t] * s / (len(Z[f"{t}/year/borrowed/failures"]) * f(t)) for t in ts if f(t)]))      # noqa: E731
    got.update({"false_calls_for_each_right_one.median": each(T, lambda t: found[t, "N"], AIM), "false_calls_for_each_right_one.median_20_types": each(main, lambda t: found[t, "N"], AIM), "false_calls_for_each_right_one.one_per_1000.median": each(main, lambda t: strict[t, "N"], AIM / 10)})
    for name, want in (("silent", 1), ("full", 0)):                          # failures with a day without a report, and the others
        v = [c for t in T for c, x in zip(R[t]["model"]["calls_n"], R[t]["model"]["silent_failures"]) if x == want]
        got.update({f"failures.{name}.failures": len(v), f"failures.{name}.found": sum(v) / len(v)})

    # ---- the first two years, from the scores
    Y, note = np.load(path("results", "scores_first_years.npz")), load("results", "scores_first_years.json")
    RULES = ("any count", "limit of all other types", "limit of other types in their first year", "limit of its own healthy disks so far")
    out = {}
    for t, periods in note.items():
        for p in periods:
            if p.get("left out"):
                continue
            k, parts = f"{t}/{p['from']}", p["parts"]
            n, f = sum(x["healthy"] for x in parts), sum(len(Y[f"{k}/{i}/days"]) for i in range(len(parts)))
            z = [(Y[f"{k}/{i}/healthy"], Y[f"{k}/{i}/healthy_number"], Y[f"{k}/{i}/failures"]) for i in range(len(parts))]
            out[t, p["from"], RULES[0]] = sum(x["healthy with an error count"] for x in parts) / n, sum(int(Y[f"{k}/{i}/any"].sum()) for i in range(len(parts))), f
            for rule, name in ((RULES[1], "others"), (RULES[2], "young")):
                if f"{k}/{name}" in Y:
                    lim = limit(Y[f"{k}/{name}"], Y[f"{k}/{name}_weight"], AIM, float(Y[f"{k}/{name}_rest"][0]))
                    out[t, p["from"], rule] = sum(called(h, lim, m_) for h, m_, _ in z) / n, sum(called(e_, lim) for _, _, e_ in z), f
            if p["from"] >= 30 and all(f"{k}/{i}/own" in Y for i in range(len(parts))):
                lims = [limit(Y[f"{k}/{i}/own"], Y[f"{k}/{i}/own_number"], AIM) for i in range(len(parts))]
                out[t, p["from"], RULES[3]] = sum(called(h, lim, m_) for (h, m_, _), lim in zip(z, lims)) / n, sum(called(e_, lim) for (_, _, e_), lim in zip(z, lims)), f
    for a in (1, 30, 90, 180, 365):
        there = {r: {t for t, b, q in out if b == a and q == r} for r in RULES}
        shared = set.intersection(*(v for v in there.values() if v))
        for which in ("every type", "same types"):
            for r in RULES:
                v = [out[t, a, r] for t in sorted(there[r] if which == "every type" else there[r] & shared)]
                if v:
                    s = [x[0] for x in v]
                    got.update({f"first_days.{a}.{which}.{r}.{n}": x for n, x in (("types", len(v)), ("failures", sum(x[2] for x in v)), ("found", sum(x[1] for x in v) / sum(x[2] for x in v)), ("false_calls_mean", mean(s)), ("false_calls_median", float(np.median(s))), ("miss", miss(s)))})

    # ---- the record, waiting, and what was added after the run
    note, C = load("results", "note.json"), load("data", "count.json")
    got.update({"record." + k: note[k] for k in ("days", "fortnights", "failing", "stored_rows", "all_zero", "first_day", "last_day")})
    got.update({"record.archives": len(note["archives"]), "record.bytes": sum(a[1] for a in note["archives"]), "record.rows": C["rows"], "types.visible_beginning": len(G["first"]), "types.main": len(G["types"]), "families.main": len({fam[t] for t in T})})
    began = {r["type"]: r for r in C["table"]}
    for k in ("5", "10", "20", "50"):
        v = [day(began[t]["failures"][k]) - day(began[t]["day_of_500th_disk"]) for t in T]
        got.update({f"waiting.days_to_failure_{k}.median": float(np.median(v)), f"waiting.days_to_failure_{k}.min": min(v), f"waiting.days_to_failure_{k}.max": max(v)})
    w = [r for r in rows("results", "cost_of_waiting.csv") if int(r["failures_in_the_table_until_then"]) >= 10]
    n = sum(int(r["failures_in_the_table_until_then"]) for r in w)
    got.update({"waiting.failures_until_the_50th": n, "waiting.called_of_them": sum(float(r["called"]) for r in w) / n, "waiting.types": len(w)})
    for r in rows("results", "case_rules.csv"):
        got.update({f"case.{r['rule']}.found": float(r["found"]) / float(r["failures"]), f"case.{r['rule']}.false_calls": float(r["called_healthy"]) / float(r["healthy"])})
    s = [r for r in rows("results", "simplest_rule.csv") if r["closed"] == "True"]
    got.update({f"simplest_rule.{k}": mean(float(r[k]) for r in s) for k in ("equal_found", "borrowed_found", "equal_false_calls", "borrowed_false_calls")})
    # ---- what each rule gives an operator (rule_rows.csv: one row for each type, rule and quarter; two_years.csv: one for each type, stretch of days and rule)
    R = [r for r in rows("results", "rule_rows.csv") if r["tested"] == "1"]
    for name, rule, al, fo in OPERATOR:
        by = {}
        for r in R:
            if r["rule"] == rule:
                by.setdefault(r["type"], []).append(r)
        rate = {t: 100 * mean(float(q[al]) / int(q["windows"]) for q in v) for t, v in by.items()}
        fleet = {t: sum(float(q[al]) / int(q["windows"]) * float(q["fleet"]) for q in v) for t, v in by.items()}
        hits, all_ = ({t: sum(float(q[k]) for q in v) for t, v in by.items()} for k in (fo, "failures"))
        got.update({f"rule.{name}.{k}": x for k, x in (("types", len(by)), ("found", mean(100 * hits[t] / all_[t] for t in by)), ("middle", float(np.median(list(rate.values())))), ("low", min(rate.values())), ("high", max(rate.values())), ("false_for_each_right_one", float(np.median([fleet[t] / hits[t] for t in by]))),
                                                       ("types_below_half", sum(x < .5 for x in rate.values())), ("types_near", sum(.5 <= x <= 2 for x in rate.values())), ("types_above_twice", sum(x > 2 for x in rate.values())))})
        got[f"fleet.{name}.found"], got[f"fleet.{name}.false"] = 100 * sum(hits.values()) / sum(all_.values()), 100 * sum(fleet.values()) / sum(float(q["fleet"]) for v in by.values() for q in v)
    Y = rows("results", "two_years.csv")
    for name, rule in (("plain", "error-count rule"), ("package", "procedure")):
        by = {}
        for r in Y:
            if r["rule"] == rule:
                by.setdefault(r["type"], []).append(r)
        rate = [100 * sum(float(q["alarms"]) for q in v) / sum(int(q["windows"]) for q in v) for v in by.values()]
        n = sum(int(q["failures"]) for v in by.values() for q in v)
        got.update({f"two_years.{name}.{k}": x for k, x in (("types", len(by)), ("failures", n), ("found", 100 * sum(float(q["found"]) for v in by.values() for q in v) / n), ("highest", max(rate)), ("types_above_twice", sum(x > 2 for x in rate)))})
    # the plainest rule and the scores at the same number of false alarms: in every type and quarter the score gets the limit at which it calls as many healthy windows as the rule
    found = {}
    for r in R:
        if r["rule"] == "error-count rule":
            k, rate = f"{r['type']}/quarter{r['quarter']}", float(r["alarms"]) / int(r["windows"])
            f = Z[k + "/failures"]
            found.setdefault(r["type"], []).append((called(f, limit(Z[k + "/healthy"], Z[k + "/healthy_number"], rate)) if rate else 0.0, float(r["found"]), len(f), 100 * rate))
    share = lambda i: mean(100 * sum(x[i] for x in v) / sum(x[2] for x in v) for v in found.values())      # noqa: E731
    got.update({"equal_rate.types": len(found), "equal_rate.borrowed": share(0), "equal_rate.plain": share(1), "equal_rate.middle": float(np.median([mean(x[3] for x in v) for v in found.values()])), "equal_rate.equal": mean(float(r["equal_weights"]) for r in rows("results", "equal_rate.csv"))})
    # the limits at a target of 0.1 percent, from the shares of every type and quarter that added_later/strict_limit.py has written (added_later/strict_recount.py counts these shares again from the packed windows)
    strict = {}
    for r in rows("results", "strict_rows.csv"):
        if r["strict_type"] == "1":
            strict.setdefault(r["type"], []).append((float(r["borrowed"]), float(r["local"])))
    off = [math.exp(mean(mean(abs(math.log(max(x[i], AIM / 200) / (AIM / 10))) for x in v) for v in strict.values())) for i in (0, 1)]
    got.update({"strict.types": len(strict), "strict.borrowed": off[0], "strict.own": off[1]})
    d = [r for r in rows("results", "days_of_warning.csv") if r["type"] in main]
    got.update({f"days_of_warning.{k}": mean(float(r[k]) for r in d) for k in ("called_two_days_before_or_more", "called_seven_days_before_or_more")})
    got["days_of_warning.median_of_the_medians"] = float(np.median([float(r["median_days_before_the_flag"]) for r in d]))
    return got


def same(a, b):
    if isinstance(b, list) and b and all(isinstance(x, (int, float)) for x in b):
        return isinstance(a, list) and len(a) == len(b) and all(abs(x - y) <= .00501 for x, y in zip(a, b))      # two decimals are kept in a list
    if isinstance(b, (int, float)) and not isinstance(b, bool) and isinstance(a, (int, float)):
        return abs(a - b) <= 0.5000001e-4 + 1e-6 * abs(b)                    # numbers.json keeps four decimals
    return a == b


def main():
    from recount_second_operator import second
    got, quiet, bad, n = {**count(), **second()}, "--quiet" in sys.argv, [], 0
    for x in load("results", "numbers.json"):
        good = x["key"] in got and same(got[x["key"]], x["value"])
        n += 1
        if not good:
            bad.append(x["key"])
        if not quiet or not good:
            print("PASS" if good else "FAIL", x["key"], x["value"] if good else f"stored {x['value']}, counted here {got.get(x['key'], 'nothing')}")
    print(f"{n - len(bad)} of {n} numbers agree" + (": FAIL " + ", ".join(bad[:8]) if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
