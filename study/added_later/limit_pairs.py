"""Failures found by one rule minus failures found by another, with 95 percent intervals: does either limit find more failures? Counted after the tests, from stored rows alone.
Usage, in study/: python3 -B added_later/limit_pairs.py [OUT.csv]          (without a name: results/limit_pairs.csv)
First operator, from results/rule_rows.csv (the tested types): one share of failures found for each type and rule, over all its quarters; the mean of the differences over the types; whole families drawn 4,000 times.
Second operator, from results/second_operator/result2.json: failures found of all types together; families drawn in the same way.
This program was written for the public package: it takes the computation out of a larger program that is not part of it."""
import csv
import json
import os
import sys

import numpy as np

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, P)
from newtype.evaluate import interval  # noqa: E402

LOCAL, BORROWED, COUNT, EQUAL = ("borrowed model, own limit", "alarms", "found"), ("borrowed model, borrowed limit", "alarms", "found"), ("error-count rule", "alarms", "found"), ("equal weights, own limit", "alarms", "found")
NO_TIES = ("borrowed model, own limit", "strict", "found_strict")                          # only disks above the limit


def rows(*p):
    with open(os.path.join(P, "results", *p), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def first_operator():
    rr = [r for r in rows("rule_rows.csv") if r["tested"] == "1"]

    def by_type(rule, alarms, found):
        o = {}
        for t in sorted({r["type"] for r in rr if r["rule"] == rule}):
            x = [r for r in rr if r["type"] == t and r["rule"] == rule]
            o[t] = dict(family=x[0]["family"], rate=round(float(np.mean([100 * float(r[alarms]) / int(r["windows"]) for r in x])), 6),
                        found=round(100 * sum(float(r[found]) for r in x) / sum(int(r["failures"]) for r in x), 6))
        return o
    local, borrowed, count, equal, strict = (by_type(*k) for k in (LOCAL, BORROWED, COUNT, EQUAL, NO_TIES))
    types = sorted(local)
    strict_types = [t for t in types if borrowed[t]["rate"] < .5]                          # the borrowed limit calls less than half of what was asked
    more = [t for t in types if count[t]["rate"] > strict[t]["rate"]]
    pairs = [("own limit minus borrowed limit, all types", local, borrowed, types),
             ("own limit minus borrowed limit, types where the borrowed limit is under half the target", local, borrowed, strict_types),
             ("any error count minus own limit without ties, all types", count, strict, types),
             ("any error count minus own limit without ties, types where it calls more healthy disks", count, strict, more),
             ("borrowed points minus equal weights, both with own limits, all types", local, equal, types),
             ("borrowed points minus equal weights, both with own limits, without ST4000DM000", local, equal, [t for t in types if t != "ST4000DM000"])]
    out = []
    for name, a, b, ts in pairs:
        m, lo, hi = interval([a[t]["found"] - b[t]["found"] for t in ts], [a[t]["family"] for t in ts])
        out.append(dict(operator="first", pair=name, types=len(ts), points=round(m, 6), low=round(lo, 6), high=round(hi, 6)))
    return out


def second_operator():
    types = rows("second_operator", "types2.csv")
    with open(os.path.join(P, "results", "second_operator", "result2.json"), encoding="utf-8") as f:
        R = json.load(f)["types"]
    cells = {x["type"]: [q for q in R[x["type"]]["quarters"] if "rules" in q] for x in types}
    family = np.unique([x["family"] for x in types], return_inverse=True)[1]
    k = family.max() + 1
    draw = np.random.default_rng(20261225).integers(0, k, (4000, k))
    total = lambda v: np.bincount(family, v, k)[draw].sum(1)                               # noqa: E731
    failures = np.array([sum(q["failures"] for q in cells[x["type"]]) for x in types], float)
    found = lambda rule: np.array([sum(q["rules"][rule]["found"] for q in cells[x["type"]]) for x in types], float)    # noqa: E731
    local, borrowed, count = found("its own disks, quarter before"), found("first operator, quarter before"), found("first error")
    out = []
    for name, a, b in (("own limit minus borrowed limit of the first operator", local, borrowed), ("own limit minus any error count", local, count),
                       ("borrowed limit of the first operator minus any error count", borrowed, count)):
        v = total(a - b) / total(failures)
        v = v[np.isfinite(v)]
        out.append(dict(operator="second", pair=name, types=len(types), points=round(100 * float((a - b).sum() / failures.sum()), 6),
                        low=round(100 * float(np.quantile(v, .025)), 6), high=round(100 * float(np.quantile(v, .975)), 6)))
    return out


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(P, "results", "limit_pairs.csv")
    out = first_operator() + second_operator()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"{r['operator']:6s} {r['pair']:90s} {r['types']:2d} types  {r['points']:+6.1f} [{r['low']:+.1f}, {r['high']:+.1f}]")


if __name__ == "__main__":
    main()
