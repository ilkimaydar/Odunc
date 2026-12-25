"""Writes the tables of results_odunc/tables (CSV) from the stored rows; nothing is typed by hand. The last one counts the rule of the package itself on the stored scores.
Usage: python tables_from_results.py FOLDER"""
import csv
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from odunc import limit                                                      # noqa: E402


def rows(name):
    with open(os.path.join(HERE, "results", *name.split("/")), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def put(folder, name, head, out):
    with open(os.path.join(folder, name + ".csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        w.writerows(out)


def number(x, digits):
    return "" if x in ("", None, "None") else round(float(x), digits)


def terabytes(t):
    """capacity in TB as written in the model number"""
    m = re.match(r"ST(\d+)000|HMS5C40(\d)0|(?:HUH|WUH)72\d\d(\d\d)|MG\d\dACA(\d\d)", t)
    n = int(next(x for x in m.groups() if x))
    return 8 if n == 80 else n


def main(folder):
    os.makedirs(folder, exist_ok=True)
    T = {r["type"]: r for r in rows("tables/types.csv")}
    wait = {r["type"]: r for r in rows("waiting.csv")}
    main20 = [t for t in T if T[t]["state"] != "partly seen"]
    span = lambda k: [round(100 * f(float(T[t][k]) for t in main20), 2) for f in (min, max)]      # noqa: E731
    say = {"all other types": "all other disk types", "other types of the same maker": "other types of the same maker", "other types of the same family": "other types of the same series and capacity",
           "its own, quarter before": "its own healthy disks, the quarter before", "its own, same quarter": "its own healthy disks of the same quarter (nobody has it in advance)"}
    put(folder, "limits", ["limit", "disks", "types", "miss", "low", "high"], [[say[r["limit_from"]], r["own_disks"] or "all", int(r["types"]), number(r["miss"], 2), *(span("false_common") if r["limit_from"] == "all other types" else span("false_own") if (r["limit_from"], r["own_disks"]) == ("its own, quarter before", "") else ["", ""])] for r in rows("tables/limits.csv")])
    who = {"N": ("ridge regression (lent by the package)", "other types"), "O": ("boosted trees", "other types and its own"), "N: trees 15 150 1 1": ("boosted trees", "other types"), "N: equal weights": ("equal weights", "nobody"), "counters above zero": ("number of counters above zero", "nobody"),
           "transfer by weights": ("TrAdaBoost", "other types and its own"), "O: own ridge to zero 100": ("ridge regression", "its own"), "O: own ridge to equal 10": ("ridge regression drawn to equal weights", "its own"), "O: own ridge to borrowed 10": ("ridge regression drawn to the borrowed weights", "its own"),
           "O: own trees 15 150 1 20": ("boosted trees", "its own"), "O: both ridge to zero 0.01 all": ("ridge regression", "other types and its own")}
    put(folder, "scores", ["score", "learned", "own_failures", "found", "more", "low", "high"], [[*who[r["method"]], int(r["failures"]), number(100 * float(r["found"]), 1), *(["", "", ""] if r["method"] == "N" else [number(100 * float(r[k]), 1) for k in ("minus_N", "low", "high")])] for r in sorted(rows("tables/rivals.csv"), key=lambda r: (-float(r["found"]), r["method"]))])
    put(folder, "types", ["type", "maker", "tb", "since", "wait", "failures", "borrowed", "own50", "false_others", "false_own", "counted"], [[t, r["maker"], terabytes(t), r["begin"], int(wait[t]["days_to_failure_50"]), int(r["failures"]), number(100 * float(r["N"]), 0), number(100 * float(r["O"]), 0), number(100 * float(r["false_common"]), 2), number(100 * float(r["false_own"]), 2), "yes" if t in main20 else "beside"] for t, r in sorted(T.items(), key=lambda x: x[1]["begin"])])
    rule = {"any count": "any error count, no limit", "limit of all other types": "borrowed scores, limit of all other types", "limit of other types in their first year": "borrowed scores, limit of other types in their first year", "limit of its own healthy disks so far": "borrowed scores, limit of its own healthy disks"}
    until = {"1": "1 to 30", "30": "30 to 90", "90": "90 to 180", "180": "180 to 365", "365": "365 to 730"}
    put(folder, "first_two_years", ["days", "rule", "types", "failures", "found", "false", "miss"], [[until[r["day"]], rule[r["rule"]], int(r["types"]), int(r["failures"]), number(100 * float(r["found"]), 0), number(100 * float(r["false_calls_mean"]), 2), number(r["miss"], 1)] for r in rows("tables/first_days.csv") if r["set"] == "every type" and int(r["types"]) >= 3])
    put(folder, "age", ["quarter", "types", "once", "yearly", "quarterly"], [[int(r["quarter"]), int(r["types"]), *(number(100 * float(r[k]), 2) for k in ("once", "yearly", "quarterly"))] for r in rows("tables/age_of_a_limit.csv")])
    name = {"5": "reallocated sectors (5)", "187": "uncorrectable errors (187)", "188": "command timeouts (188)", "197": "pending sectors (197)", "198": "sectors that cannot be read (198)", "199": "transfer errors (199)"}
    S = rows("signs.csv")
    out = []
    for c, n in name.items():
        for w, k in (("before_a_failure", "in the two weeks before a failure"), ("healthy", "in two healthy weeks")):
            v = sorted(100 * float(r[w]) for r in S if r["counter"] == c and r[w] != "")
            out.append([n, k, len(v), number(v[0], 2), number(float(np.median(v)), 2), number(v[-1], 2)])
    put(folder, "signs", ["counter", "when", "types", "low", "median", "high"], out)
    # the rule of the package: only disks above the limit are called, none of those that stand exactly at it
    Z = np.load(os.path.join(HERE, "results", "scores_tests.npz"))
    with open(os.path.join(HERE, "results", "main.json"), encoding="utf-8") as f:
        J = json.load(f)
    lo, hi = J["design"]["open"]
    out = []
    for t in sorted(T, key=lambda t: T[t]["begin"]):
        q4 = J["types"][t]["limits"]["quarters"]
        use = [i for i, q in enumerate(q4) if not lo <= q["first_day"] <= hi]
        use = use if len(use) >= 2 else range(len(q4))
        false, found, n = [], 0, 0
        for i in use:
            k = f"{t}/quarter{i + 1}"
            v, _ = limit(Z[k + "/sets"], 0.01, Z[k + "/sets_number"])
            h, m, f = Z[k + "/healthy"], Z[k + "/healthy_number"], Z[k + "/failures"]
            false.append(m[h > v].sum() / m.sum())
            found, n = found + int((f > v).sum()), n + len(f)
        out.append([t, len(false), n, found, round(100 * found / n, 1), round(100 * float(np.mean(false)), 2), "yes" if t in main20 else "beside"])
    mean = lambda i: round(float(np.mean([r[i] for r in out if r[-1] == "yes"])), 2)      # noqa: E731
    put(folder, "package_rule", ["type", "quarters", "failures", "called", "found", "false", "counted"], [*out, ["mean of the twenty types", "", sum(r[2] for r in out if r[-1] == "yes"), sum(r[3] for r in out if r[-1] == "yes"), round(mean(4), 1), mean(5), ""]])


def rules(folder):
    """what each rule gives an operator, from the rows of each type, rule and quarter"""
    from recount_from_scores import OPERATOR, count
    say = {"plain": "any error count is an alarm", "package": "own limit: the rule of this package", "own": "own limit, ties by lot", "equal": "own limit, equal weights in place of the score", "others": "limit of all other disk types", "family": "limit of other types of the same series and capacity", "own_third": "own limit, a third of a false alarm accepted"}
    N = count()
    put(folder, "rules", ["rule", "types", "found", "middle", "low", "high", "below", "near", "above", "each", "fleet_found", "fleet_false"], [[say[k], N[f"rule.{k}.types"], *(number(N[f"rule.{k}.{x}"], 4) for x in ("found", "middle", "low", "high")), *(N[f"rule.{k}.types_{x}"] for x in ("below_half", "near", "above_twice")), number(N[f"rule.{k}.false_for_each_right_one"], 4), number(N[f"fleet.{k}.found"], 4), number(N[f"fleet.{k}.false"], 4)] for k, *_ in OPERATOR])


def second(folder):
    """the second operator: rules, scores and disk types, from the stored scores"""
    from recount_from_scores import load
    from recount_second_operator import BORROWED, FIRST, OTHER, OWN, PARTS, WHOLE, Operator, second, table_line
    S, C, N = Operator(), load("results", "second_operator", "count.json"), second()
    old, new = "learned from the first operator up to February 2017", "the points of this package"
    L = [("any error count is an alarm", "none", "first error", False), ("limit of the first operator", new, WHOLE + ", his limit", False), ("own limit: the rule of this package", new, WHOLE + ", its own disks", True), ("own limit, ties by lot", new, WHOLE + ", its own disks", False), ("own limit, ties by lot", "equal weights", "equal weights, its own disks", False),
         ("limit of the first operator", old, FIRST, False), ("limit of its other disk types", old, OTHER, False), ("own limit, ties by lot", old, OWN, False)]
    put(folder, "second_rules", ["rule", "score", "found", "middle", "low", "high", "below", "near", "above", "miss", "each"], [[r, w, *(number(x[k], 4) for k in ("found", "median", "low", "high")), *(x[k] for k in ("below_half", "near", "above_twice")), number(x["miss"], 4), number(x["false_for_each_right"], 4)] for r, w, rule, sure in L for x in [table_line(S, C, rule, sure)]])
    say = {BORROWED: ("ridge regression", "the first operator, up to February 2017"), "first operator before March 2017, trees": ("boosted trees", "the first operator, up to February 2017"), "first operator, whole record, ridge regression": ("ridge regression: the points of this package", "the first operator, up to September 2026"), "both operators, trees (O)": ("boosted trees", "both operators"),
           "both operators, ridge regression": ("ridge regression", "both operators"), "both operators, transfer by weights": ("TrAdaBoost", "both operators"), "second operator only, ridge regression": ("ridge regression", "the second operator alone"), "second operator only, trees": ("boosted trees", "the second operator alone"), "equal weights": ("equal weights", "nobody"), "number of the five counters above zero": ("number of counters above zero", "nobody")}
    both, late = list(PARTS)[:2]
    cell = lambda p, m, k: number(N.get(f"second.model.{p}.{m}.{k}", ""), 1)      # noqa: E731
    put(folder, "second_scores", ["score", "learned", "found", "more", "low", "high", "found_late", "more_late", "low_late", "high_late"], [[*say[m], *(cell(p, m, k) if k == "found" or m != BORROWED else "" for p in (both, late) for k in ("found", "minus_N", "low", "high"))] for m in sorted(say, key=lambda m: -N[f"second.model.{both}.{m}.found"])])
    rate, hit = (lambda t, r, i=0: round(100 * float(np.mean([x[i] for x in S.T[t][r]])), 2)), (lambda t, r, i=2: round(sum(x[i] for x in S.T[t][r]), 1))
    put(folder, "second_types", ["type", "quarters", "failures", "false_any", "false_first", "false_own", "found_any", "found_first", "found_own"], [[t, len(S.T[t]["quarters"]), sum(x[4] for x in S.T[t][OWN]), rate(t, "first error"), rate(t, WHOLE + ", his limit"), rate(t, WHOLE + ", its own disks", 1), hit(t, "first error"), hit(t, WHOLE + ", his limit"), hit(t, WHOLE + ", its own disks", 3)] for t in S.T])


if __name__ == "__main__":
    main(sys.argv[1])
    rules(sys.argv[1])
    second(sys.argv[1])
