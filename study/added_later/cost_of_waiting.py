"""What does it cost to wait for the 50th failure of a type? The failures before it that a rule without own failures would have called, from the first-day table of the sealed run.
The rule: the order of the disks from other types; the limit from other types in the first 30 days (from their first year where that is known), then from the type's own healthy disks. Usage: cost_of_waiting.py main.json OUT.csv"""
import csv, datetime as dt, json, sys
import numpy as np
J = json.load(open(sys.argv[1])); G, day, rows = J["design"], dt.date.fromisoformat, []
ORDER = ("limit of its own healthy disks so far", "limit of other types in their first year", "limit of all other types")
for t, v in sorted(G["types"].items()):
    wait = (day(v["day"]) - day(v["begin"])).days; n = called = early = 0; false = healthy = 0.0
    for r in J["first"][t]:
        rule = next((x for x in ORDER if x in r["rules"]), None)
        if rule is None: early += sum(d <= wait for d in r["days_of_failures"]); continue
        c = [x for d, x in zip(r["days_of_failures"], r["calls"][rule]) if d <= wait]; n += len(c); called += sum(c)
        if r["from"] < wait: false += r["rules"][rule][0] * r["healthy"]; healthy += r["healthy"]
    rows.append({"type": t, "days_until_the_50th_failure": wait, "failures_in_the_table_until_then": n, "called": round(called, 1), "failures_without_any_rule": early, "false_calls_per_100_healthy": round(100 * false / healthy, 2) if healthy else ""})
with open(sys.argv[2], "w", newline="") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
u = [r for r in rows if r["failures_in_the_table_until_then"] >= 10]; s, n = sum(r["called"] for r in u), sum(r["failures_in_the_table_until_then"] for r in u); print(f"{len(u)} types, {n} failures until the 50th (or day 730): {s:.0f} called = {s / max(1, n):.3f}; mean over types {np.mean([r['called'] / r['failures_in_the_table_until_then'] for r in u]):.3f}; false calls, median over types {np.median([r['false_calls_per_100_healthy'] for r in u if r['false_calls_per_100_healthy'] != '']):.2f} per 100")
