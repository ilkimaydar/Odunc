"""How long does a new disk type wait for failures of its own? From the count of types (data/count.json). Usage: waiting.py COUNT.json OUT.csv"""
import csv, datetime as dt, json, sys
import numpy as np
J = json.load(open(sys.argv[1])); day = dt.date.fromisoformat; rows = []
for r in J["table"]:
    if r["there_on_the_first_day"] or min(r["filled"].values()) < .9: continue
    b = day(r["day_of_500th_disk"]); last = day(J["last_day"]); w = {k: (day(d) - b).days if d else None for k, d in r["failures"].items()}; q = lambda d: r["disks_at_the_end_of_each_quarter"].get(f"{d.year}Q{(d.month - 1) // 3 + 1}")
    rows.append({"type": r["type"], "maker": r["maker"], "day_of_500th_disk": r["day_of_500th_disk"], "in_the_main_test": r["counts"]["50"], **{f"days_to_failure_{k}": v for k, v in w.items()}, "disks_at_the_end_of_that_quarter": q(day(r["failures"]["50"])) if r["failures"]["50"] else None, "days_seen": (last - b).days, "failures_in_the_year_after": r["failures_in_the_365_days_after"]["50"]})
with open(sys.argv[2], "w", newline="") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
main = [r for r in rows if r["in_the_main_test"]]; med = lambda c, R: float(np.median([r[c] for r in R if r[c] is not None]))
print(len(rows), "types with a visible beginning;", len(main), "in the main test")
for k in ("5", "10", "20", "30", "50"): v = [r[f"days_to_failure_{k}"] for r in main]; print(f"failure {k:>2s}: median {np.median(v):.0f} days after the 500th disk, from {min(v)} to {max(v)}; before the 500th disk in {sum(x < 0 for x in v)}")
print("disks in service at the end of the quarter of the 50th failure: median", med("disks_at_the_end_of_that_quarter", main), "| of the 30 types,", sum(r["days_to_failure_50"] is None for r in rows), "have not reached 50 failures")
