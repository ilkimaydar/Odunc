"""The simplest rule: add up the twelve columns, each divided by its spread among healthy disks of other types, and set the limit every quarter on the type's own healthy disks. Not in the design; it answers "is a learned model needed at all?".
Same four quarters as H2. Usage: simplest_rule.py FOLDER_OF_THE_PACK design.json main.json OUT.csv"""
import csv, os, sys
out = sys.argv[4]; sys.argv = sys.argv[:4]; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "second_program"))
import numpy as np, pandas as pd
import recount as R
F, G, J, day = R.F, R.G, R.J, R.day; ALL = sorted(F["type"].unique()); a, b = map(day, G["open"]); rows = []
for t in sorted(G["types"]):
    d = day(G["types"][t]["day"]); mine = F["type"] == t; rest = [x for x in ALL if x != t]; _, sd = R.sums(R.known(d, rest)); z = R.worst(np.ones(12), sd); Q = J["types"][t]["limits"]["quarters"]; use = [q for q in Q if not a <= day(q["first_day"]) <= b]; use = use if len(use) >= 2 else Q; s = {"equal": [0.0, []], "borrowed": [0.0, []]}; n = 0
    for q in use:
        hi = day(q["first_day"]); p = pd.Period(R.dt.date.fromordinal(hi), "Q"); lo, nx = (p - 1).start_time.date().toordinal(), (p + 1).start_time.date().toordinal(); own = R.known(hi, [t]) & (F["start"] >= lo); g = mine & R.clean & (F["start"] >= hi) & (F["start"] < nx); e = mine & F["fail"] & (F["flag"] >= hi) & (F["flag"] < nx)
        assert (int(g.sum()), int(e.sum())) == (q["healthy"], q["failures"]); n += int(e.sum()); s["equal"][0] += R.share(z[own], z[e]).sum(); s["equal"][1].append(R.share(z[own], z[g]).mean()); s["borrowed"][0] += q["own"][1]; s["borrowed"][1].append(q["own"][0])
    miss = lambda v: float(np.exp(np.mean(np.abs(np.log(np.maximum(v, .0005) / .01))))); rows.append({"type": t, "family": J["types"][t]["family"], "closed": len([q for q in Q if not a <= day(q["first_day"]) <= b]) >= 2, "failures": n, **{f"{k}_{x}": y for k, v in s.items() for x, y in (("found", v[0] / max(n, 1)), ("false_calls", float(np.mean(v[1]))), ("miss", miss(v[1])))}})
with open(out, "w", newline="") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
T = pd.DataFrame(rows); T = T[T["closed"]] if T["closed"].any() else T; print(len(T), "types | found: equal weights", round(T["equal_found"].mean(), 3), "borrowed model", round(T["borrowed_found"].mean(), 3), "| false calls per 100:", round(100 * T["equal_false_calls"].mean(), 2), round(100 * T["borrowed_false_calls"].mean(), 2), "| typical miss:", round(float(np.exp(np.log(T["equal_miss"]).mean())), 2), round(float(np.exp(np.log(T["borrowed_miss"]).mean())), 2))
