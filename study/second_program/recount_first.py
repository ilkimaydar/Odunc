"""Second count of the first-day table with the reader, solver and limits of recount.py. Usage: recount_first.py FOLDER_OF_THE_PACK design.json main.json [TYPES, comma apart, or a number for every n-th type]"""
import os, sys
arg = sys.argv[4] if len(sys.argv) > 4 else "1"; sys.argv = sys.argv[:4]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import recount as R
F, X, w, G, J, day = R.F, R.X, R.w, R.G, R.J, R.day; ALL = sorted(F["type"].unique()); T = sorted(J["first"]); T = T[::int(arg)] if arg.isdigit() else arg.split(","); worst = 0; n = 0
some = pd.Series((X[:, :5] > 0).any(1)).groupby(w).any().reindex(range(len(F)), fill_value=False).to_numpy() & (F["stored"] > 0).to_numpy()
for t in T:
    d0 = day(G["begin"][t]); mine = F["type"] == t; rest = [x for x in ALL if x != t]; line = []
    for r in J["first"][t]:
        p, q = d0 + r["from"], d0 + r["to"]; g = mine & R.clean & (F["start"] >= p) & (F["start"] < q); e = mine & F["fail"] & (F["flag"] >= p) & (F["flag"] < q); assert (int(g.sum()), int(e.sum())) == (r["healthy"], r["failures"]), (t, r["from"])
        if "left out" in r: continue
        gap = [abs(some[g].mean() - r["rules"]["any count"][0]), abs(some[e].sum() - r["rules"]["any count"][1])]; lH = R.known(p, rest); lF = F["type"].isin(rest) & F["fail"] & (F["flag"] <= p) & (F["rows"] > 0); mean, sd = R.sums(lH); a, u = R.table(lF); b, h = R.table(lH); z = R.worst(R.ridge(a, u, b, h, mean, sd, 100 * u.sum()), sd)
        if "limit of all other types" in r["rules"]: c = lH & (F["start"] >= p - 120); v = r["rules"]["limit of all other types"]; gap += [abs(R.share(z[c], z[g], g=F["weight"][c].to_numpy()).mean() - v[0]), abs(R.share(z[c], z[e], g=F["weight"][c].to_numpy()).sum() - v[1])]
        if "limit of its own healthy disks so far" in r["rules"]:
            v = r["rules"]["limit of its own healthy disks so far"]; s = pd.date_range(R.dt.date.fromordinal(p), R.dt.date.fromordinal(q), freq="QS"); cut = [p] + [x.date().toordinal() for x in s if p < x.date().toordinal() < q] + [q]; fa = fo = 0
            for lo, hi in zip(cut, cut[1:]): own = R.known(lo, [t]); fa += R.share(z[own], z[g & (F["start"] >= lo) & (F["start"] < hi)]).sum(); fo += R.share(z[own], z[e & (F["flag"] >= lo) & (F["flag"] < hi)]).sum()
            gap += [abs(fa / g.sum() - v[0]), abs(fo - v[1])]
        worst = max(worst, max(gap)); n += len(gap); line.append(f"{r['from']}: {max(gap):.4f}")
    print(t, "| largest difference by first day of the interval:", ", ".join(line), flush=True)
print("types", len(T), "numbers", n, "largest difference", worst)
