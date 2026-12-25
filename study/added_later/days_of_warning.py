"""How many days before the flag does the borrowed model N call a disk for the first time (within the 14 days that a fortnight holds)? Not in the design; a description for the reader. Built on the second count (recount.py, chosen.py).
Usage: days_of_warning.py FOLDER_OF_THE_PACK design.json main.json OUT.csv"""
import csv, os, sys
out = sys.argv[4]; sys.argv = sys.argv[:4]; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "second_program"))
import numpy as np, pandas as pd
import recount as R
from chosen import settings
F, X, w, G, day = R.F, R.X, R.w, R.G, R.day; N, _ = settings(R); ALL = sorted(F["type"].unique()); pos = np.load(R.P + "/pos.npy").astype(int); rows = []
keep = {}
real = R.worst
def spy(b, sd): keep["w"] = b / sd; return real(b, sd)
R.worst = spy
for t in sorted(G["types"]):
    d = day(G["types"][t]["day"]); mine = F["type"] == t; rest = [x for x in ALL if x != t]; mean, sd = R.sums(R.known(d, rest)); z = N(t, mean, sd, F["type"].isin(rest) & F["fail"] & (F["flag"] <= d) & (F["rows"] > 0), R.known(d, rest)); yF = mine & F["fail"] & (F["flag"] > d) & (F["flag"] <= d + 365); yH = mine & R.clean & (F["start"] > d) & (F["end"] <= d + 365)
    v = pd.Series(z[yH]).value_counts().sort_index(ascending=False); need = .01 * v.sum(); up = v.cumsum(); level = v.index[min(int((up <= need + 1e-9).sum()), len(v) - 1)]; s = np.round(X @ keep["w"], 8); m = yF.to_numpy()[w] & (s > level); first = pd.Series(pos[m]).groupby(w[m]).min(); lead = 14 - first
    rows.append({"type": t, "failures": int(yF.sum()), "called": len(lead), "median_days_before_the_flag": float(lead.median()) if len(lead) else float("nan"), "called_two_days_before_or_more": float((lead >= 2).sum() / yF.sum()), "called_seven_days_before_or_more": float((lead >= 7).sum() / yF.sum())}); print(rows[-1], flush=True)
with open(out, "w", newline="") as f: q = csv.DictWriter(f, list(rows[0])); q.writeheader(); q.writerows(rows)
T = pd.DataFrame(rows); print("types", len(T), "| called:", round((T["called"] / T["failures"]).mean(), 3), "| two days before or more:", round(T["called_two_days_before_or_more"].mean(), 3), "| seven or more:", round(T["called_seven_days_before_or_more"].mean(), 3), "| median days, median over types:", T["median_days_before_the_flag"].median())
