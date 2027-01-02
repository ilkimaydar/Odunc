"""count_falls.py FOLDER_OF_THE_PACK: in how many healthy windows does an error counter fall from one stored day to the next? Reads the packed windows of the main run (the folder that newtype/pack.py writes; they are not in this repository)
and writes results/falls.csv. The counters are taken as the model sees them (whole steps of their logarithm). Asked after the run, for one sentence on why a limit grows old."""
import csv, os, sys
import numpy as np
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
from newtype.pack import read  # noqa: E402
S = read(sys.argv[1]); w = np.repeat(np.arange(len(S.stored)), S.stored); ok = (S.fail == 0)[w]; same = np.r_[False, w[1:] == w[:-1]]; out = []
last = np.r_[w[1:] != w[:-1], True]                  # the last stored day of a window
gap = np.r_[0, np.diff(S.pos.astype(int))]; quiet = (S.rows > S.stored)[w]          # stored are the days on which a counter stood above zero; quiet: the window also has reported days with every counter at zero
for i, c in enumerate((5, 187, 188, 197, 198, 199)):
    x = S.X[:, i].astype(int); held = np.unique(w[ok & (x > 0)]); down = same & (np.r_[0, np.diff(x)] < 0); before = np.r_[0, x[:-1]] > 0
    zero = quiet & ((same & (gap > 1) & before) | (last & (x > 0) & (S.pos < 13)))          # perhaps a fall to zero: a day without an entry after a day with the counter above zero
    f, g = (len(np.intersect1d(np.unique(w[ok & m]), held)) for m in (down, down | zero)); out.append(dict(counter=c, healthy_windows_with_the_counter=len(held), falls=f, falls_or_perhaps_to_zero=g, percent=round(100 * f / len(held), 4), percent_at_most=round(100 * g / len(held), 4)))
with open(os.path.join(P, "results", "falls.csv"), "w", newline="") as f: r = csv.DictWriter(f, list(out[0])); r.writeheader(); r.writerows(out)
print(len(S.fail), "windows,", int((S.fail == 0).sum()), "healthy; columns", S.X.shape); [print(o) for o in out]
