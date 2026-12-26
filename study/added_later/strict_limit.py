"""strict_limit.py PACK: test 2 at the stricter target of 0.1 percent, counted after the tests, from the packed windows of the main run
(the folder that newtype/pack.py writes), with the program of the study. added_later/strict_recount.py counts the same again and shares no code with this file.
Fixed before the first run of this file (2026-12-26): the borrowed model of the day of the 50th failure, the quarters, the two limits (borrowed: healthy windows of all other types in the quarter before, weighted by the disks in service; local: those of the type itself), lots at ties and the miss factor are those of test 2. Only the target is 0.1 instead of 1 percent, and a rate below one twentieth of it is read as one twentieth.
The main count takes the 18 types that the plan admits at this target (ten thousand healthy windows in the test year), so test 1 and test 2 stand for the same types; all 20 tested types are printed beside it. Whatever comes out is printed.
Writes results/strict_rows.csv: one row for each type and quarter: healthy windows that set the local limit, healthy windows judged, share above the borrowed and above the local limit (with the lot).
The program stops if the same limits at one percent do not give the shares of the sealed run."""
import csv, importlib.util, json, os, sys, types
import numpy as np
if importlib.util.find_spec("polars") is None: sys.modules["polars"] = types.ModuleType("polars")          # only the reader of the archives needs it, and no archive is read here
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
from newtype import main as M  # noqa: E402
if not hasattr(sys.modules.get("polars"), "DataFrame"): sys.modules.pop("polars", None)
from newtype.models import called, limit  # noqa: E402
from newtype.settings import N, fit_n  # noqa: E402
J = json.load(open(os.path.join(P, "results", "main.json"))); M.load(sys.argv[1], J["design"]); S, G, A = M.S, M.G, M.A; o0, o1 = (M.num(x) for x in G["open"]); rows = []; TARGET = .001
for t in sorted(G["types"]):
    stored = J["types"][t]["limits"]["quarters"]; use = [i for i, q in enumerate(stored) if not o0 <= M.num(q["first_day"]) <= o1]
    if len(use) < 2: continue          # the four types that are not tested
    day = M.num(G["types"][t]["day"]); a, b = A[t]; me = np.zeros(len(S.type), bool); me[a:b] = True; oth = M.others(t); F, H, scale, _, _ = M.lent(day, oth); z = S.scores(fit_n(N[G["N"]], F, H, scale), 0, len(S.type)); Q = M.quarters(day, 5)
    for i in use:
        before, start, stop = Q[i:i + 3]; g = np.flatnonzero(me & M.FINE & (S.start >= start) & (S.start < stop)); own, common = M.known(start, me, before), M.known(start, oth, before); r = dict(type=t, family=J["types"][t]["family"], strict_type=int(J["types"][t]["model"]["found"]["N"][1] is not None), quarter=i + 1, own_windows=len(own), windows=len(g))
        for name, src, w in (("borrowed", common, S.weight[common]), ("local", own, None)):
            assert abs(called(z[g], limit(z[src], .01, w)).mean() - stored[i]["common" if name == "borrowed" else "own"][0]) < 1e-9, (t, i, name)
            r[name] = round(float(called(z[g], limit(z[src], TARGET, w)).mean()), 12)
        rows.append(r)
with open(os.path.join(P, "results", "strict_rows.csv"), "w", newline="") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "quarters of", len({r["type"] for r in rows}), "types; the limits at one percent of the sealed run came out again")
