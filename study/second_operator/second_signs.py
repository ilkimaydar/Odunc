"""second_signs.py FOLDER_1 FOLDER_2: second count of what was looked at after the tests at the second operator (after_test.py), with own code: signs before a failure, windows that only one of the two models finds, healthy disks of the type whose local limit failed.
FOLDER_1 holds pack/ of the first operator, FOLDER_2 pack/ of the second, the packed windows of the two runs. The windows are read with numpy alone; no line comes from the programs of either operator. Prints both counts and stops if one differs."""
import datetime, json, os, sys
import numpy as np
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SEC = RUN = os.path.join(P, "results", "second_operator"); day = lambda *d: datetime.date(*d).toordinal(); SIGNS = ("5", "187", "188", "197", "198", "199")


def windows(folder):
    """one record for each window: name of the type, failing or not, first day, day of the flag (0 without one), days with a report, and for each of the six counters whether it stood above zero on some day"""
    g = lambda n: np.load(os.path.join(folder, n + ".npy")); names = json.load(open(os.path.join(folder, "pack.json")))["types"]; kept = g("stored").astype(int); first = np.cumsum(g("start").astype(np.int64)); f = g("flag").astype(np.int64)
    x = g("x").astype(np.int64); above = np.zeros((len(kept), 6), bool); end = np.cumsum(kept)
    for k in range(6):                                                 # the days of a window are stored as differences to the day before, modulo 256
        run = np.cumsum(x[k]); before = np.concatenate([[0], run])[end - kept]; value = (run - np.repeat(before, kept)) % 256; above[:, k] = np.bincount(np.repeat(np.arange(len(kept)), kept), weights=value > 0, minlength=len(kept)) > 0
    return dict(type=np.array(names)[g("type").astype(int)], failing=g("fail") == 1, first=first, flag=np.where(f == 0, 0, f - 16000 + first), days=g("rows").astype(int), above=above)


W, B = windows(os.path.join(sys.argv[2], "pack")), windows(os.path.join(sys.argv[1], "pack")); R = json.load(open(os.path.join(RUN, "result2.json")))["types"]; OLD = json.load(open(os.path.join(SEC, "after_test.json"))); PAIRS = []
HALF = [(day(2017, 3, 1), day(2017, 9, 1)), (day(2017, 9, 1), day(2018, 3, 1))]; N, O = "first operator before March 2017, ridge regression (N)", "both operators, trees (O)"; mine = np.zeros(len(W["type"]), bool); gain, loss = [], []
for t, r in R.items():
    for h in r["halves"]:
        if "calls" not in h: continue
        a, b = HALF[h["half"]]; i = np.flatnonzero((W["type"] == t) & W["failing"] & (W["flag"] >= a) & (W["flag"] < b)); n, o = np.array(h["calls"][N]), np.array(h["calls"][O]); assert len(i) == h["failures"] == len(n), (t, h["half"], len(i), h["failures"])
        assert (n[W["days"][i] == 0] == 0).all() and (o[W["days"][i] == 0] == 0).all(), "a window without a scan cannot be found"; mine[i] = True; gain += list(i[o - n > .5]); loss += list(i[n - o > .5])
say = lambda what, a, b, tol=1e-9: PAIRS.append((what, a, b, abs(a - b) <= tol)); s = OLD["signs"]; any6 = W["above"].any(1); seen = mine & (W["days"] > 0); old = B["failing"] & (B["flag"] < day(2017, 3, 1)) & (B["days"] > 0); only = lambda i: sum(W["above"][j].tolist() == [False] * 5 + [True] for j in i)
say("failures of test 1", int(mine.sum()), s["failures here"]); say("without a scan", int((mine & (W["days"] == 0)).sum()), s["of these without any scan in the window"]); say("share with a sign, scanned", float(any6[seen].mean()), s["share with a sign, failures here with a scan"], 1e-6)
say("failures of the first operator before March 2017", int(old.sum()), s["failures at the first operator"]); say("share with a sign there", float(B["above"][old].any(1).mean()), s["share with a sign, failures of the first operator"], 1e-6)
w = OLD["windows that only one of the two calls"]; count = lambda d, end: sum(v for k, v in d.items() if k.endswith(end)); say("found only with own failures", len(gain), count(w["only with own failures"], "")); say("found only by the borrowed model", len(loss), count(w["only borrowed"], "")); say("of the first, nothing but transfer errors", only(gain), count(w["only with own failures"], "zero 199")); say("of the second, nothing but transfer errors", only(loss), count(w["only borrowed"], "zero 199"))
T = "HUS726040ALE610"; last = day(2018, 2, 28); ends = W["first"] + 13; well = (W["type"] == T) & ~W["failing"] & (W["days"] > 0) & (ends + 30 <= last) & ((W["flag"] == 0) | (W["flag"] > ends + 30))
for q, (a, b) in {"1": (day(2017, 6, 1), day(2017, 9, 1)), "2": (day(2017, 9, 1), day(2017, 12, 1))}.items(): m = well & (W["first"] >= a) & (W["first"] < b); u = OLD[f"healthy {T}, share with counter above zero or risen, by quarter"][q]; say(f"{T}, healthy windows, quarter {q}", int(m.sum()), u["windows"]); say(f"{T}, share with transfer errors, quarter {q}", float(W["above"][m][:, 5].mean()), u["199"], 6e-5)
for what, a, b, ok in PAIRS: print(f"{'same' if ok else 'DIFFERENT':9} {what:52} {a:<12.6g} {b:<12.6g}")
assert all(p[3] for p in PAIRS)
