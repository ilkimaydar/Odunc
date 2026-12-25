"""The choice of the settings on the open months: 20 settings of each side, limits of the test year and limits from the past. Reads fortnights.npz of the six open archives. Usage: python -m newtype.choose FOLDER_OF_FORTNIGHTS"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
import datetime as dt, json, multiprocessing as mp, sys, time, warnings
import numpy as np
from . import record as D
from . import pack
from .models import Fortnights, called, join, limit, spread
from .settings import N, O, fit_n, fit_o
warnings.filterwarnings("ignore"); day = lambda s: dt.date.fromisoformat(s).toordinal()
START, KS, DRAWS, LEVELS, ENOUGH = day(os.environ.get("NT_START", "2024-01-01")), (5, 10, 20, 30, 50), int(os.environ.get("NT_DRAWS", 6)), (.01, .001), int(os.environ.get("NT_TESTED", 30)); QUARTERS = [day(q) for q in os.environ.get("NT_QUARTERS", "2023-10-01 2024-01-01 2024-04-01 2024-07-01 2024-10-01 2025-01-01").split()]
def load(folder):
    global S, POOL, KNOWN, FINE, TYPES, BY
    S = Fortnights(folder + "/fortnights.npz"); KNOWN, FINE, BY = S.healthy(START), S.healthy(), [S.healthy(d) for d in QUARTERS]; POOL, TYPES = {}, []
    for t in range(len(S.types)):
        m = S.type == t; f, h = np.flatnonzero(m & (S.fail == 1) & (S.flag < START) & (S.rows > 0)), np.flatnonzero(m & KNOWN)
        if len(h) >= 100: POOL[t] = S.table(f), S.table(h)
        if (m & (S.fail == 1) & (S.flag >= START) & (S.flag < QUARTERS[-1])).sum() >= ENOUGH and (m & FINE & (S.start >= START)).sum() >= 200 and t in POOL: TYPES.append(t)
def measure(z, a, b, common=None):
    """Shares found and called wrongly, for the fortnights a to b - 1 of one type with scores z. common: for each quarter and level a limit of the other types."""
    w = np.arange(a, b); fine = FINE[a:b] & (S.start[a:b] >= START) & (S.start[a:b] < QUARTERS[-1]); f = (S.fail[a:b] == 1) & (S.flag[a:b] >= START) & (S.flag[a:b] < QUARTERS[-1]); found = [called(z[f], limit(z[fine], s)).mean() if fine.sum() * s >= (10 if s < .01 else 1) else np.nan for s in LEVELS]; past = np.full((len(QUARTERS) - 2, len(LEVELS), 4), np.nan)
    for q in range(1, len(QUARTERS) - 1):
        lo, d, hi = QUARTERS[q - 1:q + 2]; own = BY[q][a:b] & (S.start[a:b] >= lo); g, e = fine & (S.start[a:b] >= d) & (S.start[a:b] < hi), f & (S.flag[a:b] >= d) & (S.flag[a:b] < hi)
        for l, s in enumerate(LEVELS):
            for c, lim in ((0, limit(z[own], s) if own.sum() * s >= 1 else None), (1, common[q - 1][l] if common else None)):
                if lim and g.any(): past[q - 1, l, 2 * c] = called(z[g], lim).mean(); past[q - 1, l, 2 * c + 1] = called(z[e], lim).sum()
    return found, past
def one(t):
    a, b = np.searchsorted(S.type, [t, t + 1]); rng = np.random.default_rng([7, t]); lend = [POOL[x] for x in POOL if x != t]; F, H = join([p[0] for p in lend]), join([p[1] for p in lend]); scale = spread(*H); mine = np.flatnonzero((S.type == t) & (S.fail == 1) & (S.flag < START) & (S.rows > 0)); h = POOL[t][1]; r = {"type": S.types[t], "n": [], "o": []}; other = [(q, np.flatnonzero((S.type != t) & BY[q] & (S.start >= QUARTERS[q - 1]))) for q in range(1, len(QUARTERS) - 1)]; base = None; T = time.time()
    for s in N:
        m = fit_n(s, F, H, scale, lend); z = S.scores(m, a, b); full = S.scores(m, 0, len(S.type)); r["n"].append(measure(z, a, b, [[limit(full[w], x, S.weight[w]) for x in LEVELS] for _, w in other]))
        if s == ("ridge", 1e-2, 0): base = m.b
    for k in KS:
        if k > len(mine): break
        for d in range(DRAWS):
            f = S.table(np.sort(rng.permutation(mine)[:k])); r["o"].append((k, d, [measure(S.scores(fit_o(s, f, h, F, H, scale, base), a, b), a, b) for s in O]))
    f = (S.fail[a:b] == 1) & (S.flag[a:b] >= START) & (S.flag[a:b] < QUARTERS[-1]); fine = FINE[a:b] & (S.start[a:b] >= START) & (S.start[a:b] < QUARTERS[-1]); r.update(failures_before=len(mine), failures_tested=int(f.sum()), healthy_tested=int(fine.sum()), by_quarter=[[int((f & (S.flag[a:b] >= x) & (S.flag[a:b] < y)).sum()), int((fine & (S.start[a:b] >= x) & (S.start[a:b] < y)).sum())] for x, y in zip(QUARTERS[1:-1], QUARTERS[2:])], seconds=round(time.time() - T)); return r
def begin(q, folder): D.tie(q); load(folder)
if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "fort"; load(folder); os.makedirs("out/pack", exist_ok=True); json.dump(json.load(open(folder + "/note.json")), open("out/note.json", "w")); pack.write(S, "out/pack"); D.say("types tested", len(TYPES), "lending", len(POOL), "fortnights", len(S.type)); out = []
    c = mp.get_context("spawn"); q = c.Queue(); [q.put(i) for i in range(D.NW)]
    with c.Pool(D.NW, initializer=begin, initargs=(q, folder)) as p:
        for r in p.imap_unordered(one, sorted(TYPES, key=lambda t: -int((S.type == t).sum())), chunksize=1):
            out.append(r); D.say(r["type"], r["seconds"], "s", len(r["o"])); L = sorted(out, key=lambda r: r["type"]); O_ = [x for r in L for x in r["o"]]
            np.savez("out/choice.npz", n_found=np.array([[m[0] for m in r["n"]] for r in L]), n_past=np.array([[m[1] for m in r["n"]] for r in L], np.float32), o_row=np.array([(i, k, d) for i, r in enumerate(L) for k, d, _ in r["o"]], np.int16).reshape(-1, 3), o_found=np.array([[m[0] for m in x[2]] for x in O_], np.float32), o_past=np.array([[m[1][:, 0, :2] for m in x[2]] for x in O_], np.float32))
            json.dump([{k: v for k, v in r.items() if k not in ("n", "o")} for r in L], open("out/choice.json", "w"))
    D.say("done")
