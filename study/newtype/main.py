"""The sealed runs. For every disk type of the count, in the order of time:
  model  at the day of its k-th failure: failures of the following year found by N (no failure of the type used) and O (its first failures used), and by rivals; one false call per 100 and per 1,000 healthy fortnights of that year
  limit  the four quarters after it: false calls with a limit from the past, set on the type itself (own) or on all other types (common)
  first  days 1, 30, 90, 180, 365 after its 500th disk: what four rules find that use only what was known on that day (every type with a visible beginning)
  age    a limit that is set once, every year, or every quarter
Usage: python -m newtype.main FOLDER_OF_FORTNIGHTS (or a pack) design.json OUT.json"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
import datetime as dt, json, multiprocessing as mp, sys, time, warnings
import numpy as np
from . import record as D
from .models import Fortnights, called, limit, ridge, spread
from .pack import read
from .settings import N, O, fit_n, fit_o
warnings.filterwarnings("ignore"); num = lambda s: dt.date.fromisoformat(s).toordinal(); LEVELS = (.01, .001); NUMBERS, TIMES = (100, 200, 500, 1000, 2000), 20; NEEDH, NEEDF = int(os.environ.get("NT_NEEDH", 1000)), int(os.environ.get("NT_NEEDF", 100))
def load(folder, design):
    global S, G, A, FINE
    S = read(folder) if os.path.exists(folder + "/pack.json") else Fortnights(folder + "/fortnights.npz")
    G = design; FINE = S.healthy(); b = np.searchsorted(S.type, np.arange(len(S.types) + 1)); A = {t: (int(b[i]), int(b[i + 1])) for i, t in enumerate(S.types)}
def quarters(day, n):
    """first day of the quarter of this day and of the n quarters after it"""
    d = dt.date.fromordinal(day); k = 4 * d.year + (d.month - 1) // 3; return [dt.date(x // 4, 3 * (x % 4) + 1, 1).toordinal() for x in range(k, k + n + 1)]
def others(t, without="type"):
    """mask of the types that lend: all but the type itself, but its family, or but its maker"""
    same = {"type": lambda x: x == t, "family": lambda x: D.family(x) == D.family(t), "maker": lambda x: D.maker(x) == D.maker(t)}[without]; return ~np.array([same(x) for x in S.types])[S.type]
def lenders_known(day, mask): return np.flatnonzero(mask & (S.fail == 1) & (S.flag <= day) & (S.rows > 0)), np.flatnonzero(mask & S.healthy(day))
def lent(day, mask):
    """What was known of the lending types on this day: failing rows, healthy rows, spread of the columns among the healthy ones."""
    f, h = lenders_known(day, mask); H = S.table(h); return S.table(f), H, spread(*H), len(f), len(h)
class Count:
    """without learning: the number of the five error counters above zero"""
    def score(s, X): return (X[:, :5] > 0).sum(1).astype(float)
class Boost:
    """Transfer by weights (TrAdaBoost, Dai et al. 2007): in every round lenders that are judged wrongly lose weight, own rows that are judged wrongly gain it; the later half of the rounds votes."""
    def __init__(s, f, h, F, H, rounds=20, depth=4):
        from sklearn.tree import DecisionTreeClassifier
        X = np.vstack([F[0], H[0], f[0], h[0]]).astype(np.float32); y = np.r_[np.ones(len(F[1])), np.zeros(len(H[1])), np.ones(len(f[1])), np.zeros(len(h[1]))]; n = len(F[1]) + len(H[1]); bal = lambda a, b: np.r_[a / a.sum(), b / b.sum()] / 2; w = np.r_[bal(F[1], H[1]), bal(f[1], h[1])]; keep = w > 0; X, y, w, n = X[keep], y[keep], w[keep], int(keep[:n].sum()); slow = 1 / (1 + np.sqrt(2 * np.log(max(n, 2)) / rounds)); s.votes = []
        for r in range(rounds):
            m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=5, random_state=r).fit(X, y, sample_weight=w / w.sum()); miss = np.abs(m.predict_proba(X)[:, 1] - y); e = float(np.clip((w[n:] * miss[n:]).sum() / w[n:].sum(), 1e-3, .49)); w[:n] *= slow ** miss[:n]; w[n:] *= (e / (1 - e)) ** -miss[n:]
            if r >= rounds // 2: s.votes.append((np.log((1 - e) / e), m))
    def score(s, X): X = X.astype(np.float32); return sum(a * m.predict_proba(X)[:, 1] for a, m in s.votes) / sum(a for a, _ in s.votes)
def share(v): return float(np.mean(v)) if len(v) else None

def year(t, day):
    """Test year: failures and healthy fortnights of the 365 days after the day. Days of the open months are cut out if at least 30 failures remain."""
    a, b = A[t]; f = (S.fail[a:b] == 1) & (S.flag[a:b] > day) & (S.flag[a:b] <= day + 365); h = FINE[a:b] & (S.start[a:b] > day) & (S.end[a:b] <= day + 365); o0, o1 = map(num, G["open"]); f2 = f & ((S.flag[a:b] < o0) | (S.flag[a:b] > o1)); touched = bool((f2 != f).any())
    if touched and f2.sum() >= 30: return f2, h & ((S.end[a:b] < o0) | (S.start[a:b] > o1)), "open days cut out"
    return f, h, "partly seen" if touched else "closed"
def model(t):
    """H1 and its table"""
    day = num(G["types"][t]["day"]); a, b = A[t]; f, h, state = year(t, day); mine = a + np.flatnonzero((S.fail[a:b] == 1) & (S.flag[a:b] <= day)); mine = mine[np.lexsort((mine, S.flag[mine]))]; own = np.flatnonzero(S.healthy(day)[a:b]) + a; quiet = S.rows[a:b] < S.given[a:b]; r = {"state": state, "failures_known": len(mine), "day_of_kth_failure": str(dt.date.fromordinal(int(S.flag[mine[:G["k"]]].max()))), "own_healthy": len(own), "failures_tested": int(f.sum()), "healthy_tested": int(h.sum()), "found": {}}
    def put(name, m):
        z = S.scores(m, a, b); o = []
        for s in LEVELS: o.append(share(called(z[f], limit(z[h], s))) if h.sum() * s >= (10 if s < .01 else 1) else None)
        r["found"][name] = o; return z, limit(z[h], .01)
    first = {}
    for k in G["ks"]:          # the first k failures: those flagged up to the day of the k-th recorded failure; one of the first 21 days of the record has no fortnight and cannot teach
        i = mine[S.flag[mine] <= num(G["types"][t]["days"][str(k)])][:k]; r.setdefault("failures_with_a_fortnight", {})[k] = len(i); i = i[S.rows[i] > 0]
        if len(i) and len(own) >= 100: first[k] = S.table(np.sort(i))
    hrows = S.table(own)
    for w in ("type", "family", "maker"):
        F, H, scale, nf, nh = lent(day, others(t, w)); tag = "" if w == "type" else ", lenders without its " + w; lenders = None; setn = N[G["N"]]; apart = lambda s: s[0] != "equal weights" and s[-1] == 1
        if apart(setn) or w == "type" and any(apart(N[i]) for i in G["rivals_n"]): m = others(t, w); lenders = [(S.table(np.flatnonzero((S.type == c) & m & (S.fail == 1) & (S.flag <= day) & (S.rows > 0))), S.table(np.flatnonzero((S.type == c) & m & S.healthy(day)))) for c in range(len(S.types)) if (m & (S.type == c) & S.healthy(day)).any()]
        base = ridge(F, H, scale, .01 * F[1].sum()).b; mn = fit_n(setn, F, H, scale, lenders); z, lim = put("N" + tag, mn)
        if w == "type":
            r.update(lending_failures=nf, lending_healthy=nh, sample=dict(silent=[int((quiet & f).sum()), share(called(z[f & quiet], lim))], full=[int((~quiet & f).sum()), share(called(z[f & ~quiet], lim))])); r["silent_failures"], r["days_of_failures"], r["calls_n"] = quiet[f].astype(int).tolist(), (S.flag[a:b][f] - day).tolist(), np.round(called(z[f], lim), 3).tolist()
        for k in first:
            if w == "type" or k == G["k"]:
                zo, lo = put(f"O, {k} failures" + tag, fit_o(O[G["O"]], first[k], hrows, F, H, scale, base))
                if w == "type" and k == G["k"]: r["calls_o"] = np.round(called(zo[f], lo), 3).tolist()
        if w == "type":
            put("counters above zero", Count())
            for i in G["rivals_n"]: put("N: " + " ".join(map(str, N[i])), fit_n(N[i], F, H, scale, lenders))
            for k in first:
                for i in G["rivals_o"]:
                    if k == G["k"] or O[i][0] == "own": put(f"O: {' '.join(map(str, O[i]))}, {k} failures", fit_o(O[i], first[k], hrows, F, H, scale, base))
            if G["k"] in first:
                put(f"transfer by weights, {G['k']} failures", Boost(first[G["k"]], hrows, F, H))
    r["healthy_fortnights_of_the_fleet"] = round(float(S.weight[a:b][h].sum()) * 91.25 / 14); return r        # every disk of the type is drawn once in a quarter, or stands for several
def known(day, mask, since): return np.flatnonzero(mask & S.healthy(day) & (S.start >= since))
def limits(t):
    """H2: the four quarters after the k-th failure, each with a limit that was set at the end of the quarter before; and the age of a limit, up to twelve quarters.
    Beside it: limits of other types of the same maker or family, and limits from only 100 to 2,000 of the type's own healthy disks (20 draws each)."""
    day = num(G["types"][t]["day"]); a, b = A[t]; oth = others(t); me = np.zeros(len(S.type), bool); me[a:b] = True; F, H, scale, _, _ = lent(day, oth); z = S.scores(fit_n(N[G["N"]], F, H, scale), 0, len(S.type)); Q = quarters(day, 13); o = {"quarters": [], "age": []}; sets = []
    for q in range(12):
        before, start, stop = Q[q:q + 3]; g = np.flatnonzero(me & FINE & (S.start >= start) & (S.start < stop)); e = np.flatnonzero(me & (S.fail == 1) & (S.flag >= start) & (S.flag < stop)); own = known(start, me, before)
        if len(own) < 100 or len(g) < 100: break
        sets.append(limit(z[own], .01)); r = {"first_day": str(dt.date.fromordinal(start)), "healthy": len(g), "failures": len(e), "own_limit_from": len(own), "own": [share(called(z[g], sets[q])), float(called(z[e], sets[q]).sum())]}
        if q < 4:
            c = known(start, oth, before); lim = limit(z[c], .01, S.weight[c]); r["common"] = [share(called(z[g], lim)), float(called(z[e], lim).sum())]; r["by_number"] = {n: [round(share(called(z[g], limit(z[np.random.default_rng([5, q, n, i]).choice(own, n, replace=False)], .01))), 6) for i in range(TIMES)] for n in NUMBERS if len(own) >= n}
            for w in ("maker", "family"):
                i = known(start, oth & ~others(t, w), before)
                if len(i) >= NEEDH: l = limit(z[i], .01, S.weight[i]); r["same " + w] = [share(called(z[g], l)), float(called(z[e], l).sum())]
            j = np.random.default_rng([3, q]).permutation(g); r["same_quarter"] = share(called(z[j[::2]], limit(z[j[1::2]], .01))); o["quarters"].append(r)      # same_quarter: one half sets the limit, the other half is called
        o["age"].append([share(called(z[g], sets[0])), share(called(z[g], sets[q - q % 4])), r["own"][0]])          # set once, every year, every quarter
    return o
def first(t):
    """What a new type can do on its first day; for every type with a visible beginning"""
    d0 = num(G["begin"][t]); a, b = A[t]; oth = others(t); me = np.zeros(len(S.type), bool); me[a:b] = True; steps = [1, 30, 90, 180, 365, 730]; out = []; young = np.zeros(len(S.type), bool)
    for x, v in G["begin"].items():
        if x != t and x in A and v: c, d = A[x]; young[c:d] = (S.start[c:d] >= num(v)) & (S.end[c:d] <= num(v) + 365)
    for lo, hi in zip(steps, steps[1:]):
        p, q = d0 + lo, d0 + hi; g = me & FINE & (S.start >= p) & (S.start < q); e = me & (S.fail == 1) & (S.flag >= p) & (S.flag < q); r = {"from": lo, "to": hi, "healthy": int(g.sum()), "failures": int(e.sum()), "days_of_failures": (S.flag[e] - d0).tolist(), "rules": {}, "calls": {}}; nf, nh = map(len, lenders_known(p, oth)); lst = lambda v: np.round(np.asarray(v, float), 3).tolist()
        if q > S.last or nh < NEEDH or nf < NEEDF or not g.sum(): r["left out"] = [nf, nh]; out.append(r); continue
        F, H, scale, _, _ = lent(p, oth); z = S.scores(Count(), a, b); r["rules"]["any count"] = [share(z[g[a:b]] > 0), float((z[e[a:b]] > 0).sum())]; r["calls"]["any count"] = lst(z[e[a:b]] > 0); m = fit_n(N[G["N"]], F, H, scale); full = S.scores(m, 0, len(S.type))
        c = known(p, oth, p - 120); y = np.flatnonzero(young & S.healthy(p))
        for name, i in (("limit of all other types", c), ("limit of other types in their first year", y)):
            if len(i) >= NEEDH: l = limit(full[i], .01, S.weight[i]); r["rules"][name] = [share(called(full[g], l)), float(called(full[e], l).sum()), len(i)]; r["calls"][name] = lst(called(full[e], l))
        if lo >= 30:
            cut = [p] + [x for x in quarters(p, 5) if p < x < q] + [q]; fa, fo, base, hit = 0.0, 0.0, [], np.zeros(len(S.type))
            for u, v in zip(cut, cut[1:]):
                own = known(u, me, 0); gi, ei = np.flatnonzero(g & (S.start >= u) & (S.start < v)), np.flatnonzero(e & (S.flag >= u) & (S.flag < v)); base.append(len(own))
                if len(own) >= 100: l = limit(full[own], .01); fa += float(called(full[gi], l).sum()); hit[ei] = called(full[ei], l); fo += float(hit[ei].sum())
                else: fa = None; break
            if fa is not None: r["rules"]["limit of its own healthy disks so far"] = [fa / int(g.sum()), fo, base]; r["calls"]["limit of its own healthy disks so far"] = lst(hit[e])
        out.append(r)
    return out
def one(a):
    t, what = a; T = time.time(); return t, what, {"model": model, "limits": limits, "first": first}[what](t), round(time.time() - T)
def begin(q, folder, design): D.tie(q); load(folder, design)
def run(folder, design, out):
    todo = [(t, w) for w in ("model", "limits") for t in design["types"]] + [(t, "first") for t in design["first"]]; R = {t: {"family": D.family(t), "maker": D.maker(t), **v} for t, v in design["types"].items()}; days = {}; c = mp.get_context("spawn"); q = c.Queue(); [q.put(i) for i in range(D.NW)]
    with c.Pool(D.NW, initializer=begin, initargs=(q, folder, design)) as p:
        for t, w, r, s in p.imap_unordered(one, todo, chunksize=1): (days if w == "first" else R[t]).__setitem__(*((t, r) if w == "first" else (w, r))); D.say(w, t, s, "s"); json.dump({"design": design, "types": R, "first": days}, open(out + ".part", "w")); os.replace(out + ".part", out)
    return R
if __name__ == "__main__": run(sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3])
