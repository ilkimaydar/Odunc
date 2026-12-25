"""The sealed runs on a made record: known answers, and a second count with plain loops. Usage: test_main.py SCRATCH_FOLDER"""
import datetime as dt, json, os, shutil, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here, os.path.dirname(here)]
from make_record import make
TYPES = [("ST4000DM000", -1, 260, 1, .5, 0, .25), ("HGST HUH721212ALN604", -1, 240, 1, .5, 3, .1), ("TOSHIBA MG07ACA14TA", -1, 260, 1, .5, 3, .02), ("ST12000NM0008", 100, 260, 60, .6, 0, .12), ("WDC WUH722222ALE6L4", 200, 260, 90, .6, 3, .0), ("ST16000NM001G", 300, 280, 30, .6, 0, .05), ("TOSHIBA MG08ACA16TA", 150, 240, 60, .6, 5, .03)]
def test(work):
    import numpy as np
    from newtype import record as D
    from newtype.models import Fortnights
    from newtype.settings import N, O
    shutil.rmtree(work, ignore_errors=True); os.makedirs(work + "/run"); files, _ = make(work + "/rec", 6, first="2018-10-10", days=1250, types=TYPES, early=[("ST12000NM0008", 10)])
    env = dict(os.environ, NT_BASE=work + "/rec/", NT_FILES=" ".join(files), NT_WORKERS="2", NT_LEAST="150", NT_NEEDH="300", NT_NEEDF="20", PYTHONPATH=os.path.dirname(here) + os.pathsep + os.environ.get("PYTHONPATH", "")); go = lambda *a: subprocess.run([sys.executable, "-B", "-m", *a], cwd=work + "/run", env=env, check=True, stdout=subprocess.DEVNULL); go("newtype.windows", "fort"); S = Fortnights(work + "/run/fort/fortnights.npz"); iso = lambda d: str(dt.date.fromordinal(int(d))); num = lambda s: dt.date.fromisoformat(s).toordinal()
    count = json.load(open(work + "/rec/truth.json")); first = num(count["first"]); start = {}; fails = {t: sorted(first + d["fails"] for d in count["disks"].values() if D.kind(d["model"]) == t and d["fails"] is not None) for t in S.types}
    for n in TYPES: v = sorted(d["from"] for d in count["disks"].values() if d["model"] == n[0]); start[D.kind(n[0])] = first + max(0, v[149]) if n[1] >= 0 else None
    k = 20; design = {"k": k, "ks": [5, 10, k], "N": 0, "O": O.index(("own", "ridge to equal", 10)), "rivals_n": [3, 12, 19], "rivals_o": [2, 13], "open": ["2020-02-01", "2020-04-30"], "types": {t: {"day": iso(fails[t][k - 1]), "begin": iso(start[t]), "days": {str(x): iso(fails[t][x - 1]) for x in (5, 10, k)}} for t in start if start[t]}, "begin": {t: iso(d) if d else None for t, d in start.items()}, "first": [t for t in start if start[t]]}
    json.dump(design, open(work + "/run/design.json", "w")); go("newtype.main", "fort", "design.json", "main.json"); J = json.load(open(work + "/run/main.json")); R, early = J["types"], J["first"]; bad, makers = [], set(); near = lambda a, b, what: None if abs((a or 0) - (b or 0)) < 2e-6 else bad.append((what, a, b))
    # known answers: the type with a sign of its own needs own failures if the model is learned; equal weights find it without
    odd = R["MG08ACA16TA"]["model"]["found"]; learned = "N: " + " ".join(map(str, N[3])); known = odd[learned][0] < .15 and odd[f"O, {k} failures"][0] > .55 and all(r["model"]["found"]["N"][0] > .55 and abs(r["model"]["found"][f"O, {k} failures"][0] - r["model"]["found"]["N"][0]) < .1 for r in R.values())
    # plain loops: every fortnight by itself
    ptr = S.ptr; X = [{int(p): x.astype(float) for p, x in zip(S.pos[ptr[w]:ptr[w + 1]], S.X[ptr[w]:ptr[w + 1]])} for w in range(len(S.type))]; W = range(len(S.type)); name = [S.types[i] for i in S.type]; end = S.start + 13; last = int(S.last)
    fine = [S.fail[w] == 0 and S.rows[w] > 0 and end[w] + 30 <= last and not (0 < S.flag[w] <= end[w] + 30) for w in W]; at = lambda w, d: S.fail[w] == 0 and S.rows[w] > 0 and end[w] <= d - 30 and not (0 < S.flag[w] <= d)
    def scale(t, d):
        n = s = q = 0
        for w in W:
            if name[w] != t and at(w, d):
                n += 1
                for x in X[w].values(): s = s + x / S.rows[w]; q = q + x * x / S.rows[w]
        m = s / n; return m, np.maximum(np.sqrt(np.maximum(q / n - m * m, 0)), .05)
    def score(w, sc):
        v = [float(((x - sc[0]) / sc[1]).sum()) for x in X[w].values()] + ([float((-sc[0] / sc[1]).sum())] if S.rows[w] > S.stored[w] else []); return round(max(v), 9) if v else -np.inf
    def lim(z, g, s=.01):
        want = s * sum(g); run = 0
        for v in sorted(set(z), reverse=True):
            part = sum(b for a, b in zip(z, g) if a == v)
            if run + part > want + 1e-12: return v, (want - run) / part
            run += part
    call = lambda z, l: (z > l[0]) + l[1] * (z == l[0]); near2 = lambda q: [dt.date(x // 4, 3 * (x % 4) + 1, 1).toordinal() for x in range(q, q + 7)]
    for t, r in R.items():
        d = num(design["types"][t]["day"]); sc = scale(t, d); z = {w: score(w, sc) for w in W}; o0, o1 = map(num, design["open"]); f = [w for w in W if name[w] == t and S.fail[w] and d < S.flag[w] <= d + 365]; h = [w for w in W if name[w] == t and fine[w] and S.start[w] > d and end[w] <= d + 365]; f2 = [w for w in f if not o0 <= S.flag[w] <= o1]
        if len(f2) < len(f) and len(f2) >= 30: f, h = f2, [w for w in h if end[w] < o0 or S.start[w] > o1]
        l = lim([z[w] for w in h], [1] * len(h)); near(r["model"]["found"]["N"][0], sum(call(z[w], l) for w in f) / len(f), (t, "found by N")); near(r["model"]["failures_tested"], len(f), (t, "failures")); [near(r["model"]["failures_with_a_fortnight"][str(x)], min(x, sum(name[w] == t and S.fail[w] == 1 and S.flag[w] <= fails[t][x - 1] for w in W)), (t, x, "first failures")) for x in (5, 10, k)]
        e = dt.date.fromordinal(d); Q = near2(4 * e.year + (e.month - 1) // 3)
        for q, x in enumerate(r["limits"]["quarters"]):
            a, b, c = Q[q:q + 3]; g = [w for w in W if name[w] == t and fine[w] and b <= S.start[w] < c]; own = [w for w in W if name[w] == t and at(w, b) and S.start[w] >= a]; oth = [w for w in W if name[w] != t and at(w, b) and S.start[w] >= a]; l = lim([z[w] for w in own], [1] * len(own)); m = lim([z[w] for w in oth], [float(S.weight[w]) for w in oth]); near(x["own"][0], sum(call(z[w], l) for w in g) / len(g), (t, q, "own")); near(x["common"][0], sum(call(z[w], m) for w in g) / len(g), (t, q, "common")); n = [w for w in W if name[w] == t and S.fail[w] and b <= S.flag[w] < c]; near(x["common"][1], sum(call(z[w], m) for w in n), (t, q, "common found")); same = [w for w in oth if D.maker(name[w]) == D.maker(t)]
            if "same maker" in x: m = lim([z[w] for w in same], [float(S.weight[w]) for w in same]); near(x["same maker"][0], sum(call(z[w], m) for w in g) / len(g), (t, q, "same maker")); makers.add(t)
            for k2, v in x["by_number"].items(): i = np.random.default_rng([5, q, int(k2), 1]).choice(np.array(own), int(k2), replace=False); m = lim([z[w] for w in i], [1] * len(i)); near(v[1], round(sum(call(z[w], m) for w in g) / len(g), 6), (t, q, k2, "own disks"))
        for x in early[t]:
            if "left out" in x: continue
            p, q = start[t] + x["from"], start[t] + x["to"]; sc = scale(t, p); g = [w for w in W if name[w] == t and fine[w] and p <= S.start[w] < q]; n = [w for w in W if name[w] == t and S.fail[w] and p <= S.flag[w] < q]; any5 = lambda w: any(v[:5].any() for v in X[w].values()); near(x["rules"]["any count"][0], sum(map(any5, g)) / len(g), (t, x["from"], "any count")); near(x["rules"]["any count"][1], sum(map(any5, n)), (t, x["from"], "any count found")); z = {w: score(w, sc) for w in W}
            c = [w for w in W if name[w] != t and at(w, p) and S.start[w] >= p - 120]
            if "limit of all other types" in x["rules"]: l = lim([z[w] for w in c], [float(S.weight[w]) for w in c]); near(x["rules"]["limit of all other types"][0], sum(call(z[w], l) for w in g) / len(g), (t, x["from"], "others"))
            if "limit of its own healthy disks so far" in x["rules"]:
                e = dt.date.fromordinal(p); cut = [p] + [y for y in near2(4 * e.year + (e.month - 1) // 3) if p < y < q] + [q]; s = 0
                for u, v in zip(cut, cut[1:]): own = [w for w in W if name[w] == t and at(w, u)]; l = lim([z[w] for w in own], [1] * len(own)); s += sum(call(z[w], l) for w in g if u <= S.start[w] < v)
                near(x["rules"]["limit of its own healthy disks so far"][0], s / len(g), (t, x["from"], "own so far"))
    print("types", len(R), "| fortnights of the first failures", {t: r["model"]["failures_with_a_fortnight"][str(k)] for t, r in R.items()}, "| the odd type: learned without its failures", round(odd[learned][0], 2), "with", round(odd[f"O, {k} failures"][0], 2), "| known answers", known, "| states", {r["model"]["state"] for r in R.values()}, "| limits of the same maker in", len(makers), "types | first days counted", sum("left out" not in x for r in early.values() for x in r), "| different from the plain loops:", len(bad), bad[:4]); shutil.rmtree(work, ignore_errors=True); return known and not bad
if __name__ == "__main__": ok = test(sys.argv[1]); print("PASS" if ok else "FAIL", "test_main"); sys.exit(not ok)
