"""Can the two tests on the second operator be decided? Computed from the counts of its disks and from the results of the first study only; no outcome of the second operator is used.
H2b: each type gets the false calls (three quarters running, common and own limit) of a type of the first study drawn at random; to them comes the noise of its own numbers of disks: the limit rests on few disks (beta distribution), and the false calls are counted on few disks (binomial). World 1: as in the first study. World 2: half of the effect (on the log scale).
H1b: each failure gets the difference of calls (with own failures minus without) of a failure of a drawn type of the first study. World 1: as there. World 2: the mean moved to +6 points.
Usage: python power.py counts.json main.json_of_the_first_study      counts.json: {"h2b": [[family, [own disks by quarter], [tested disks by quarter]], ...], "h1b": [[family, failures], ...]}"""
import json, sys
import numpy as np
C, J = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])); T = [r for r in J["types"].values() if r["model"]["state"] != "partly seen"]; rng = np.random.default_rng(20261225); REP, IN, FLOOR = 4000, 400, .0005
Q = [np.array([[q["common"][0], q["own"][0]] for q in r["limits"]["quarters"]]) for r in T]; D = [np.array(r["model"]["calls_o"]) - np.array(r["model"]["calls_n"]) for r in T]
def boot(num, den, fam):
    """drawn values of sum(num) / sum(den) when families are drawn"""
    u = np.unique(fam, return_inverse=True)[1]; k = u.max() + 1; i = rng.integers(0, k, (IN, k)); return np.bincount(u, num, k)[i].sum(1) / np.bincount(u, den, k)[i].sum(1)
def h2(scale):
    held = 0; ratio = []
    fam = np.array([c[0] for c in C["h2b"]])
    for _ in range(REP):
        l = []
        for _, own, test in C["h2b"]:
            q = Q[rng.integers(len(Q))]; q = q[rng.integers(0, len(q) - 2):][:3] if len(q) >= 3 else q[rng.integers(0, len(q), 3)]; a, b = np.log(np.maximum(q[:, 0], FLOOR) / .01), np.log(np.maximum(q[:, 1], FLOOR) / .01); m = [[], []]
            for j, (n, k) in enumerate(zip(own, test)):
                if not n or not k: continue
                pc = min(.9, .01 * np.exp(scale * a[j])); po = min(.9, .01 * np.exp(b[j]) * rng.beta(max(n * .01, .5), n * .99) / .01)
                for x, p in ((0, pc), (1, po)): m[x].append(abs(np.log(max(rng.binomial(k, p) / k, FLOOR) / .01)))
            l.append(np.mean(m[0]) - np.mean(m[1]))
        l = np.array(l); s = boot(l, np.ones(len(l)), fam); held += np.quantile(s, .025) > 0; ratio.append(np.exp(l.mean()))
    return held / REP, np.quantile(ratio, [.1, .5, .9])
def h1(target):
    held = ref = 0; fam = np.array([c[0] for c in C["h1b"]]); n = np.array([c[1] for c in C["h1b"]]); mu = float(np.concatenate(D).mean()); shift = 0 if target is None else target - np.mean([d.mean() for d in D]); w = []
    for _ in range(REP):
        num = np.array([(rng.choice(D[rng.integers(len(D))], k).sum() + shift * k) if k else 0. for k in n]); s = boot(num, n.astype(float), fam); lo, hi = np.quantile(s[np.isfinite(s)], [.025, .975]); held += hi < .03; ref += lo > .03; w.append(hi - lo)
    return held / REP, ref / REP, float(np.median(w))
print("H2b:", len(C["h2b"]), "types in", len({c[0] for c in C["h2b"]}), "families"); [print(f"    {name}: ends as held with chance {a:.2f}; ratio seen {b[1]:.1f} (80 of 100 between {b[0]:.1f} and {b[2]:.1f})") for name, (a, b) in (("as in the first study", h2(1)), ("half of the effect", h2(.5)), ("no difference from the promise in the borrowed limit", h2(0)))]
print("H1b:", sum(c[1] for c in C["h1b"]), "failures in", len(C["h1b"]), "types and", len({c[0] for c in C["h1b"]}), "families"); [print(f"    {name}: held {a:.2f}, refuted {b:.2f}, interval {100 * w:.1f} points wide") for name, (a, b, w) in (("as in the first study", h1(None)), ("own failures worth six points", h1(.06)))]
