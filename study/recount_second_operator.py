"""Every number of the second operator once more, from the stored scores (results/scores_second_operator.npz) and the numbers of disks (results/second_operator). recount_from_scores.py prints them with all others.
Limits are set on the stored scores of healthy windows, windows above them are counted, ties by lot. It shares no code with second_operator/judge.py; only the way in which whole families are drawn (4,000 draws, seed
20261225) and the four decimals of a stored call are the same, because the numbers depend on them. All keys begin with "second.".
Scores: "before" ridge regression on the first operator's disks up to February 2017, "whole" the same on his whole record (the points of the package), "equal" equal weights, "errors" number of the five error counters above zero."""
import math

import numpy as np

from recount_from_scores import AIM, FLOOR, called, limit, load, miss, path

OWN, FIRST, OTHER, WHOLE = "its own disks, quarter before", "first operator, quarter before", "other types of the second operator", "whole record of the first operator"
RULES = {OWN: ("before", "own"), FIRST: ("before", "first"), "first operator, February 2017": ("before", "once"), OTHER: ("before", "others"), "equal weights, its own disks": ("equal", "own"),
         WHOLE + ", its own disks": ("whole", "own"), WHOLE + ", his limit": ("whole", "first"), "first error": ("errors", "none")}
SAY = {"any error count": ("first error", False), "limit of the first operator": (FIRST, False), "limit of the first operator, never renewed": ("first operator, February 2017", False), "limit of its other types": (OTHER, False),
       "own limit": (OWN, False), "own limit, none at the limit": (OWN, True), "own limit, equal weights": ("equal weights, its own disks", False)}
BORROWED, BOTH = "first operator before March 2017, ridge regression (N)", "both operators, trees (O)"
PARTS = {"both half-years, each judged with own failures of the other": (0, 1), "in the order of time: second half-year, own failures of the first": (1,), "first half-year, own failures of the second": (0,)}


def drawn(families):
    """sums over whole families that are drawn with replacement"""
    names, u = np.unique(families, return_inverse=True)
    i = np.random.default_rng(20261225).integers(0, len(names), (4000, len(names)))
    return lambda v: np.bincount(u, v, len(names))[i].sum(1)


def ends(b):
    b = b[np.isfinite(b)]
    return float(np.quantile(b, .025)), float(np.quantile(b, .975))


def wrong(b, bar, sign):
    """twice the share of the draws on the wrong side of the bar: for 'held' and for 'refuted'"""
    b = b[np.isfinite(b)]
    return [min(1.0, 2 * max(float(np.mean(sign * s * (b - bar) <= 0)), 1 / 4000)) for s in (1, -1)]


class Operator:
    def __init__(self):
        self.Z, self.R = np.load(path("results", "scores_second_operator.npz")), load("results", "second_operator", "result2.json")
        self.T = {}                                                          # type -> rule -> one line for each quarter: called healthy share, the same without lot, failures called, without lot, failures
        for t, r in self.R["types"].items():
            q = [x["quarter"] for x in r["quarters"] if f"{t}/quarter{x['quarter']}/others" in self.Z.files]
            if len(q) >= 2:
                self.T[t] = {k: [self.line(t, i, *v) for i in q] for k, v in RULES.items()} | {"quarters": q}
        self.family = {t: self.R["types"][t]["family"] for t in self.R["types"]}

    def bar(self, t, q, w, how):
        Z, k = self.Z, f"{t}/quarter{q}"
        if how == "own":
            return limit(Z[f"{k}/{w}/sets"], Z[f"{k}/{w}/sets_number"], AIM)
        if how == "others":
            return limit(Z[k + "/others"], Z[k + "/others_weight"].astype(float), AIM, float(Z[k + "/others_rest"][0]))
        return (0.0, 0.0) if how == "none" else tuple(Z[f"limits/{w}"][q if how == "first" else 0])

    def line(self, t, q, w, how):
        Z, k, lim = self.Z, f"{t}/quarter{q}/{w}", self.bar(t, q, w, how)
        h, n, f = Z[k + "/healthy"], Z[k + "/healthy_number"], Z[k + "/failures"]
        return called(h, lim, n) / n.sum(), float(n[h > lim[0]].sum()) / n.sum(), called(f, lim), float((f > lim[0]).sum()), len(f)

    def rates(self, rule, sure=False):
        """false alarms per window, mean over the quarters of each type, and failures found and to be found"""
        a, b = (1, 3) if sure else (0, 2)
        L = [self.T[t][rule] for t in self.T]
        return np.array([np.mean([x[a] for x in v]) for v in L]), np.array([sum(x[b] for x in v) for v in L]), np.array([sum(x[4] for x in v) for v in L], float), np.array([miss([x[a] for x in v]) for v in L])

    def calls(self, t, half):
        """model -> four decimals of the call of every failure of this half-year, at the limit of one in a hundred healthy windows of the same half-year"""
        Z, out = self.Z, {}
        for j, m in enumerate(Z["models"].tolist()):
            p = f"{t}/half{half}/{j}"
            if p + "/failures" not in Z.files:
                return None
            v, a = limit(Z[p + "/healthy"], Z[p + "/healthy_number"], AIM, float(Z[p + "/healthy_rest"][0]))
            f = Z[p + "/failures"]
            out[m] = np.round((f > v) + a * (f == v), 4)
            if m.startswith("number of"):
                out["first error, no limit"] = (f > 0).astype(float)
        return out


def second():
    S, C, note, got = Operator(), load("results", "second_operator", "count.json"), load("results", "second_operator", "note.json"), {}
    T, fam = S.T, [S.family[t] for t in S.T]
    s = drawn(fam)
    one = s(np.ones(len(T)))

    # ---- the limit
    p = {}
    for name, a, b, sure in (("h2b", FIRST, OWN, False), ("h2b without lot", FIRST, OWN, True), ("h2b, limit of February 2017", "first operator, February 2017", OWN, False),
                             ("h2b, model and limits of the whole record", WHOLE + ", his limit", WHOLE + ", its own disks", False), ("other types of the second operator against own", OTHER, OWN, False)):
        x = np.log(S.rates(a, sure)[3] / S.rates(b, sure)[3])
        d = s(x) / one
        lo, hi = ends(d)
        got.update({f"{name}.{k}": v for k, v in (("ratio", math.exp(x.mean())), ("low", math.exp(lo)), ("high", math.exp(hi)), ("types", len(x)), ("families", len(set(fam))), ("nearer", int((x > 0).sum())))})
        if name == "h2b":
            p["h2b"] = wrong(d, 0, 1)
    nf = S.rates(OWN)[2]
    for k in RULES:
        f, h, _, m = S.rates(k)
        u, hs, _, w = S.rates(k, True)
        lo, hi = ends(s(np.log(m)) / one)
        a, b = ends(s(h) / s(nf))
        got.update({f"rule.{k}.{n}": v for n, v in (("miss", math.exp(np.log(m).mean())), ("miss_low", math.exp(lo)), ("miss_high", math.exp(hi)), ("miss_without_lot", math.exp(np.log(w).mean())), ("false_mean", 100 * f.mean()), ("false_low", 100 * f.min()), ("false_high", 100 * f.max()),
                                                    ("by_lot", (f - u).sum() / f.sum()), ("types_above", int((f > .015).sum())), ("types_below", int((f < .0067).sum())), ("found", 100 * h.sum() / nf.sum()), ("found_low", 100 * a), ("found_high", 100 * b), ("found_without_lot", 100 * hs.sum() / nf.sum()))})
    got["h2b.limit_of_the_same_quarter.miss"] = math.exp(np.mean([math.log(miss([x["same_quarter"] for x in S.R["types"][t]["quarters"] if "same_quarter" in x])) for t in T]))      # one draw of halves, from the run
    wd = np.array([t.startswith("WD") for t in T])
    f, u = S.rates(OWN)[0], S.rates(OWN, True)[0]
    got["h2b.alarms_by_lot_in_the_WD_types"] = 100 * (f - u)[wd].sum() / f[wd].sum()
    for name in SAY:
        got.update({f"rule.{name}.{k}": v for k, v in table_line(S, C, *SAY[name]).items()})
    for name, a, b in (("own limit minus limit of the first operator", OWN, FIRST), ("own limit minus any error count", OWN, "first error"), ("limit of the first operator minus any error count", FIRST, "first error")):
        d = S.rates(a)[1] - S.rates(b)[1]
        lo, hi = ends(s(d) / s(nf))
        got.update({f"found, {name}.{k}": 100 * v for k, v in (("points", d.sum() / nf.sum()), ("low", lo), ("high", hi))})

    # ---- the score
    Y = [(t, S.family[t], h, c, x["scanned_again"]) for t, r in S.R["types"].items() for h, x in ((x["half"], x) for x in r["halves"]) for c in [S.calls(t, h)] if c is not None]
    for part, halves in PARTS.items():
        y = [r for r in Y if r[2] in halves]
        s_, n = drawn([r[1] for r in y]), np.array([len(r[3][BORROWED]) for r in y], float)
        N, base = s_(n), np.array([r[3][BORROWED].sum() for r in y])
        for m in y[0][3]:
            c = np.array([r[3][m].sum() for r in y])
            lo, hi = ends(s_(c) / N)
            got.update({f"model.{part}.{m}.{k}": 100 * v for k, v in (("found", c.sum() / n.sum()), ("found_low", lo), ("found_high", hi))})
            if m != "first error, no limit":
                lo, hi = ends((s_(c) - s_(base)) / N)
                got.update({f"model.{part}.{m}.{k}": 100 * v for k, v in (("minus_N", (c.sum() - base.sum()) / n.sum()), ("low", lo), ("high", hi))})
            if m == BOTH:
                key = "h1b" if len(halves) == 2 else "h1b, " + part
                got.update({f"{key}.{k}": v for k, v in (("points", 100 * (c.sum() - base.sum()) / n.sum()), ("low", 100 * lo), ("high", 100 * hi), ("failures", int(n.sum())), ("types", len({r[0] for r in y})), ("families", len({r[1] for r in y})))})
                if key == "h1b":
                    p["h1b"] = wrong((s_(c) - s_(base)) / N, .03, -1)
        for word, w in (("never scanned again after their day in the list", 0), ("scanned again", 1)):
            i = [np.array(r[4]) == w for r in y]
            k = sum(int(x.sum()) for x in i)
            got[f"by_scans_after.{part} | {word}"] = [k, *(100 * sum(r[3][m][x].sum() for r, x in zip(y, i)) / max(1, k) for m in (BORROWED, BOTH))]
    order, worst = sorted(p, key=lambda h: min(p[h])), 0.0                    # Holm: the smaller one twice, the larger one at least as large
    for m, h in enumerate(order):
        worst = max(worst, min(1.0, min(p[h]) * (len(order) - m)))
        got.update({f"{h}.p_holm": worst, f"{h}.verdict": ("held", "refuted")[p[h].index(min(p[h]))] if worst <= .05 else "open"})
    # ---- signs: a window without any counter above zero has the lowest score, one without a scan has none
    y = [r for r in Y]
    f = np.concatenate([S.Z[f"{r[0]}/half{r[2]}/0/failures"] for r in y])
    seen = f[np.isfinite(f)]
    more, less = (sum(int((r[3][a] - r[3][b] > .5).sum()) for r in y) for a, b in ((BOTH, BORROWED), (BORROWED, BOTH)))
    got.update({"signs.failures": len(f), "signs.without_a_scan": len(f) - len(seen), "signs.share_with_a_sign": 100 * float((seen > seen.min()).mean()), "signs.found_only_with_own_failures": more, "signs.found_only_by_the_borrowed_score": less})
    for r in S.R["learned_from"]:
        got[f"h1b.own_failures_learned_from.{('first', 'second')[r['tested']]}_half_year_judged"] = r["own_failures"]

    # ---- the record
    got.update({"sata." + k: note[k] for k in ("types", "disks", "offline_disks", "fortnights", "failing", "failing_without_a_scan", "failing_scanned_again_later")} | {"sata.scan_days_in_a_fortnight." + k: v for k, v in note["scan_days_in_a_fortnight"].items()})
    sata = [t for t in C["types"] if t["class"] == "SATA_HD"]
    of = lambda start, k: sum(t[k] for t in sata if t["type"].startswith(start))      # noqa: E731
    got.update({"record." + k: v for k, v in C["scans"].items() if k != "classes"} | {"record.sata_disks": C["scans"]["classes"]["SATA_HD"], "record.sas_disks": C["scans"]["classes"]["SAS_HD"], "record.ssd_disks": C["scans"]["classes"]["SATA_SSD"]})
    got.update({"record.offline_disks": C["offline"]["disks"], "record.offline_scanned_again": C["offline"]["scanned later"], "record.offline_sata": of("", "offline"), "record.sata_disks_of_WD": of("WDC", "disks"), "record.offline_sata_of_WD": of("WDC", "offline"), "record.sata_disks_of_Seagate": of("ST", "disks"),
                "record.offline_sata_of_Seagate": of("ST", "offline"), "record.offline_sata_of_Seagate_expected_at_the_rate_of_WD": of("WDC", "offline") / of("WDC", "scan_days") * of("ST", "scan_days")})
    return {"second." + k: v for k, v in got.items()}


def table_line(S, C, rule, sure=False):
    """what a rule gives the operator: false alarms of the middle, lowest and highest type, and how many come with each right one"""
    f, h, nf, m = S.rates(rule, sure)
    loose = S.rates(rule)[0]
    alarms = sum(x[1 if sure else 0] * C["in service"][t][q] * 91.25 / 14 for t in S.T for q, x in zip(S.T[t]["quarters"], S.T[t][rule]))      # windows in service, for the length of a quarter
    return {"types": len(f), "failures": int(nf.sum()), "found": 100 * h.sum() / nf.sum(), "median": 100 * float(np.median(f)), "low": 100 * f.min(), "high": 100 * f.max(), "below_half": int((f < .005).sum()), "near": int(((f >= .005) & (f <= .02)).sum()), "above_twice": int((f > .02).sum()),
            "miss": math.exp(np.log(m).mean()), "by_lot": 0.0 if sure else 100 * (loose - S.rates(rule, True)[0]).sum() / loose.sum(), "false_for_each_right": alarms / h.sum()}


assert FLOOR < AIM
