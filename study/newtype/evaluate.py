"""Readings of the sealed runs as the design fixes them. Usage: python -m newtype.evaluate main.json FOLDER_FOR_TABLES
Unit: the disk type. Types of one family are drawn together, 4,000 times. H1: O minus N at k failures, bar of 3 points. H2: miss of the common limit divided by the miss of the own limit, bar of 1.
The verdicts rest on the types whose test year (H1) or quarters (H2) lie outside the open months; all types together are printed beside."""
import csv, json, os, sys
import numpy as np
DRAWS, BAR, FLOOR = 4000, .03, .0005
def means(d, f, seed=20261225):
    """means of the values d when families f are drawn with replacement"""
    rng = np.random.default_rng(seed); d = np.asarray(d, float); u = np.unique(f, return_inverse=True)[1]; s = np.bincount(u, d); n = np.bincount(u); i = rng.integers(0, len(n), (DRAWS, len(n))); return s[i].sum(1) / n[i].sum(1)
def interval(d, f, level=.95): b = means(d, f); return float(np.mean(d)), *(float(x) for x in np.quantile(b, [(1 - level) / 2, (1 + level) / 2]))
def verdict(d, f, bar, sign):
    """held: the whole interval lies on the wanted side of the bar (sign -1: below, +1: above). p: twice the share of drawn means on the other side."""
    b = means(d, f); p = lambda x: min(1.0, 2 * max(float(np.mean(x)), 1 / DRAWS)); return {"held": p(sign * (b - bar) <= 0), "refuted": p(sign * (b - bar) >= 0)}
def miss(x): x = np.array([v for v in x if v is not None], float); return float(np.exp(np.mean(np.abs(np.log(np.maximum(x, FLOOR) / .01))))) if len(x) else np.nan
def closed(q, opened):
    """is this quarter outside the open months?"""
    return not opened[0] <= q["first_day"] <= opened[1]
def table(R, G):
    """one row for each type"""
    o = []; k = f"O, {G['k']} failures"
    for t, r in sorted(R.items()):
        f, m, q = r["model"]["found"], r["model"], r["limits"]["quarters"]; c = [x for x in q if closed(x, G["open"])]; use = c if len(c) >= 2 else q; x = {"type": t, "family": r["family"], "maker": r["maker"], "day": G["types"][t]["day"], "begin": G["types"][t]["begin"], "state": m["state"], "seen": t in G["seen"], "failures": m["failures_tested"], "healthy": m["healthy_tested"], "N": f["N"][0], "O": f.get(k, [None])[0], "N_strict": f["N"][1], "O_strict": f.get(k, [None, None])[1], "quarters": len(use), "quarters_closed": len(c) >= 2}
        for name, key in (("common", "common"), ("own", "own")): x["miss_" + name] = miss([a[key][0] for a in use])
        x["miss_same"] = miss([a["same_quarter"] for a in use]); x["false_common"], x["false_own"] = (float(np.mean([a[key][0] for a in use])) if use else np.nan for key in ("common", "own")); n = sum(a["failures"] for a in use); x["found_common"], x["found_own"] = (sum(a[key][1] for a in use) / n if n else np.nan for key in ("common", "own"))
        x["false_for_each_right"] = m["healthy_fortnights_of_the_fleet"] * .01 / max(1e-9, m["failures_tested"] * f["N"][0]); o.append(x)
    return o
def main(path, folder):
    J = json.load(open(path)); G, R = J["design"], J["types"]; os.makedirs(folder, exist_ok=True); T = table(R, G); k = f"O, {G['k']} failures"; out = {}; pct = lambda c: "%+.1f [%+.1f, %+.1f]" % tuple(100 * x for x in c); H = [x for x in T if x["O"] is not None and x["state"] != "partly seen"]; d = np.array([x["O"] - x["N"] for x in H]); fam = [x["family"] for x in H]
    print(f"H1  {len(H)} types in {len(set(fam))} families; found by N {np.mean([x['N'] for x in H]):.3f}, by O {np.mean([x['O'] for x in H]):.3f}"); c = interval(d, fam); v1 = verdict(d, fam, BAR, -1); print("    O minus N, points:", pct(c), "| own failures at least five points better in", int((d >= .05).sum()), "types | p", {a: round(b, 4) for a, b in v1.items()}); out["h1"] = dict(zip(("mean", "low", "high"), c), types=len(H), families=len(set(fam)), five=int((d >= .05).sum()), n=float(np.mean([x["N"] for x in H])), o=float(np.mean([x["O"] for x in H])), p=v1)
    whole = [x for x in T if x["quarters"] >= 2 and x["miss_own"] == x["miss_own"]]; L = [x for x in whole if x["quarters_closed"]]; l = np.log([x["miss_common"] / x["miss_own"] for x in L]); g = [x["family"] for x in L]; e = tuple(np.exp(interval(l, g))); v2 = verdict(l, g, 0, 1); print(f"H2  {len(L)} types in {len(set(g))} families; common limit misses the promise by {np.exp(np.mean(np.log([x['miss_common'] for x in L]))):.2f}, own limit by {np.exp(np.mean(np.log([x['miss_own'] for x in L]))):.2f}, a limit of the same quarter by {np.exp(np.mean(np.log([x['miss_same'] for x in L]))):.2f}\n    ratio {e[0]:.2f} [{e[1]:.2f}, {e[2]:.2f}]; own limit nearer in {int((l > 0).sum())} | p", {a: round(b, 4) for a, b in v2.items()}); out["h2"] = dict(zip(("ratio", "low", "high"), e), types=len(L), nearer=int((l > 0).sum()), common=float(np.exp(np.mean(np.log([x["miss_common"] for x in L])))), own=float(np.exp(np.mean(np.log([x["miss_own"] for x in L])))), same=float(np.exp(np.mean(np.log([x["miss_same"] for x in L])))), p=v2)
    print("BESIDE H2: typical miss of a limit"); far = []
    def quarters(t): q = R[t]["limits"]["quarters"]; c = [x for x in q if closed(x, G["open"])]; return c if len(c) >= 2 else q
    for name, get in (("all other types", lambda a: a["common"][0]), ("other types of the same maker", lambda a: a["same maker"][0] if "same maker" in a else None), ("other types of the same family", lambda a: a["same family"][0] if "same family" in a else None), ("its own, quarter before", lambda a: a["own"][0]), ("its own, same quarter", lambda a: a["same_quarter"])):
        y = [(miss(v), miss([a["own"][0] for a in quarters(t)])) for t in sorted(x["type"] for x in L) if len(v := [get(a) for a in quarters(t) if get(a) is not None]) >= 2]
        if y: far.append({"limit_from": name, "own_disks": "", "types": len(y), "miss": float(np.exp(np.mean(np.log([a for a, _ in y])))), "miss_of_its_own_limit": float(np.exp(np.mean(np.log([b for _, b in y]))))}); print(f"    {name:32s} {far[-1]['miss']:5.2f} | its own limit in the same types {far[-1]['miss_of_its_own_limit']:.2f} ({len(y)} types)")
    size = sorted({int(n) for r in R.values() for a in r["limits"]["quarters"] for n in a["by_number"]}); full = [t for t in sorted(x["type"] for x in L) if all(str(n) in a["by_number"] for a in quarters(t) for n in size)]
    for n in size:
        y = [np.mean([np.abs(np.log(np.maximum(a["by_number"][str(n)], FLOOR) / .01)).mean() for a in quarters(t)]) for t in full]; w = [np.mean(np.abs(np.log(np.maximum(a["by_number"][str(n)], FLOOR) / .01)) <= np.log(1.5)) for t in full for a in quarters(t)]
        if y: far.append({"limit_from": "its own, quarter before", "own_disks": n, "types": len(y), "miss": float(np.exp(np.mean(y))), "miss_of_its_own_limit": "", "within_1.5": float(np.mean(w))}); print(f"    from {n:5d} of its own healthy disks {far[-1]['miss']:5.2f} | within a factor of 1.5 in {far[-1]['within_1.5']:.2f} of the quarters ({len(y)} types with all sizes)")
    # Holm over the tests that the design names
    P = sorted(((v[w], h, w) for h, v in (("h1", v1), ("h2", v2)) if h in G["tests"] for w in ("held", "refuted")), key=lambda x: x[0]); state = {h: "open" for h in G["tests"]}; first = {}
    for h in G["tests"]: first[h] = min(x for x in P if x[1] == h)
    worst = 0
    for i, h in enumerate(sorted(first, key=lambda h: first[h][0])): worst = max(worst, min(1, first[h][0] * (len(first) - i))); state[h] = first[h][2] if worst <= .05 else "open"; out[h]["p_holm"] = worst
    for h in ("h1", "h2"): out[h]["verdict"] = state.get(h, "estimate without a verdict"); print(f"    {h.upper()}: {out[h]['verdict']}", "| p after Holm", out[h].get("p_holm"))
    e = tuple(np.exp(interval(np.log([x["miss_common"] / x["miss_own"] for x in whole]), [x["family"] for x in whole]))); out["h2"]["all_types"] = dict(zip(("ratio", "low", "high"), e), types=len(whole)); print(f"BESIDE H2: all types, with those tested in the open months: ratio {e[0]:.2f} [{e[1]:.2f}, {e[2]:.2f}] over {len(whole)} types")
    for m in sorted({x["maker"] for x in L}):
        y = [x for x in L if x["maker"] != m]
        if len({x["family"] for x in y}) >= 2: e = tuple(np.exp(interval(np.log([x["miss_common"] / x["miss_own"] for x in y]), [x["family"] for x in y]))); out["h2"]["without " + m] = dict(zip(("ratio", "low", "high"), e), types=len(y)); print(f"    without {m:10s} {e[0]:.2f} [{e[1]:.2f}, {e[2]:.2f}] over {len(y)} types")
    print("BESIDE H1"); beside = {}; line0 = lambda x: x["state"] != "partly seen"
    def line(name, keep, a=k, b="N"):
        y = [(R[x["type"]]["model"]["found"][a][0] - R[x["type"]]["model"]["found"][b][0], x["family"]) for x in T if keep(x) and a in R[x["type"]]["model"]["found"]]
        if len({f for _, f in y}) >= 2: c = interval([v for v, _ in y], [f for _, f in y]); beside[name] = dict(zip(("mean", "low", "high"), c), types=len(y)); print(f"    {name:52s} {pct(c)} over {len(y)} types")
    line("all types, with those tested in the open months", lambda x: True); line("test year without a single open day", lambda x: x["state"] == "closed")
    for m in sorted({x["maker"] for x in T}): line("without " + m, lambda x: line0(x) and x["maker"] != m)
    line("types tested in the pilots", lambda x: line0(x) and x["seen"]); line("types not tested in the pilots", lambda x: line0(x) and not x["seen"]); there = set(G["in_the_open_months"]); line("types that the open months do not hold at all", lambda x: line0(x) and x["type"] not in there)
    for w in ("family", "maker"): line(f"lenders without the {w} of the type, both sides", line0, f"{k}, lenders without its {w}", f"N, lenders without its {w}"); line(f"N with lenders without its {w}, minus N", line0, f"N, lenders without its {w}")
    for a in G["ks"]: line(f"O with {a} failures minus N", line0, f"O, {a} failures")
    y = [(x["O_strict"] - x["N_strict"], x["family"]) for x in T if line0(x) and x["O_strict"] is not None and x["N_strict"] is not None]
    if len({f for _, f in y}) >= 2: c = interval(*zip(*y)); beside["one of 1,000"] = dict(zip(("mean", "low", "high"), c), types=len(y)); print(f"    {'one false call per 1,000 healthy fortnights':52s} {pct(c)} over {len(y)} types; N finds {np.mean([x['N_strict'] for x in T if line0(x) and x['N_strict'] is not None]):.3f}")
    out["beside"] = beside; print("RIVALS: failures of its own used, mean share found, difference to N, points"); names = [n for n in next(iter(R.values()))["model"]["found"] if "lenders without" not in n]; riv = []
    for n in names:
        y = [(r["model"]["found"][n][0], r["model"]["found"]["N"][0], r["family"]) for r in R.values() if n in r["model"]["found"] and r["model"]["state"] != "partly seen"]; c = interval([a - b for a, b, _ in y], [f for *_, f in y]) if n != "N" else (0, 0, 0); riv.append({"method": n.split(",")[0] if n.endswith("failures") else n, "failures": int(n.split()[-2]) if n.endswith("failures") else 0, "types": len(y), "found": float(np.mean([a for a, *_ in y])), "minus_N": c[0], "low": c[1], "high": c[2]})
    for r in sorted(riv, key=lambda r: -r["found"]): print(f"    {r['method']:40s} {r['failures']:3d} {r['found']:.3f} | {pct((r['minus_N'], r['low'], r['high']))} | {r['types']} types")
    print("FIRST DAYS: rule | found / failures | false calls, mean over types (types)"); days = []; RULES = ("any count", "limit of all other types", "limit of other types in their first year", "limit of its own healthy disks so far"); FIRST = J["first"]
    for i, a in enumerate((1, 30, 90, 180, 365)):
        there = {rule: {t for t, r in FIRST.items() if len(r) > i and rule in r[i]["rules"]} for rule in RULES}; same = set.intersection(*[v for v in there.values() if v]) if any(there.values()) else set()
        for which in ("every type", "same types"):
            for rule in RULES:
                y = [(FIRST[t][i]["rules"][rule], FIRST[t][i]["failures"]) for t in sorted(there[rule] if which == "every type" else there[rule] & same)]
                if y: s, n = sum(v[1] for v, _ in y), sum(m for _, m in y); f = [v[0] for v, _ in y]; days.append({"day": a, "set": which, "rule": rule, "types": len(y), "failures": n, "found": s / n if n else None, "false_calls_mean": float(np.mean(f)), "false_calls_median": float(np.median(f)), "false_calls_low": min(f), "false_calls_high": max(f), "miss": miss(f)}); print(f"    day {a:3d} {which:10s} {rule:42s} {s:7.1f} / {n:5d} = {s / max(1, n):.3f} | {100 * days[-1]['false_calls_mean']:6.2f} percent ({len(y)}), typical miss {days[-1]['miss']:.1f}")
    print("AGE OF A LIMIT: quarters since it was set | set once, every year, every quarter: false calls in percent, mean over types"); age = []
    for q in range(12):
        y = np.array([r["limits"]["age"][q] for r in R.values() if len(r["limits"]["age"]) > q], float)
        if len(y): age.append({"quarter": q + 1, "types": len(y), **dict(zip(("once", "yearly", "quarterly"), (float(v) for v in y.mean(0))))}); print(f"    {q + 1:2d}  {len(y):2d} types | " + "  ".join(f"{100 * v:5.2f}" for v in y.mean(0)))
    s = {w: (sum(r["model"]["sample"][w][0] for r in R.values()), sum(r["model"]["sample"][w][0] * (r["model"]["sample"][w][1] or 0) for r in R.values())) for w in ("silent", "full")}; print("FAILURES WITH A DAY WITHOUT A REPORT:", {w: (n, round(f / max(1, n), 3)) for w, (n, f) in s.items()}, "| false calls for each right one, median over types", round(float(np.median([x["false_for_each_right"] for x in T])), 1)); out["silent"] = {w: {"failures": n, "found": f / max(1, n)} for w, (n, f) in s.items()}; out["false_for_each_right_median"] = float(np.median([x["false_for_each_right"] for x in T]))
    def put(name, rows):
        with open(f"{folder}/{name}.csv", "w", newline="") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    put("types", T); put("rivals", riv); put("first_days", days); put("age_of_a_limit", age); put("limits", [{**dict.fromkeys(("limit_from", "own_disks", "types", "miss", "miss_of_its_own_limit", "within_1.5"), ""), **r} for r in far]); put("curve", [{"type": t, "failures": a, "found": r["model"]["found"]["N" if a == 0 else f"O, {a} failures"][0]} for t, r in sorted(R.items()) for a in [0, *G["ks"]] if a == 0 or f"O, {a} failures" in r["model"]["found"]]); json.dump(out, open(folder + "/verdicts.json", "w"), indent=1); return out
if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
