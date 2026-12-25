"""Turns the count of types and the choice of the settings into the settings of the sealed runs (design.json).
Usage: python -m newtype.design count.json CHOICE.json design.json N O TESTS     N, O: numbers of the chosen settings in settings.py; TESTS: h1,h2 or h2; further numbers of rivals in NT_RIVALS_N, NT_RIVALS_O"""
import json, os, sys
OPEN = ["2023-07-01", "2024-12-31"]
def build(count, pilot, n, o, tests, rivals_n, rivals_o):
    k = count["k"]; T = {r["type"]: r for r in count["table"]}; visible = lambda r: not r["there_on_the_first_day"] and r["day_of_500th_disk"] > count["first_day"]; filled = lambda r: min(r["filled"].values()) >= .9; tested = {r["type"] for r in pilot}
    return {"k": k, "ks": [5, 10, 20, k], "N": n, "O": o, "rivals_n": rivals_n, "rivals_o": rivals_o, "open": OPEN, "tests": tests, "types": {t: {"day": r["failures"][str(k)], "begin": r["day_of_500th_disk"], "days": {str(x): r["failures"][str(x)] for x in (5, 10, 20, k)}} for t, r in sorted(T.items()) if r["counts"][str(k)]},
            "begin": {t: r["day_of_500th_disk"] if visible(r) else None for t, r in sorted(T.items())}, "first": [t for t, r in sorted(T.items()) if visible(r) and filled(r)], "seen": sorted(tested), "in_the_open_months": sorted(t for t, r in T.items() if any(r["disks_at_the_end_of_each_quarter"].get(q, 0) >= 500 for q in ("2023Q3", "2023Q4", "2024Q1", "2024Q2", "2024Q3", "2024Q4")))}
if __name__ == "__main__":
    whole = lambda name: [int(x) for x in os.environ.get(name, "").split()]; d = build(json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6].split(","), whole("NT_RIVALS_N"), whole("NT_RIVALS_O")); json.dump(d, open(sys.argv[3], "w"), indent=1)
    print("k", d["k"], "| types", len(d["types"]), "| with a visible beginning", len(d["first"]), "| tested in the pilots", len(set(d["types"]) & set(d["seen"])), "| not in the open months", sorted(set(d["types"]) - set(d["in_the_open_months"])))
