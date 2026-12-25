"""Does the sealed run agree with the count of types that was made before? Checksums of the archives, days, the day of the 50th failure, the failures of the test year. Usage: compare_with_count.py count.json FOLDER_OF_THE_RUN (out) LOG CHECKSUMS.txt"""
import json, re, sys
C, O = json.load(open(sys.argv[1])), sys.argv[2]; N, J = json.load(open(O + "/note.json")), json.load(open(O + "/main.json")); T = {r["type"]: r for r in C["table"]}; k = str(J["design"]["k"]); ok = True
def say(what, good, more=""):
    global ok; ok &= bool(good); print("PASS" if good else "FAIL", what, more)
say("46 archives with the same size and SHA-256", len(N["archives"]) == 46 and sorted(map(tuple, N["archives"])) == sorted(map(tuple, C["archives"])))
say("same days, same three days not read", N["days"] == C["days"] and [d for d, _ in N["days_not_read"]] == [d for d, _ in C["days_not_read"]], [d for d, _ in N["days_not_read"]])
say("every type of the design has its results", set(J["types"]) == set(J["design"]["types"]) and all({"model", "limits"} <= set(r) for r in J["types"].values()) and set(J["first"]) == set(J["design"]["first"]), f"{len(J['types'])} and {len(J['first'])}")
say("day of the 50th failure as in the count", all(r["model"]["day_of_kth_failure"] == T[t]["failures"][k] for t, r in J["types"].items()))
bad = [(t, r["model"]["failures_tested"], T[t]["failures_in_the_365_days_after"][k]) for t, r in J["types"].items() if r["model"]["state"] != "open days cut out" and r["model"]["failures_tested"] != T[t]["failures_in_the_365_days_after"][k]]; say("failures of the test year as in the count", not bad, bad)
log = open(sys.argv[3]).read(); seal = {n: h for h, n in re.findall(r"([0-9a-f]{64})\s+(\S+)", open(sys.argv[4]).read())}; ran = {n: h for h, n in re.findall(r"([0-9a-f]{64})\s+(\S+\.(?:py|md|json|sh))", log)}; say("the program that ran is the sealed one", len(ran) >= 11 and all(seal.get(n) == h for n, h in ran.items()), f"{len(ran)} files")
say("fortnights kept and read back equal", "read back equal: True" in log); print("states:", {s: sorted(t for t, r in J["types"].items() if r["model"]["state"] == s) for s in {r["model"]["state"] for r in J["types"].values()}}); sys.exit(not ok)
