#!/usr/bin/env python3
"""Checks the software: self test, tests with plain loops, sources, all numbers again from the stored rows, tables and figures. Less than a minute; the last part of the tests of the experiments needs polars and scikit-learn."""
import filecmp
import importlib
import importlib.util
import json
import os
import pkgutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
DONE = []


def check(name, good, more=""):
    DONE.append(bool(good))
    print(f"{'PASS' if good else 'FAIL'}  {name} {more}", flush=True)


def run(*cmd, cwd=ROOT, **more):
    return subprocess.run([sys.executable, "-B", *cmd], cwd=cwd, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **more))


def text(*p):
    with open(os.path.join(ROOT, *p), encoding="utf-8") as f:
        return f.read()


def last(r):
    return (r.stdout.strip().split("\n") or [""])[-1] + (r.stdout[-900:] + r.stderr[-700:] if r.returncode else "")


def near(a, b):
    """the same numbers, apart from the last digits of a floating point sum"""
    if isinstance(a, dict):
        return isinstance(b, dict) and sorted(a) == sorted(b) and all(near(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(near, a, b))
    if isinstance(a, float):
        return abs(a - b) <= 1e-8 * max(1.0, abs(a))
    return a == b


def main():
    r = run("-m", "odunc.selftest")
    check("self test", r.returncode == 0, last(r))
    r = run("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests")
    check("the package against its definition in plain loops, on readings that hypothesis draws", r.returncode == 0, last(r))
    r = run("sync_metadata.py", "--check")
    check("name, author, version and addresses are the same in all files", r.returncode == 0, last(r))
    import odunc as package
    names = [m.name for m in pkgutil.walk_packages(package.__path__, "odunc.") if not m.name.endswith(("selftest", "__main__"))]
    check("every module of the package can be loaded", all(importlib.import_module(n) for n in names), f"{len(names)} modules")
    r = run("recount_from_scores.py", "--quiet", cwd=os.path.join(ROOT, "study"))
    check("our numbers again from the stored scores and rows, by a second program", r.returncode == 0, last(r))
    N, S = json.loads(text("study", "data", "design.json")), json.loads(text("odunc", "borrowed.json"))["learned from"]
    note = json.loads(text("study", "results", "note.json"))
    check("the lent points come from the whole record", S["last day"] == note["last_day"] and S["failures"] <= note["failing"] and N["N"] == 7, f"{S['failures']:,} of {note['failing']:,} failures")
    check("the table of disk types in the package is the one of the results", text("odunc", "types.csv") == text("results_odunc", "tables", "types.csv") and len(package.measured()) == 24)
    with tempfile.TemporaryDirectory() as d:
        r = run("tables_from_results.py", d, cwd=os.path.join(ROOT, "study"))
        here = sorted(f for f in os.listdir(d) if f.endswith(".csv"))
        off = [f for f in here if not filecmp.cmp(os.path.join(d, f), os.path.join(ROOT, "results_odunc", "tables", f), shallow=False)]
        check("tables made again from the stored rows equal the stored ones", r.returncode == 0 and here == sorted(t["source"] for t in json.loads(text("results_odunc", "tables", "tables.json"))) and not off, f"{len(here)} tables {off or ''}{r.stderr[-500:]}")
        study = os.path.join(ROOT, "study")
        r = run("added_later/sensitivity.py", ".", os.path.join(d, "sensitivity"), cwd=study)
        again = r.returncode == 0 and near(json.loads(text("study", "results", "sensitivity", "analyses.json")), json.load(open(os.path.join(d, "sensitivity", "analyses.json"))))
        check("sensitivity of test 2 again from the stored scores", again, r.stderr[-500:])
        if importlib.util.find_spec("scipy"):
            r = run("added_later/sensitivity_recount.py", ".", "results/sensitivity/analyses.json", cwd=study)
            check("the same once more by a second program", r.returncode == 0, last(r)[:900])
        else:
            print("left out: the second count of the sensitivity analyses (pip install scipy)")
        r = run("added_later/limit_pairs.py", os.path.join(d, "limit_pairs.csv"), cwd=study)
        check("failures found by one rule minus another, with intervals, again from the stored rows", r.returncode == 0 and text("study", "results", "limit_pairs.csv") == open(os.path.join(d, "limit_pairs.csv"), encoding="utf-8").read(), r.stderr[-500:])
        r = run("export_odunc_tables.py", "--out", d)
        check("printed tables equal the stored ones", r.returncode == 0 and text("results_odunc", "tables", "tables.md") == open(os.path.join(d, "tables.md"), encoding="utf-8").read(), last(r))
        r = run("plot_odunc_figures.py", "--out", d)
        check("figure", r.returncode == 0 and os.path.getsize(os.path.join(d, "origins.png")) > 20000, last(r))
        if all(importlib.util.find_spec(x) for x in ("polars", "sklearn")):      # invented archives in the form of the public record, with known answers
            for t in ("count", "windows", "models", "choose", "main"):
                r = run(f"tests/test_{t}.py", os.path.join(d, t), cwd=os.path.join(ROOT, "study"))
                check(f"programs of the experiments on an invented record: {t}", r.returncode == 0, last(r)[:900])
        else:
            print("left out: the programs of the experiments on an invented record (pip install polars scikit-learn)")
    print(f"{sum(DONE)} of {len(DONE)} checks passed")
    return 0 if all(DONE) else 1


if __name__ == "__main__":
    sys.exit(main())
