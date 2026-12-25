"""Learns the weights that the package lends: the same recipe as the borrowed model of the tests (setting N of design.json, ridge regression with the strongest penalty), but from
the failures and healthy fortnights of all disk types up to the last day of the record. In the tests the type itself was always left out; a user has another type, so nothing has to be left out here.
Usage: python make_borrowed.py FOLDER_WITH_THE_FORTNIGHTS design.json borrowed.json"""
import datetime as dt, json, os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
import numpy as np
from newtype import main as M
from newtype.settings import N, fit_n


def main(folder, design, out):
    M.load(folder, json.load(open(design))); S, G = M.S, M.G; day = int(S.last); everybody = np.ones(len(S.type), bool)
    F, H, scale, failing, healthy = M.lent(day, everybody); m = fit_n(N[G["N"]], F, H, scale); f, h = M.lenders_known(day, everybody)
    names = ["5", "187", "188", "197", "198", "199"]; r = {"columns": names + ["rise of " + n for n in names], "mean": np.round(scale[0], 9).tolist(), "spread": np.round(scale[1], 9).tolist(), "weight": np.round(m.b, 9).tolist(),
        "learned from": {"failures": failing, "healthy fortnights": healthy, "disk types": len(set(S.type[f].tolist()) | set(S.type[h].tolist())), "last day": str(dt.date.fromordinal(day)), "source": "Backblaze Drive Stats"}}
    json.dump(r, open(out, "w"), indent=1); print(json.dumps(r, indent=0))


if __name__ == "__main__": main(*sys.argv[1:4])
