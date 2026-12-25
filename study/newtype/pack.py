"""Writes and reads the fortnights of a run in one small folder, so that everything behind them can be computed again without the archives."""
import json, os
import numpy as np
from .models import Fortnights, given
def write(S, folder):
    """All fortnights in small files; within a fortnight the differences from day to day are stored."""
    os.makedirs(folder, exist_ok=True); X = S.X.astype(np.int16); first = np.zeros(len(X), bool); first[S.ptr[:-1][S.stored > 0]] = True; dX = X.copy(); dX[1:] -= X[:-1]; dX[first] = X[first]
    np.save(f"{folder}/x.npy", (dX % 256).astype(np.uint8).T.copy()); np.save(f"{folder}/pos.npy", S.pos); np.save(f"{folder}/rows.npy", S.rows); np.save(f"{folder}/stored.npy", S.stored); np.save(f"{folder}/start.npy", np.diff(S.start, prepend=0)); np.save(f"{folder}/flag.npy", np.where(S.flag > 0, S.flag - S.start + 16000, 0).astype(np.int16)); np.save(f"{folder}/fail.npy", S.fail); np.save(f"{folder}/type.npy", S.type.astype(np.uint8)); np.save(f"{folder}/weight.npy", S.weight); json.dump({"types": S.types, "days": [int(S.days.min()), int(S.days.max())], "missing_days": sorted(set(range(int(S.days.min()), int(S.days.max()) + 1)) - set(S.days.tolist()))}, open(f"{folder}/pack.json", "w"))
def read(folder):
    s = Fortnights.__new__(Fortnights); a = lambda n: np.load(f"{folder}/{n}.npy"); note = json.load(open(folder + "/pack.json")); s.types = note["types"]; s.type, s.fail, s.rows, s.stored, s.pos, s.weight = (a(n) for n in ("type", "fail", "rows", "stored", "pos", "weight")); s.type = s.type.astype(np.int16); s.start = np.cumsum(a("start")).astype(np.int32); f = a("flag"); s.flag = np.where(f != 0, f.astype(np.int32) - 16000 + s.start, 0).astype(np.int32)
    s.ptr = np.r_[0, np.cumsum(s.stored, dtype=np.int64)]; d = a("x").T; first = s.ptr[:-1][s.stored > 0]; X = np.cumsum(d, axis=0, dtype=np.uint32); base = X[first] - d[first]; X -= np.repeat(base, s.stored[s.stored > 0], axis=0); s.X = (X % 256).astype(np.uint8); s.last = note["days"][1]; s.days = np.setdiff1d(np.arange(note["days"][0], s.last + 1), np.array(note.get("missing_days", []), int)); s.end = s.start + 13; s.given = given(s.days, s.start); return s
def same(a, b):
    """are two sets of fortnights equal?"""
    return a.types == b.types and a.last == b.last and all(np.array_equal(getattr(a, n), getattr(b, n)) for n in ("type", "fail", "rows", "stored", "pos", "start", "flag", "X", "weight", "given"))
if __name__ == "__main__":
    import sys; S = Fortnights(sys.argv[1] + "/fortnights.npz"); write(S, sys.argv[2]); print("fortnights kept:", len(S.type), "read back equal:", same(S, read(sys.argv[2])))
