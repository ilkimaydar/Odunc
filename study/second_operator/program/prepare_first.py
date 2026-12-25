"""What the second operator takes over from the first (Backblaze Drive Stats): models, spreads and limits, computed from the packed fortnights of the first study and from nothing else.
  before   everything known on 28 February 2017, the day before the second operator's record begins
  all      the whole record to September 2026
Models: ridge regression with the setting of the first study (penalty of 100 for each failing fortnight) and equal weights. Limits: one of 100 healthy fortnights, each disk type weighted by its disks in service, from the three months before each quarter of the second record.
Usage: prepare_first.py PACK_OF_THE_FIRST_STUDY OUT.npz"""
import datetime as dt, json, sys
import numpy as np
from newtype.models import Fortnights, called, equal, limit, ridge, spread
from newtype.pack import read
from newtype.settings import N, fit_n
QUARTERS = ["2016-12-01", "2017-03-01", "2017-06-01", "2017-09-01", "2017-12-01"]; num = lambda s: dt.date.fromisoformat(s).toordinal()
def main(pack, out):
    S = read(pack); before = num("2017-02-28"); keep, note = {}, {}
    for name, day in (("before", before), ("all", S.last)):
        f, h = np.flatnonzero((S.fail == 1) & (S.flag <= day) & (S.rows > 0)), np.flatnonzero(S.healthy(day)); F, H = S.table(f), S.table(h); sc = spread(*H); m = fit_n(N[7], F, H, sc); keep.update({f"{name}_mean": sc[0], f"{name}_sd": sc[1], f"{name}_ridge": m.b}); note[name] = {"failures": len(f), "healthy": len(h), "types": sorted({S.types[t] for t in S.type[f]} | {S.types[t] for t in S.type[h]}), "setting": str(N[7])}
        if name == "before": keep.update(F_rows=F[0], F_weights=F[1], H_rows=H[0], H_weights=H[1])
        for kind, model in (("ridge", m), ("equal", equal(sc))):
            z = S.scores(model, 0, len(S.type)); L = []
            for a, b in zip(QUARTERS, QUARTERS[1:]):
                i = np.flatnonzero(S.healthy(num(b)) & (S.start >= num(a))); l = limit(z[i], .01, S.weight[i]); L.append(l); note.setdefault("limits", {})[f"{name} {kind} {a}"] = {"healthy_fortnights": len(i), "types": int(len(set(S.type[i]))), "limit": l}
            keep[f"{name}_{kind}_limits"] = np.array(L)
    keep["quarters"] = np.array(QUARTERS); np.savez_compressed(out, **keep); json.dump(note, open(out.replace(".npz", ".json"), "w"), indent=0); print(json.dumps(note)[:1800]); print("rows of the failures", keep["F_rows"].shape, "of the healthy", keep["H_rows"].shape)
if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
