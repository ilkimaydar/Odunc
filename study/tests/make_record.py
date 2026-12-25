"""Made archives in the form of the public record: disk types that begin at different days, disks that fail after warning signs, one type with a sign of its own. The truth goes to truth.json.
Usage: make_record.py FOLDER SEED"""
import datetime as dt, json, os, sys, zipfile
import numpy as np
HEAD = "date,serial_number,model,capacity_bytes,failure,datacenter,smart_1_raw,smart_5_raw,smart_9_raw,smart_187_raw,smart_188_raw,smart_194_raw,smart_197_raw,smart_198_raw,smart_199_raw"
def make(out, seed=1, first="2023-07-01", days=550, scale=1.0, types=None, empty=(), odd=(), bare=(), early=()):
    """empty: days (numbers) whose table is an empty file; odd: days whose lines end with carriage returns; bare: days with the line of names only; early: (type, day) of disks that are there on the first day and fail on this day"""
    os.makedirs(out, exist_ok=True); rng = np.random.default_rng(seed); d0 = dt.date.fromisoformat(first)
    # name, first day, number of disks, days until all are there, share that fails, column of the sign, share of healthy disks with an old count
    T = types or [("ST4000DM000", -1, 260, 1, .35, 0, .25), ("HGST HUH721212ALN604", -1, 240, 1, .3, 3, .1), ("TOSHIBA MG07ACA14TA", -1, 220, 1, .3, 3, .02), ("ST12000NM0008", -1, 230, 1, .35, 0, .15), ("WDC WUH722222ALE6L4", 60, 250, 90, .4, 3, .0), ("WUH722222ALE6L4", 60, 10, 90, .4, 3, .0), ("TOSHIBA MG08ACA16TA", 30, 230, 60, .4, 5, .05), ("Seagate SSD", -1, 5, 1, 0, 0, 0)]
    ROWS, truth, s = [[] for _ in range(days)], {}, 0
    for name, start, n, ramp, share, sign, old in T:
        for i in range(int(n * scale)):
            s += 1; serial = f"S{s:07d}"; a = 0 if start < 0 else start + int(ramp * i / max(1, n * scale)); fails = rng.random() < share; L = int(rng.integers(a + 25, days - 1)) if fails and a + 26 < days - 1 else None; on = None if L is None or rng.random() < .25 else L - int(rng.integers(2, 30)); base = np.zeros(6, int); c = np.zeros(6, int)
            if rng.random() < old: base[sign] = int(rng.integers(1, 60))
            c += base; age = int(rng.integers(0, 30000)); gone = set(rng.integers(a, days, 3).tolist()); left = L if L is not None else days - 1
            for k in range(a, left + 1):
                if on is not None and k >= on: c[sign] += int(rng.integers(0, 9)) + (k == on)
                if k in gone and k != L: continue
                x = [str(v) for v in c]
                if not name.startswith("ST"): x[1] = x[2] = ""
                ROWS[k].append(f"{d0 + dt.timedelta(k)},{serial},{name},{250059350016 if 'SSD' in name else 4000787030016},{int(k == L)},sac0,7,{x[0]},{age + 24 * k},{x[1]},{x[2]},{28 + rng.integers(4)},{x[3]},{x[4]},{x[5]}")
            truth[serial] = {"model": name, "from": a, "fails": L, "sign_from": on}
    for name, L in early:
        s += 1; serial = f"S{s:07d}"; truth[serial] = {"model": name, "from": 0, "fails": L, "sign_from": None}
        for k in range(L + 1): ROWS[k].append(f"{d0 + dt.timedelta(k)},{serial},{name},4000787030016,{int(k == L)},sac0,7,0,{24 * k},,,28,0,0,0")
    Z = {}
    for k in range(days):
        d = d0 + dt.timedelta(k); q = f"data_Q{(d.month - 1) // 3 + 1}_{d.year}.zip"
        if q not in Z: Z[q] = zipfile.ZipFile(f"{out}/{q}", "w", zipfile.ZIP_DEFLATED)
        Z[q].writestr(f"{q[:-4]}/{d}.csv", "" if k in empty else ("\r" if k in odd else "\n").join([HEAD, *(() if k in bare else ROWS[k]), ""]))
    for z in Z.values(): z.writestr("__MACOSX/._x.csv", "x"); z.close()
    json.dump({"first": first, "days": days, "disks": truth}, open(f"{out}/truth.json", "w")); return sorted(Z, key=lambda q: (q[8:12], q[6])), len(truth)
if __name__ == "__main__": print(*make(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1))
