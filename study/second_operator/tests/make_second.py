"""A made record in the form of the second operator: three tables (scans, SMART values one line each, offline disks). Usage: make_second.py FOLDER SEED"""
import datetime as dt, json, os, sys
import numpy as np
# type, class, disks, share that goes offline, share of healthy disks with an old count, column of the old count
T = [("WDC WD4000FYYZ-01UL1B2", "SATA_HD", 420, .12, .02, 0), ("WDC WD2004FBYZ-01YCBB1", "SATA_HD", 380, .12, .10, 5), ("HUS726040ALE610", "SATA_HD", 360, .10, .0, 0), ("ST4000NM0033-9ZM170", "SATA_HD", 340, .0, .25, 2), ("WDC WD1003FBYZ-010FB0", "SATA_HD", 60, .1, .0, 0), ("HUS726040AL5210", "SAS_HD", 90, .1, .0, 0), ("SSDSC2BB480G4", "SATA_SSD", 40, .1, .0, 0)]
SIGNS = (0, 3)                 # columns in which a sign may stand before a disk goes offline
def make(out, seed=1, days=365, gap=.05):
    os.makedirs(out, exist_ok=True); rng = np.random.default_rng(seed); d0 = dt.date(2017, 3, 1); base, par, off, truth, s = [], [], [], {}, 0
    for name, cl, n, share, old, col in T:
        for i in range(n):
            s += 1; sn = f"Z{s:06d}X"; a = 0 if rng.random() < .8 else int(rng.integers(0, 200)); L = int(rng.integers(a + 20, days)) if rng.random() < share and a + 21 < days else None; c = np.zeros(6, int); on = None if L is None or rng.random() < .3 else L - int(rng.integers(2, 25)); sign = int(rng.choice(SIGNS))
            if rng.random() < old: c[col] = int(rng.integers(1, 50))
            seen = {}
            for k in range(a, L if L is not None else days):
                if on is not None and k >= on: c[sign] += int(rng.integers(0, 7)) + (k == on)
                if rng.random() < gap: continue
                t = f"{d0 + dt.timedelta(k)} {rng.integers(0, 10):02d}:{rng.integers(5, 55):02d}:{rng.integers(0, 60):02d}"; base.append(f"{sn},{t},10.1.2.3,/dev/sd{chr(97 + i % 26)},{cl},{name},4.00 TB,Hunan_DX_10142"); seen[k] = c.tolist()
                ids = {"SATA_HD": [(5, c[0]), (9, 24 * k), (197, c[3]), (198, c[4]), (199, c[5])] + ([(187, c[1]), (188, f"0 0 {c[2]}")] if name.startswith("ST") else []), "SAS_HD": [(9, 24 * k), (900, 0)], "SATA_SSD": [(5, c[0]), (187, 0), (199, 0)]}[cl]
                for x, v in ids: par.append(f"{sn},{t},{x},Name_{x},100,100,10,{v},{'Pre-fail' if x == 5 else 'Old_age'},Always")
            if L is not None: off.append(f"WDC,Hunan_DX_10142,4.00 TB,server,{cl},{sn},{name},{d0 + dt.timedelta(L)} 03:00:00,10.1.2.3,{24 * L}")
            truth[sn] = {"type": name, "class": cl, "from": a, "off": L, "seen": {str(k): v for k, v in seen.items()}}
    w = lambda n, h, r: open(f"{out}/{n}", "w").write("\n".join([h, *r]) + "\n")
    w("log_hdsmart_base.csv", "keyHDid,keyScanTime,omcip,czname,Type,Model,Capacity,bureau", base); w("log_hdsmart_param.csv", "keyHDid,keyScanTime,SMART_ID,SMART_NAME,value,worst,threshold,rawvalue,type,update", par); w("offline-hdsmart.csv", "brand,bureau,capacity,devicetype,disktype,hdid,hdnum,lastlogtime,omcip,powerontime", off); return truth
if __name__ == "__main__": t = make(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1); print(len(t), "disks")
