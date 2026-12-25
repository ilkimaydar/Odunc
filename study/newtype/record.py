"""The public disk record: archives, daily tables, disk types and families.
Source: Backblaze Drive Stats, https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data (files at https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/).
Settings by environment: NT_BASE (address or local folder that ends with /), NT_FILES (names, by default the whole record), NT_WORKERS, NT_LEAST (disks with which a type begins)."""
import os
os.environ.setdefault("POLARS_MAX_THREADS", "1")
import datetime as dt, hashlib, io, multiprocessing as mp, re, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, polars as pl

T0 = time.time(); OUT, PQ = "out", "pq"
BASE = os.environ.get("NT_BASE", "https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/")
WHOLE = ["data_2013.zip", "data_2014.zip", "data_2015.zip"] + [f"data_Q{q}_{y}.zip" for y in range(2016, 2027) for q in (1, 2, 3, 4) if (y, q) <= (2026, 3)]
OPEN = ["data_Q3_2023.zip", "data_Q4_2023.zip", "data_Q1_2024.zip", "data_Q2_2024.zip", "data_Q3_2024.zip", "data_Q4_2024.zip"]     # used in the trials
FILES = os.environ.get("NT_FILES", " ".join(WHOLE)).split(); NW = int(os.environ.get("NT_WORKERS", os.cpu_count() or 2)); LEAST = int(os.environ.get("NT_LEAST", 500)); MINCAP = 2e12
COUNTERS = ["smart_5_raw", "smart_187_raw", "smart_188_raw", "smart_197_raw", "smart_198_raw", "smart_199_raw"]        # reallocated, reported uncorrectable, command timeout, pending, offline uncorrectable, transfer errors
def say(*a): print(f"{time.time() - T0:7.1f}s", *a, flush=True)

def kind(model):
    """Disk type: the model without the name of the maker, which is not always written."""
    m = " ".join(str(model).split())
    for p in ("WDC ", "HGST ", "Hitachi ", "TOSHIBA ", "Seagate ", "SEAGATE ", "SAMSUNG ", "Samsung "):
        if m.startswith(p): m = m[len(p):]
    return m
def maker(t): return "Seagate" if t.startswith("ST") else "WDC" if t.startswith(("WUH", "WD")) else "HGST" if t.startswith(("HUH", "HMS", "HDS", "HUS", "HUA")) else "Toshiba" if t.startswith(("MG", "MD", "MQ", "HDW", "DT")) else "other"
def family(t):
    """Same maker, series and capacity: Seagate ST<capacity><two letters of the series>, the others the first nine signs (series and capacity)."""
    m = re.match(r"ST\d+[A-Z]{2}", t); return m.group(0) if m else t[:9]
def mix(x, *salt):
    """64 random-looking bits from 64 bits (splitmix64), the same on every machine; salt: small numbers."""
    x = np.asarray(x, np.uint64).copy()
    with np.errstate(over="ignore"):
        for s in (0, *salt):
            x = x + np.uint64(0x9E3779B97F4A7C15) * np.uint64(int(s) + 1); x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9); x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB); x = x ^ (x >> np.uint64(31))
    return x
def number(serials):
    """A number for each serial number; the serial numbers themselves are not kept."""
    b = np.array(serials, dtype="S32").view(np.uint64).reshape(-1, 4); h = np.zeros(len(b), np.uint64)
    for c in range(4): h = mix(h ^ b[:, c])
    return h

def fetch(name, seg=32 << 20, tries=6):
    """One archive in byte ranges of 32 MB, six at a time."""
    if BASE.startswith("/"): return BASE + name
    if os.path.exists(name): return name
    url = BASE + name
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60) as r: size = int(r.headers["Content-Range"].split("/")[1])
    fd = os.open(name + ".part", os.O_CREAT | os.O_RDWR); os.ftruncate(fd, size)
    def part(a):
        b = min(a + seg, size) - 1
        for k in range(tries):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"}), timeout=120) as r: x = r.read()
                if len(x) == b - a + 1: os.pwrite(fd, x, a); return
            except Exception:
                if k == tries - 1: raise
            time.sleep(2 * (k + 1))
        raise RuntimeError("short answer")
    with ThreadPoolExecutor(6) as ex: list(ex.map(part, range(0, size, seg)))
    os.close(fd); os.replace(name + ".part", name); return name
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while x := f.read(1 << 24): h.update(x)
    return h.hexdigest()
def tables(zips):
    """Every daily table of the archives: day -> (archive, member)"""
    t = {}
    for z in zips:
        for n in zipfile.ZipFile(z).namelist():
            m = re.search(r"(\d{4}-\d{2}-\d{2})\.csv$", n)
            if m and "__MACOSX" not in n and not os.path.basename(n).startswith("."): t[m.group(1)] = (z, n)
    return dict(sorted(t.items()))
_ZIP = {}
def table(where, columns):
    """The wanted columns of one daily table as text; a column that is missing in the archive comes back empty. Disks of 2 TB and more, one row for each disk."""
    z, n = where
    if z not in _ZIP: _ZIP[z] = zipfile.ZipFile(z)
    b = _ZIP[z].read(n); b = b if b"\n" in b else b.replace(b"\r", b"\n")        # one table of the record (25 February 2018) ends its lines with carriage returns
    if b"\n" not in b or b"serial_number" not in b[:300]: raise ValueError(f"no table in {n}: {len(b)} bytes")
    head = b[:b.index(b"\n")].decode("utf-8-sig").strip().split(","); base = ["serial_number", "model", "capacity_bytes", "failure"]; want = [c for c in base + list(columns) if c in head]
    t = pl.read_csv(io.BytesIO(b), columns=want, infer_schema=False, truncate_ragged_lines=True); t = t.with_columns([pl.lit(None, dtype=pl.String).alias(c) for c in columns if c not in head])
    t = t.with_columns(pl.col("capacity_bytes").cast(pl.Float64, strict=False)).filter(pl.col("capacity_bytes") >= MINCAP).unique(subset="serial_number", keep="last", maintain_order=True)
    if not t.height: raise ValueError(f"no disk in {n}: {len(b)} bytes")          # three tables of the record hold only the line of names
    return t
def tie(q, *a):
    """one worker, one processor"""
    i = q.get()
    try: os.sched_setaffinity(0, {i % (os.cpu_count() or 1)})
    except Exception: pass
def pool(init=tie, args=()):
    c = mp.get_context("spawn"); q = c.Queue(); [q.put(i) for i in range(NW)]; return c.Pool(NW, initializer=init, initargs=(q, *args))
def get(files=None):
    """Downloads (three archives at a time), prints size and checksum. Returns paths and [name, size, SHA-256]."""
    with ThreadPoolExecutor(3) as ex: z = list(ex.map(fetch, files or FILES))
    say("archives", len(z))
    with ThreadPoolExecutor(6) as ex: s = [[os.path.basename(p), os.path.getsize(p), h] for p, h in zip(z, ex.map(sha256, z))]
    for x in s: say(*x)
    return z, s
date = dt.date.fromisoformat
def quarter(d): return f"{d.year}Q{(d.month - 1) // 3 + 1}"
