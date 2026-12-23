"""Download the open data (no account needed). Resumable; checks free disk and MD5.

HyDACI6 (1.02 GB zip) is kept zipped. From the 520 MB wheat archive only the
plot-level means, metadata and helper tables (~30 MB) are pulled with HTTP ranges.
"""
import hashlib, io, shutil, sys, time, urllib.request, zipfile
from pathlib import Path
import truststore
truststore.inject_into_ssl()

DATA = Path(__file__).resolve().parents[1] / "data"
MIN_FREE = 8e9
HYD = ("https://zenodo.org/api/records/15830646/files/AI4AGRI%20HyDACI6%20dataset.zip/content",
       1017368841, "b4371e3dd27efa14daf7d67845ee0be9")
WHEAT = ("https://zenodo.org/api/records/23920683/files/data.zip/content", 520248902)


def get(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    for k in range(6):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                if r.status != 206:
                    raise IOError(f"no range support: {r.status}")
                b = r.read()
            if len(b) == end - start + 1:
                return b
        except Exception as e:
            print("retry", k, repr(e), flush=True)
        time.sleep(3 * (k + 1))
    raise IOError("download failed")


class Remote(io.RawIOBase):
    def __init__(s, url, n): s.url, s.n, s.p = url, n, 0
    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0):
        s.p = [o, s.p + o, s.n + o][w]
        return s.p
    def readinto(s, b):
        k = min(len(b), s.n - s.p)
        if k <= 0: return 0
        d = get(s.url, s.p, s.p + k - 1)
        b[:k] = d; s.p += k
        return k


def hydaci6():
    url, size, md5 = HYD
    out = DATA / "hydaci6" / "hydaci6.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    have = out.stat().st_size if out.exists() else 0
    step = 8 << 20
    with open(out, "ab") as f:
        while have < size:
            if shutil.disk_usage(DATA).free < MIN_FREE:
                sys.exit("stopped: less than 8 GB free")
            b = get(url, have, min(have + step, size) - 1)
            f.write(b); have += len(b)
            print(f"{have/1e6:.0f}/{size/1e6:.0f} MB", flush=True)
    h = hashlib.md5()
    with open(out, "rb") as f:
        while b := f.read(1 << 22): h.update(b)
    assert h.hexdigest() == md5, "MD5 mismatch"
    print("HyDACI6 OK")


def wheat():
    root = DATA / "wheat"
    z = zipfile.ZipFile(io.BufferedReader(Remote(*WHEAT), 1 << 20))
    for m in z.infolist():
        if m.is_dir() or "stats_by_plot_split" in m.filename or m.file_size > 30e6:
            if not m.is_dir() and "split/" not in m.filename: print("skip", m.filename, m.file_size)
            continue
        out = (root / m.filename).resolve()
        assert root.resolve() in out.parents      # no path traversal
        if out.exists() and out.stat().st_size == m.file_size: continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(z.read(m)); print(m.filename, m.file_size, flush=True)
    print("wheat OK")


if __name__ == "__main__":
    wheat(); hydaci6()
