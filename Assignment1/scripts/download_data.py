import argparse
import io
import os
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/irislan/graphpcb"


def signed_url():
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None

    try:
        urllib.request.build_opener(NoRedirect).open(KAGGLE_URL)
    except urllib.error.HTTPError as e:
        return e.headers["Location"]
    raise RuntimeError("expected redirect to signed storage URL")


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"})) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        err = None
        for _ in range(10):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                self.pos += len(data)
                return data
            except Exception as e:
                err = e
        raise err

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


def fetch(url, name, out):
    z = zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(url), buffer_size=8 << 20))
    info = z.getinfo(name)
    dst = os.path.join(out, name)
    if os.path.exists(dst) and os.path.getsize(dst) == info.file_size:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with z.open(info) as src, open(dst + ".part", "wb") as f:
        while chunk := src.read(8 << 20):
            f.write(chunk)
    os.replace(dst + ".part", dst)
    print(f"{info.file_size:>12} {name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--include", nargs="+", default=["/"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    url = signed_url()
    z = zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(url), buffer_size=8 << 20))
    names = [i.filename for i in z.infolist() if not i.is_dir() and any(p in i.filename for p in a.include)]
    print(f"{len(names)} files selected")
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda n: fetch(url, n, a.out), names))


if __name__ == "__main__":
    main()
