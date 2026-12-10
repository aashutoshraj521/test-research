"""Acquire only the three Table 1 archives, serially over verified HTTPS ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.request import HTTPRedirectHandler, Request, build_opener


ARCHIVES = {
    "cifar-10-python.tar.gz": (
        "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz",
        170498071, "c58f30108f718f92721af3b95e74349a", '"a299817-46b8be548cc0f"',
    ),
    "cifar-100-python.tar.gz": (
        "https://cave.cs.toronto.edu/kriz/cifar-100-python.tar.gz",
        169001437, "eb9058c3a382ffc7106e4002c42a8d85", '"a12c1dd-47ffe10fc4937"',
    ),
    "tiny-imagenet-200.zip": (
        "https://cs231n.stanford.edu/tiny-imagenet-200.zip",
        248100043, "90528d7ca1a48142e341f4ef8d21d0de", '"ec9b4cb-50ea089cca640"',
    ),
}
CHUNK = 4 * 1024 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def verify(path, size, md5):
    sha256 = hashlib.sha256()
    check = hashlib.md5(usedforsecurity=False)
    if path.stat().st_size != size:
        raise ValueError(f"Wrong archive length: {path.name}")
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            sha256.update(block)
            check.update(block)
    if check.hexdigest() != md5:
        raise ValueError(f"Wrong reference MD5: {path.name}")
    return sha256.hexdigest()


def read_range(opener, url, etag, start, end, size, rate):
    request = Request(url, headers={"Range": f"bytes={start}-{end}", "If-Range": etag})
    with opener.open(request, timeout=25) as response:
        expected = end - start + 1
        if (response.status != 206 or response.headers.get("ETag") != etag
                or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
                or response.headers.get("Content-Length") != str(expected)):
            raise ValueError(f"The server did not confirm the requested range {start}-{end}")
        data = bytearray()
        started = time.monotonic()
        while len(data) < expected:
            block = response.read(min(65536, expected - len(data)))
            if not block:
                raise OSError(f"Incomplete response for {start}-{end}")
            data.extend(block)
            time.sleep(max(0, started + len(data) / rate - time.monotonic()))
        return data


def acquire(root, name, rate, connections=1):
    url, size, md5, etag = ARCHIVES[name]
    final = root / name
    partial = root / (name + ".part")
    if not final.exists():
        def fetch(start):
            end = min(start + CHUNK, size) - 1
            opener = build_opener(NoRedirect)
            for attempt in range(3):
                try:
                    return read_range(opener, url, etag, start, end, size, rate / connections)
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)

        with partial.open("ab") as stream, ThreadPoolExecutor(connections) as pool:
            offset = stream.tell()
            if offset > size:
                raise ValueError(f"Partial exceeds expected size: {name}")
            print(f"{name}: begin at {offset:,} of {size:,} bytes", flush=True)
            while offset < size:
                starts = range(offset, min(size, offset + CHUNK * connections), CHUNK)
                for data in pool.map(fetch, starts):
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                    milestone = 32 * 1024 * 1024
                    end = offset + len(data)
                    if end // milestone > offset // milestone:
                        print(f"{name}: {end:,} of {size:,} bytes", flush=True)
                    offset = end
        sha = verify(partial, size, md5)
        partial.replace(final)
    else:
        sha = verify(final, size, md5)
    return {"archive": name, "bytes": size, "md5": md5, "sha256": sha, "source": url}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--bytes-per-second", type=int, default=2 * 1024 * 1024)
    parser.add_argument("--connections", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    if args.bytes_per_second < 1:
        parser.error("--bytes-per-second must be positive")
    args.directory.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVES:
        print(json.dumps(acquire(args.directory, name, args.bytes_per_second, args.connections)), flush=True)


if __name__ == "__main__":
    main()
