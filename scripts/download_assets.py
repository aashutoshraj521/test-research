"""Download all verified model checkpoints and ImageNet validation archive using resumable parallel 2 MB HTTP range chunks."""

import argparse
import concurrent.futures
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

from huggingface_hub import get_token, hf_hub_url


DIRECT_URLS = {
    "sam2.1_hiera_large.pt": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
    "sam2_hiera_large.pt": "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt",
    "sam_vit_h_4b8939.pth": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
}

HF_MODELS = {
    "efficientvit_sam_xl1.pt": ("mit-han-lab/efficientvit-sam", "efficientvit_sam_xl1.pt", False),
    "sam2.1_hq_hiera_large.pt": ("lkeab/hq-sam", "sam2.1_hq_hiera_large.pt", False),
    "sam_hq_vit_h.pth": ("lkeab/hq-sam", "sam_hq_vit_h.pth", False),
    "sam3.pt": ("facebook/sam3", "sam3.pt", True),
    "sam3.1_multiplex.pt": ("facebook/sam3.1", "sam3.1_multiplex.pt", True),
}


class NoAuthRedirect(urllib.request.HTTPRedirectHandler):
    """Strip Hugging Face Bearer auth header before following cross-domain CDN redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req and "huggingface.co" not in newurl:
            new_req.remove_header("Authorization")
        return new_req


OPENER = urllib.request.build_opener(NoAuthRedirect)


def resolve_and_probe(url: str, token: Optional[str], need_auth: bool) -> Tuple[str, int]:
    """Resolve CDN redirect URL and query exact total byte length via a 1-byte Range request."""
    headers = {"Range": "bytes=0-0", "Connection": "close"}
    if need_auth and token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with OPENER.open(req, timeout=20) as resp:
        final_url = resp.geturl()
        cr = resp.headers.get("Content-Range", "")
        if "/" in cr:
            total = int(cr.split("/")[-1])
        else:
            cl = resp.headers.get("Content-Length")
            total = int(cl) if cl else -1
        _ = resp.read()
    return final_url, total


def _fetch_one_chunk(
    url: str,
    cdn_url: str,
    token: Optional[str],
    need_auth: bool,
    start: int,
    end: int,
    timeout_s: float,
) -> bytes:
    expected = end - start + 1
    last_err = None
    cur_cdn = cdn_url
    for attempt in range(1, 20):
        try:
            # Prefer fresh resolved URL after first failed CDN attempt
            req_url = cur_cdn if attempt <= 1 else url
            headers = {"Range": f"bytes={start}-{end}", "Connection": "close"}
            if req_url == url and need_auth and token:
                headers["Authorization"] = f"Bearer {token}"
            req = urllib.request.Request(req_url, headers=headers)
            with OPENER.open(req, timeout=timeout_s) as resp:
                if resp.status not in (200, 206):
                    raise RuntimeError(f"Unexpected HTTP {resp.status}")
                buf = resp.read()
            if len(buf) != expected:
                raise RuntimeError(f"Short chunk read: got {len(buf)} expected {expected}")
            return buf
        except Exception as e:
            last_err = e
            if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403):
                try:
                    cur_cdn, _ = resolve_and_probe(url, token, need_auth)
                except Exception:
                    pass
            time.sleep(min(3.0, 0.25 * attempt))
    raise RuntimeError(f"Failed chunk {start}-{end}: {last_err}")


def download_chunked(
    url: str,
    dest: Path,
    token: Optional[str] = None,
    need_auth: bool = False,
    chunk_bytes: int = 2 * 1024 * 1024,
    workers: int = 3,
    timeout_s: float = 12.0,
    probe_only: bool = False,
    max_bytes: Optional[int] = None,
) -> None:
    """Download `url` to `dest` with bounded parallel Range fetches and contiguous ordered flushing."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    cdn_url, total_size = resolve_and_probe(url, token, need_auth)
    cur_size = dest.stat().st_size if dest.exists() else 0

    target_size = min(total_size, max_bytes) if (max_bytes is not None and total_size > 0) else total_size

    if cur_size >= target_size and target_size > 0:
        if cur_size > total_size > 0:
            raise RuntimeError(f"Local file {dest} ({cur_size} B) exceeds remote size ({total_size} B)")
        print(f"[complete] {dest} ({cur_size / (1024**2):.1f} / {total_size / (1024**2):.1f} MB)", flush=True)
        return

    if probe_only:
        print(f"[probe] {dest.name}: local={cur_size / (1024**2):.1f} MB / remote={total_size / (1024**2):.1f} MB")
        return

    print(
        f"[downloading] {dest} from {cur_size / (1024**2):.1f} MB -> {target_size / (1024**2):.1f} MB "
        f"(total={total_size / (1024**2):.1f} MB, workers={workers})",
        flush=True,
    )
    t_start = time.time()
    bytes_session = 0
    last_print_chunks = 0

    ranges = []
    pos = cur_size
    while pos < target_size:
        end = min(target_size - 1, pos + chunk_bytes - 1)
        ranges.append((pos, end))
        pos = end + 1

    max_in_flight = max(workers * 2, 6)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        next_submit = 0
        next_write = 0
        futures = {}
        while next_write < len(ranges):
            if next_submit > 0 and next_submit % 200 == 0 and next_submit not in futures:
                cdn_url, _ = resolve_and_probe(url, token, need_auth)

            while next_submit < len(ranges) and len(futures) < max_in_flight:
                s, e = ranges[next_submit]
                futures[next_submit] = pool.submit(
                    _fetch_one_chunk, url, cdn_url, token, need_auth, s, e, timeout_s
                )
                next_submit += 1

            data = futures.pop(next_write).result()
            with open(dest, "ab") as f:
                f.write(data)
                f.flush()
            cur_size += len(data)
            bytes_session += len(data)
            next_write += 1

            while next_write in futures and futures[next_write].done():
                data = futures.pop(next_write).result()
                with open(dest, "ab") as f:
                    f.write(data)
                    f.flush()
                cur_size += len(data)
                bytes_session += len(data)
                next_write += 1

            if (next_write - last_print_chunks >= 8) or cur_size >= target_size:
                last_print_chunks = next_write
                dt = max(1e-3, time.time() - t_start)
                speed_mb = (bytes_session / (1024**2)) / dt
                pct = 100.0 * cur_size / target_size
                eta_s = ((target_size - cur_size) / (1024**2)) / max(0.05, speed_mb)
                print(
                    f"  {dest.name}: {cur_size / (1024**2):.1f}/{target_size / (1024**2):.1f} MB "
                    f"({pct:.1f}%) | {speed_mb:.2f} MB/s | ETA {eta_s / 60:.1f} min",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--tar-dest", type=Path, default=Path("data/ILSVRC2012_img_val.tar"))
    parser.add_argument("--skip-tar", action="store_true")
    parser.add_argument("--only-checkpoints", action="store_true")
    parser.add_argument("--only-tar", action="store_true")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--tar-max-mb", type=int, default=None, help="Optional prefix limit in MB for partial tar")
    args = parser.parse_args()

    token = get_token()
    args.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    if not args.only_checkpoints and not args.skip_tar:
        tar_url = hf_hub_url("satabios/imagenet_val", "ILSVRC2012_img_val.tar", repo_type="dataset")
        max_b = args.tar_max_mb * 1024 * 1024 if args.tar_max_mb else None
        download_chunked(
            tar_url,
            args.tar_dest,
            token=token,
            need_auth=False,
            workers=args.workers,
            probe_only=args.probe_only,
            max_bytes=max_b,
        )

    if args.only_tar:
        return

    for fname, url in DIRECT_URLS.items():
        download_chunked(
            url, args.checkpoints_dir / fname, token=token, need_auth=False, workers=args.workers, probe_only=args.probe_only
        )

    for alias, (repo_id, filename, need_auth) in HF_MODELS.items():
        url = hf_hub_url(repo_id=repo_id, filename=filename)
        download_chunked(
            url, args.checkpoints_dir / alias, token=token, need_auth=need_auth, workers=args.workers, probe_only=args.probe_only
        )


if __name__ == "__main__":
    main()
