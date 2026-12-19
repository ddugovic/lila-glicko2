import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request


def aria2_available() -> bool:
    """Returns True if the aria2c binary is installed on PATH."""
    return shutil.which("aria2c") is not None


def _url_exists(url: str, timeout: int = 15) -> bool:
    """Checks via HEAD request whether a Lichess monthly dump exists (ignores 404s cleanly)."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "ddugovic/lila-glicko2"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise


def download_wave_with_aria2(
    downloads: list[tuple[str, str, str]],
    max_concurrent: int = 3,
    connections_per_file: int = 4,
) -> dict[str, str]:
    """
    Downloads a wave of (year_month, url, dest_path) items in parallel using aria2c.
    Returns a mapping of {year_month: dest_path} for files that exist and finished downloading.
    """
    if not downloads:
        return {}

    valid_items: list[tuple[str, str, str]] = []
    for ym, url, dest_path in downloads:
        if os.path.exists(dest_path) and not os.path.exists(f"{dest_path}.aria2"):
            valid_items.append((ym, url, dest_path))
            continue
        if _url_exists(url):
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            valid_items.append((ym, url, dest_path))
        else:
            print(f"  [skip]  {ym}: HTTP 404 (not available on database.lichess.org).")

    if not valid_items:
        return {}

    t0 = time.perf_counter()
    print(f"  [aria2] Downloading {len(valid_items)} file(s) in parallel ({connections_per_file} connections/file)...")

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        input_list_path = tf.name
        for _, url, dest_path in valid_items:
            tf.write(f"{url}\n")
            tf.write(f"  dir={os.path.dirname(dest_path)}\n")
            tf.write(f"  out={os.path.basename(dest_path)}\n")

    try:
        cmd = [
            "aria2c",
            "--input-file",
            input_list_path,
            f"--max-concurrent-downloads={min(max_concurrent, len(valid_items))}",
            f"--max-connection-per-server={connections_per_file}",
            f"--split={connections_per_file}",
            "--min-split-size=16M",
            "--continue=true",
            "--max-tries=5",
            "--retry-wait=3",
            "--user-agent=ddugovic/lila-glicko2",
            "--console-log-level=warn",
            "--summary-interval=30",
        ]
        subprocess.run(cmd, check=True)
    finally:
        if os.path.exists(input_list_path):
            os.remove(input_list_path)

    print(f"  [aria2] Wave download complete in {time.perf_counter() - t0:.1f}s")
    return {ym: dest_path for ym, _, dest_path in valid_items if os.path.exists(dest_path)}
