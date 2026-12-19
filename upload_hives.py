import argparse
import os
import random
import time
from pathlib import Path

import pyarrow.parquet as pq

from partitions import CATEGORY_REPOS, VALID_SPEEDS

DEFAULT_OWNER = "Toadofsky"
MAX_UPLOAD_ATTEMPTS = 8
MAX_BACKOFF_SECONDS = 300


def discover_hives(data_dir: str | Path) -> list[tuple[Path, str, str, str, str, int]]:
    """Finds Hive Parquet files and returns (path, category, year, month, speed, num_rows)."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Hive data directory does not exist: {root}")

    hives = []
    for path in sorted(root.glob("*/year=*/month=*/*.parquet")):
        if path.stat().st_size == 0:
            print(f"Skipping empty Hive file: {path}")
            continue
        num_rows = pq.ParquetFile(path).metadata.num_rows
        if num_rows == 0:
            print(f"Skipping Hive file with no rows: {path}")
            continue

        category, year_partition, month_partition, filename = path.relative_to(root).parts
        year = year_partition.removeprefix("year=")
        month = month_partition.removeprefix("month=")
        speed = Path(filename).stem

        if category not in CATEGORY_REPOS:
            raise ValueError(f"Unknown hive category in path: {path}")
        if len(year) != 4 or not year.isdigit():
            raise ValueError(f"Invalid year partition in path: {path}")
        if len(month) != 2 or not month.isdigit() or not 1 <= int(month) <= 12:
            raise ValueError(f"Invalid month partition in path: {path}")
        if speed not in VALID_SPEEDS or (category == "standard" and speed == "realtime"):
            raise ValueError(f"Invalid speed partition in path: {path}")

        hives.append((path, category, year, month, speed, num_rows))
    return hives


def destination_for_hive(owner: str, category: str, year: str, month: str, speed: str) -> tuple[str, str]:
    """Maps a local hive to its dataset repo and stable remote path."""
    repo_name = f"{speed}-chess-indexes" if category == "standard" else f"{category}-chess-indexes"
    repo_id = f"{owner}/{repo_name}"
    path_in_repo = f"data/year={year}/month={month}/speed={speed}/indexes.parquet"
    return repo_id, path_in_repo


def _backoff_base_seconds(num_rows: int) -> int:
    """Uses longer backoff for small shards that finish quickly in parallel bursts."""
    if num_rows < 1_000_000:
        return 10
    if num_rows < 10_000_000:
        return 5
    return 2


def upload_hives(data_dir: str | Path = "data", owner: str = DEFAULT_OWNER, hf_token: str | None = None, api=None) -> int:
    """Uploads local hives to public HF dataset repos, replacing matching remote paths."""
    if not Path(data_dir).is_dir():
        print(f"No Hive data directory at {data_dir}; nothing to upload.")
        return 0

    hives = discover_hives(data_dir)
    if not hives:
        print(f"No Hive Parquet files found under {data_dir}; nothing to upload.")
        return 0

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token)

    prepared_repos: set[str] = set()
    for path, category, year, month, speed, num_rows in hives:
        repo_id, path_in_repo = destination_for_hive(owner, category, year, month, speed)
        if repo_id not in prepared_repos:
            api.create_repo(repo_id=repo_id, repo_type="dataset", private=False, exist_ok=True)
            api.update_repo_settings(repo_id=repo_id, repo_type="dataset", private=False, token=hf_token)
            prepared_repos.add(repo_id)

        base_wait = _backoff_base_seconds(num_rows)
        print(f"Uploading {path} ({num_rows:,} rows) -> {repo_id}/{path_in_repo}")
        for attempt in range(1, MAX_UPLOAD_ATTEMPTS + 1):
            try:
                api.upload_file(
                    path_or_fileobj=str(path),
                    path_in_repo=path_in_repo,
                    repo_id=repo_id,
                    repo_type="dataset",
                    token=hf_token,
                )
                break
            except Exception as exc:
                if attempt == MAX_UPLOAD_ATTEMPTS:
                    raise
                wait_s = min(base_wait * (2 ** attempt) + random.uniform(0, base_wait), MAX_BACKOFF_SECONDS)
                print(f"  Upload attempt {attempt}/{MAX_UPLOAD_ATTEMPTS} failed ({exc}); retrying in {wait_s:.1f}s...")
                time.sleep(wait_s)

    return len(hives)


def main():
    parser = argparse.ArgumentParser(description="Upload local Hive Parquet indexes to Hugging Face dataset repos.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Root directory containing Hive partitions (default: data)")
    parser.add_argument("--owner", default=DEFAULT_OWNER, help=f"HF account name (default: {DEFAULT_OWNER})")
    args = parser.parse_args()

    uploaded = upload_hives(data_dir=args.data_dir, owner=args.owner, hf_token=os.environ.get("HF_TOKEN"))
    print(f"Uploaded {uploaded} Hive file(s).")


if __name__ == "__main__":
    main()

