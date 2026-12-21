import argparse
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError
from huggingface_hub.utils import get_session

from partitions import VALID_CATEGORIES, VALID_SPEEDS

DEFAULT_OWNER = "Toadofsky"
MAX_UPLOAD_ATTEMPTS = 10
BASE_BACKOFF_SECONDS = 15
MAX_BACKOFF_SECONDS = 320


def discover_hives(data_dir: str | Path) -> list[tuple[Path, str, str, str, str]]:
    """Finds Hive Parquet files and returns (path, category, year, month, speed)."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Hive data directory does not exist: {root}")

    hives = []
    for path in sorted(root.glob("*/year=*/month=*/*.parquet")):
        if path.stat().st_size == 0:
            print(f"Skipping empty Hive file: {path}")
            continue
        if pq.ParquetFile(path).metadata.num_rows == 0:
            print(f"Skipping Hive file with no rows: {path}")
            continue

        category, year_partition, month_partition, filename = path.relative_to(root).parts
        year = year_partition.removeprefix("year=")
        month = month_partition.removeprefix("month=")
        speed = Path(filename).stem

        if category not in VALID_CATEGORIES:
            raise ValueError(f"Unknown hive category in path: {path}")
        if len(year) != 4 or not year.isdigit():
            raise ValueError(f"Invalid year partition in path: {path}")
        if len(month) != 2 or not month.isdigit() or not 1 <= int(month) <= 12:
            raise ValueError(f"Invalid month partition in path: {path}")
        if speed not in VALID_SPEEDS or (category == "standard" and speed == "realtime"):
            raise ValueError(f"Invalid speed partition in path: {path}")

        hives.append((path, category, year, month, speed))
    return hives


def destination_for_hive(owner: str, category: str, year: str, month: str, speed: str) -> tuple[str, str]:
    """Maps a local hive to its dataset repo and stable remote path."""
    repo_name = f"{speed}-chess-indexes" if category == "standard" else f"{category}-chess-indexes"
    repo_id = f"{owner}/{repo_name}"
    path_in_repo = f"data/year={year}/month={month}/speed={speed}/indexes.parquet"
    return repo_id, path_in_repo


def _parse_reset_seconds(resp) -> float | None:
    """Extracts exact wait time from Retry-After or IETF RateLimit headers if present."""
    if resp is None:
        return None
    headers = getattr(resp, "headers", {})
    if retry_after := headers.get("Retry-After"):
        try:
            return float(retry_after)
        except ValueError:
            pass
    if rl := headers.get("RateLimit"):
        if match := re.search(r"(?:^|[;,])\s*t=(\d+)", rl):
            return float(match.group(1))
    return None


def _retry_hf_call(fn, action_label: str):
    """Executes an HF API call with header-aware 429 rate-limit backoff."""
    for attempt in range(1, MAX_UPLOAD_ATTEMPTS + 1):
        try:
            return fn()
        except (HfHubHTTPError, OSError) as exc:
            resp = getattr(exc, "response", None)
            status = getattr(resp, "status_code", None)
            rl_header = getattr(resp, "headers", {}).get("RateLimit") if resp is not None else None
            if status in {401, 403} or attempt == MAX_UPLOAD_ATTEMPTS:
                raise

            reset_s = _parse_reset_seconds(resp)
            if reset_s is not None and reset_s > 0:
                wait_s = min(reset_s, MAX_BACKOFF_SECONDS) + random.uniform(2.0, 25.0)
            else:
                cap = min(BASE_BACKOFF_SECONDS * (2**attempt), MAX_BACKOFF_SECONDS)
                wait_s = cap / 2 + random.uniform(0, cap / 2)

            rl_note = f" [RateLimit: {rl_header}]" if rl_header else ""
            print(f"  {action_label} attempt {attempt}/{MAX_UPLOAD_ATTEMPTS} failed ({exc}){rl_note}; retrying in {wait_s:.1f}s...")
            time.sleep(wait_s)


def _print_rate_limit(hf_token: str | None) -> None:
    try:
        headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
        resp = get_session().head("https://huggingface.co", headers=headers, timeout=10)
        if rl := resp.headers.get("RateLimit"):
            policy = resp.headers.get("RateLimit-Policy", "")
            print(f"HF RateLimit: {rl}" + (f" (Policy: {policy})" if policy else ""))
    except Exception:
        pass


def upload_hives(data_dir: str | Path = "data", owner: str = DEFAULT_OWNER, hf_token: str | None = None, api=None) -> int:
    """Uploads local hives to public HF dataset repos (1 atomic commit per repo)."""
    if not Path(data_dir).is_dir():
        print(f"No Hive data directory at {data_dir}; nothing to upload.")
        return 0

    hives = discover_hives(data_dir)
    if not hives:
        print(f"No Hive Parquet files found under {data_dir}; nothing to upload.")
        return 0

    is_default_api = api is None
    if is_default_api:
        api = HfApi(token=hf_token)

    ops_by_repo: dict[str, list[CommitOperationAdd]] = defaultdict(list)
    for path, category, year, month, speed in hives:
        repo_id, path_in_repo = destination_for_hive(owner, category, year, month, speed)
        print(f"Staging {path} -> {repo_id}/{path_in_repo}")
        ops_by_repo[repo_id].append(CommitOperationAdd(path_in_repo=path_in_repo, path_or_fileobj=str(path)))

    for repo_id, operations in ops_by_repo.items():
        print(f"Committing {len(operations)} Hive file(s) -> {repo_id}")

        def _commit(r=repo_id, ops=operations):
            try:
                return api.create_commit(
                    repo_id=r,
                    repo_type="dataset",
                    operations=ops,
                    commit_message=f"Upload {len(ops)} hive shard(s)",
                    token=hf_token,
                )
            except RepositoryNotFoundError:
                api.create_repo(repo_id=r, repo_type="dataset", private=False, exist_ok=True)
                return api.create_commit(
                    repo_id=r,
                    repo_type="dataset",
                    operations=ops,
                    commit_message=f"Upload {len(ops)} hive shard(s)",
                    token=hf_token,
                )

        _retry_hf_call(_commit, f"Commit to {repo_id}")

    if is_default_api:
        _print_rate_limit(hf_token)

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
