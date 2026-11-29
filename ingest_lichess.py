import argparse
import os
import time
import urllib.error

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi

from partitions import CATEGORY_REPOS, expand_partitions
from pgn_stream import iter_pgn_headers, lichess_db_url, parse_game_row

PARQUET_SCHEMA = pa.schema(
    [
        ("white", pa.string()),
        ("black", pa.string()),
        ("score", pa.float64()),
        ("timestamp", pa.int64()),
        ("white_elo", pa.int32()),
        ("black_elo", pa.int32()),
        ("time_control", pa.string()),
        ("speed", pa.string()),
    ]
)


def expand_to_year_months(partitions: list[str]) -> list[str]:
    """Expands YYYY, YYYY-MM, YYYY..YYYY, or YYYY-MM..YYYY-MM into sorted YYYY-MM strings."""
    year_month_list: list[str] = []
    for token in expand_partitions(partitions):
        if len(token) == 4 and token.isdigit():
            year_month_list.extend(f"{token}-{m:02d}" for m in range(1, 13))
        else:
            y, _, m = token.partition("-")
            year_month_list.append(f"{y}-{m.zfill(2)}")
    return year_month_list


def stream_month_to_parquet(
    category: str,
    year_month: str,
    out_path: str,
    batch_size: int = 500_000,
) -> int:
    """Streams a single YYYY-MM .pgn.zst from database.lichess.org into a sorted ZSTD Parquet file."""
    url = lichess_db_url(category, year_month)
    raw_tmp = f"{out_path}.unsorted.tmp"
    cols: list[list] = [[] for _ in range(8)]
    total_written = 0
    writer: pq.ParquetWriter | None = None

    def flush_batch():
        nonlocal writer, total_written
        if not cols:
            return
        table = pa.Table.from_arrays(
            [
                pa.array(cols, type=pa.string()),
                pa.array(cols, type=pa.string()),
                pa.array(cols, type=pa.float64()),
                pa.array(cols, type=pa.int64()),
                pa.array(cols, type=pa.int32()),
                pa.array(cols, type=pa.int32()),
                pa.array(cols, type=pa.string()),
                pa.array(cols, type=pa.string()),
            ],
            schema=PARQUET_SCHEMA,
        )
        if writer is None:
            writer = pq.ParquetWriter(raw_tmp, PARQUET_SCHEMA, compression="zstd")
        writer.write_table(table)
        total_written += len(cols)
        for c in cols:
            c.clear()

    try:
        for tags in iter_pgn_headers(url):
            row = parse_game_row(tags)
            if row is None:
                continue
            for idx, val in enumerate(row):
                cols[idx].append(val)
            if len(cols) >= batch_size:
                flush_batch()

        flush_batch()
        if writer is not None:
            writer.close()
            writer = None

        if total_written == 0:
            return 0

        con = duckdb.connect()
        con.execute("SET memory_limit = '6GB';")
        con.execute("SET temp_directory = '/tmp/duckdb_spill';")
        try:
            con.execute(f"""
                COPY (SELECT * FROM read_parquet('{raw_tmp}') ORDER BY timestamp ASC)
                TO '{out_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """)
        finally:
            con.close()

        return total_written
    finally:
        if writer is not None:
            writer.close()
        if os.path.exists(raw_tmp):
            os.remove(raw_tmp)


def main():
    parser = argparse.ArgumentParser(description="Ingest Lichess .pgn.zst dumps into a private HF dataset repo.")
    parser.add_argument("--repo-id", type=str, required=True, help="Target HF dataset repo (e.g. username/lila-compact)")
    parser.add_argument("--category", type=str, nargs="+", default=["all"], help=f"all, variants, {', '.join(CATEGORY_REPOS)}")
    parser.add_argument("--partitions", type=str, nargs="+", default=["2025"])
    parser.add_argument("--skip-existing", action="store_true", help="Skip months already present in target HF repo")
    args = parser.parse_args()

    hf_token = os.environ.get("HF_TOKEN")
    api = HfApi(token=hf_token)
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=True, exist_ok=True)

    existing_files = set(api.list_repo_files(repo_id=args.repo_id, repo_type="dataset")) if args.skip_existing else set()

    cats: list[str] = []
    for item in args.category:
        for tok in item.split(","):
            key = tok.strip().lower()
            if key == "all":
                cats.extend(c for c in CATEGORY_REPOS if c not in cats)
            elif key == "variants":
                cats.extend(c for c in CATEGORY_REPOS if c != "standard" and c not in cats)
            elif key in CATEGORY_REPOS and key not in cats:
                cats.append(key)

    year_months = expand_to_year_months(args.partitions)

    for cat in cats:
        for year_month in year_months:
            year, _, month = year_month.partition("-")
            repo_path = f"data/{cat}/year={year}/month={month}/games.parquet"
            if repo_path in existing_files:
                print(f"[{cat} {year_month}] Skipping (already exists in {args.repo_id}).")
                continue

            local_parquet = f".ingest_{cat}_{year_month}.parquet"
            t0 = time.perf_counter()
            try:
                print(f"[{cat} {year_month}] Streaming from database.lichess.org...")
                count = stream_month_to_parquet(cat, year_month, local_parquet)
                if count == 0:
                    print(f"[{cat} {year_month}] 0 valid games; skipping upload.")
                    continue
                size_mb = os.path.getsize(local_parquet) / 1e6
                print(f"[{cat} {year_month}] Uploading {count:,} games ({size_mb:.1f} MB) -> {repo_path}...")
                api.upload_file(
                    path_or_fileobj=local_parquet,
                    path_in_repo=repo_path,
                    repo_id=args.repo_id,
                    repo_type="dataset",
                )
                print(f"[{cat} {year_month}] Done in {time.perf_counter() - t0:.1f}s.")
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    print(f"[{cat} {year_month}] Not found on database.lichess.org (HTTP 404); skipping.")
                else:
                    raise
            finally:
                if os.path.exists(local_parquet):
                    os.remove(local_parquet)


if __name__ == "__main__":
    main()
