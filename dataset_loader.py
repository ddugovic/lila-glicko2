import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import duckdb
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from lichess_loader import prepare_datasets_from_lichess
from partitions import expand_partitions, first_available_month, hive_repo_id, make_label, resolve_partition_prefixes


def _active_partition_tokens(partitions: list[str], category: str, speed: str) -> list[str]:
    earliest = first_available_month(category, speed)
    return [
        partition for partition in expand_partitions(partitions) if (len(partition) == 4 and partition >= earliest[:4]) or (len(partition) == 7 and partition >= earliest)
    ]


def list_available_partitions(targets: list[tuple[str, str]], hf_token: str | None = None):
    """Queries Toadofsky Hive repo file trees and prints available months per target."""
    api = HfApi(token=hf_token)
    for cat, speed in targets:
        repo_id = hive_repo_id(cat, speed)
        months_by_year: dict[str, set[str]] = defaultdict(set)
        for entry in api.list_repo_tree(repo_id=repo_id, repo_type="dataset", recursive=True):
            path = getattr(entry, "path", "")
            if not path.startswith("data/") or f"/speed={speed}/indexes.parquet" not in path:
                continue
            parts = path.split("/")
            year = parts[1].removeprefix("year=")
            month = parts[2].removeprefix("month=") if len(parts) > 2 and parts[2].startswith("month=") else None
            if month:
                months_by_year[year].add(month)

        print(f"\n=== {repo_id} ({cat}/{speed}) ===")
        for year in sorted(months_by_year):
            months = sorted(months_by_year[year])
            status = "complete (01..12)" if len(months) == 12 else f"partial ({', '.join(months)})"
            print(f"  {year}: {status}")


def _cleanup_hf_file(local_raw: str):
    real_blob = os.path.realpath(local_raw)
    if os.path.exists(local_raw):
        os.remove(local_raw)
    if os.path.exists(real_blob):
        os.remove(real_blob)


def prepare_datasets(
    targets: list[tuple[str, str]],
    partitions: list[str],
    part_tag: str,
    date_tag: str,
    start_date: str | None = None,
    end_date: str | None = None,
    refresh: bool = False,
    hf_token: str | None = None,
    batch_size: int = 4,
    source: str = "lichess",
) -> dict[tuple[str, str], tuple[str, str]]:
    """Prepares tuning Parquets from the selected Lichess or Toadofsky source."""
    if source == "lichess":
        return prepare_datasets_from_lichess(
            targets=targets,
            partitions=partitions,
            part_tag=part_tag,
            date_tag=date_tag,
            start_date=start_date,
            end_date=end_date,
            refresh=refresh,
        )

    if source != "hf":
        raise ValueError(f"Unknown data source: {source}")

    ready: dict[tuple[str, str], tuple[str, str]] = {}
    by_repo: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)

    for cat, speed in targets:
        active_partitions = _active_partition_tokens(partitions, cat, speed)
        if not active_partitions:
            print(f"[{cat}/{speed}] Skipping: data was not available in the requested period.")
            continue
        label = make_label(cat, speed, part_tag, date_tag)
        out_path = f"{label}_rd_tuning.parquet"
        if not refresh and os.path.exists(out_path):
            cached_columns = pq.read_schema(out_path).names
            if "white_elo" not in cached_columns and "black_elo" not in cached_columns and "WhiteElo" not in cached_columns and "BlackElo" not in cached_columns:
                print(f"Using cached Parquet file: {out_path}")
                ready[(cat, speed)] = (label, out_path)
                continue
            print(f"Rebuilding cached Parquet with unused Elo columns: {out_path}")
            os.remove(out_path)
        by_repo[hive_repo_id(cat, speed)].append((cat, speed, label, out_path))

    if not by_repo:
        return ready

    api = HfApi(token=hf_token)
    con = duckdb.connect()
    con.execute("SET memory_limit = '10GB';")
    con.execute("SET temp_directory = '/tmp/duckdb_spill';")

    base_where = [
        "White IS NOT NULL",
        "Black IS NOT NULL",
        "Result IN ('1-0', '0-1', '1/2-1/2')",
        "UTCDate IS NOT NULL",
        "UTCTime IS NOT NULL",
    ]
    if start_date:
        base_where.append(f"UTCDate >= DATE '{start_date}'")
    if end_date:
        base_where.append(f"UTCDate <= DATE '{end_date}'")
    base_where_sql = " AND ".join(base_where)

    for repo_id, repo_targets in by_repo.items():
        repo_entries = api.list_repo_tree(repo_id=repo_id, repo_type="dataset", recursive=True)
        targets_by_speed = {speed: (cat, label, out_path) for cat, speed, label, out_path in repo_targets}
        for speed, (cat, label, out_path) in targets_by_speed.items():
            active_partitions = _active_partition_tokens(partitions, cat, speed)
            prefixes = resolve_partition_prefixes(active_partitions)
            shards = [
                entry
                for entry in repo_entries
                if hasattr(entry, "size")
                and entry.size is not None
                and entry.path.endswith(f"/speed={speed}/indexes.parquet")
                and any(entry.path.startswith(prefix) for prefix in prefixes)
            ]
            if not shards:
                print(f"  Skipping {cat}/{speed}: no Hive shards found in {repo_id}.")
                continue

            total_bytes = sum(s.size or 0 for s in shards)
            print(f"Streaming {len(shards)} Hive shard(s) ({total_bytes / 1e9:.2f} GB) from {repo_id} for [{cat}/{speed}]...")
            t0 = time.perf_counter()
            parts: list[str] = []

            try:
                for batch_start in range(0, len(shards), batch_size):
                    batch = shards[batch_start : batch_start + batch_size]
                    for offset, shard in enumerate(batch):
                        idx = batch_start + offset + 1
                        print(f"  [{idx}/{len(shards)}] Downloading {shard.path} ({(shard.size or 0) / 1e6:.1f} MB)...")

                    with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                        local_paths = list(
                            pool.map(
                                lambda s: hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=s.path, token=hf_token),
                                batch,
                            )
                        )

                    for offset, local_raw in enumerate(local_paths):
                        idx = batch_start + offset + 1
                        part_path = f".tmp_{cat}_{speed}_{idx:04d}.parquet"
                        try:
                            con.execute(f"""
                            COPY (
                                SELECT
                                    White AS white,
                                    Black AS black,
                                    CASE Result WHEN '1-0' THEN 1.0 WHEN '0-1' THEN 0.0 ELSE 0.5 END AS score,
                                    (epoch(UTCDate) + epoch(UTCTime))::BIGINT AS timestamp,
                                    TimeControl AS time_control,
                                    COALESCE(WhiteTitle, '') AS white_title,
                                    COALESCE(BlackTitle, '') AS black_title
                                FROM read_parquet('{local_raw}')
                                WHERE {base_where_sql}
                            ) TO '{part_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
                            """)
                            parts.append(part_path)
                        finally:
                            _cleanup_hf_file(local_raw)

                con.execute(f"""
                COPY (SELECT * FROM read_parquet({parts}) ORDER BY timestamp ASC)
                TO '{out_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
                """)
                count, first_ts, last_ts = con.execute(f"SELECT COUNT(*), MIN(to_timestamp(timestamp)), MAX(to_timestamp(timestamp)) FROM '{out_path}'").fetchone()
                if count == 0:
                    os.remove(out_path)
                    print(f"  Skipping {cat}/{speed}: 0 games matched.")
                else:
                    print(f"  Saved {count:,} {cat}/{speed} games ({first_ts} to {last_ts})")
                    ready[(cat, speed)] = (label, out_path)
            finally:
                for part_path in parts:
                    if os.path.exists(part_path):
                        os.remove(part_path)

            print(f"Finished {repo_id} extraction in {time.perf_counter() - t0:.2f}s")

    return ready
