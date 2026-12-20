import argparse
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import BinaryIO, Iterator

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from partitions import (
    expand_partitions,
    filter_available_year_months,
    first_available_month,
    make_label,
    resolve_targets,
)
from pgn_stream import WANTED_KEYS, GameRow, parse_game_id, parse_game_row

ARROW_FIELDS = pa.schema(
    [
        ("game_id", pa.string()),
        ("white", pa.string()),
        ("black", pa.string()),
        ("score", pa.float64()),
        ("timestamp", pa.int64()),
        ("time_control", pa.string()),
        ("white_title", pa.string()),
        ("black_title", pa.string()),
    ]
)

_HEADER_BLOCK_RE = re.compile(rb'(?:\[[A-Za-z]+ "[^"]*"\]\r?\n)+')
_TAG_RE = re.compile(rb'\[([A-Za-z]+) "([^"]*)"\]')


def hive_parquet_path(category: str, year_month: str, speed: str, base_dir: str = "data") -> str:
    year, _, month = year_month.partition("-")
    return os.path.join(base_dir, category, f"year={year}", f"month={month.zfill(2)}", f"{speed}.parquet")


def _iter_aligned_windows(stream: BinaryIO, chunk_size: int = 16 << 20) -> Iterator[bytes]:
    """Reads uncompressed PGN bytes in ~16 MB chunks aligned on blank-line game boundaries."""
    buf = b""
    while chunk := stream.read(chunk_size):
        buf += chunk
        split_idx = buf.rfind(b"\n\n")
        if split_idx != -1:
            yield buf[: split_idx + 2]
            buf = buf[split_idx + 2 :]
    if buf:
        yield buf


def _yield_blocks(blob: bytes) -> Iterator[dict[str, str]]:
    """Extracts PGN header dicts from a byte buffer using C-level regex, skipping move text."""
    for block in _HEADER_BLOCK_RE.finditer(blob):
        tags: dict[str, str] = {}
        for match in _TAG_RE.finditer(block.group(0)):
            if key := WANTED_KEYS.get(match.group(1)):
                tags[key] = match.group(2).decode("utf-8", errors="replace")
        if tags:
            yield tags


def _parse_window_worker(args: tuple[bytes, set[str], bool]) -> tuple[int, dict[str, list[list]]]:
    """Worker process: extracts headers via C-regex and buckets valid rows by speed."""
    window, valid_speeds, want_rt = args
    all_speeds = valid_speeds | ({"realtime"} if want_rt else set())
    local_cols: dict[str, list[list]] = {s: [[] for _ in range(8)] for s in all_speeds}
    raw_count = 0

    for tags in _yield_blocks(window):
        raw_count += 1
        row: GameRow | None = parse_game_row(tags)
        if row is None:
            continue

        matched: list[str] = []
        if row.speed in valid_speeds:
            matched.append(row.speed)
        if want_rt and row.speed != "correspondence":
            matched.append("realtime")
        if not matched:
            continue

        site = tags.get("Site", "")
        gid = site[20:] if len(site) == 28 and site.startswith("https://lichess.org") else parse_game_id(site)

        for spd in matched:
            b = local_cols[spd]
            b[0].append(gid)
            b[1].append(row.white)
            b[2].append(row.black)
            b[3].append(row.score)
            b[4].append(row.timestamp)
            b[5].append(row.time_control)
            b[6].append(row.white_title)
            b[7].append(row.black_title)

    return raw_count, local_cols


def ingest_month(
    category: str,
    year_month: str,
    speeds: set[str],
    batch_size: int = 500_000,
    base_dir: str = "data",
) -> None:
    """Reads an uncompressed PGN stream from stdin and writes sorted Hive Parquet files."""
    t0 = time.perf_counter()
    valid_speeds = {s for s in speeds if s != "realtime" and filter_available_year_months(category, s, [year_month])}
    want_rt = "realtime" in speeds
    cols_by_spd: dict[str, list[list]] = {s: [[] for _ in range(8)] for s in speeds}
    writers: dict[str, pq.ParquetWriter] = {}
    tmp_files: dict[str, str] = {}

    def flush(spd: str) -> None:
        cols = cols_by_spd[spd]
        if not cols[0]:
            return
        if spd not in writers:
            tmp = f".tmp_{category}_{spd}_{year_month}.parquet"
            writers[spd] = pq.ParquetWriter(tmp, ARROW_FIELDS, compression="zstd")
            tmp_files[spd] = tmp
        writers[spd].write_table(pa.Table.from_arrays(cols, schema=ARROW_FIELDS))
        for col in cols:
            col.clear()

    def merge_worker_batch(local_cols: dict[str, list[list]]) -> None:
        for spd, w_cols in local_cols.items():
            if not w_cols[0]:
                continue
            dst = cols_by_spd[spd]
            for i in range(8):
                dst[i].extend(w_cols[i])
            if len(dst[0]) >= batch_size:
                flush(spd)

    count = 0
    next_log = 10_000_000
    workers = max(1, os.cpu_count() or 2)
    max_in_flight = workers * 2

    def maybe_log(queue_len: int) -> None:
        nonlocal next_log
        if count >= next_log:
            elapsed = time.perf_counter() - t0
            rate = count / elapsed if elapsed > 0 else 0
            print(f"    [{category} {year_month}] {count:,} games in {elapsed:.1f}s ({rate:,.0f} games/s, queue={queue_len}/{max_in_flight})...")
            next_log += 10_000_000

    print(f"  [start] Streaming {category} {year_month} via stdin across {workers} workers ({', '.join(sorted(speeds))})...")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = []
        for window in _iter_aligned_windows(sys.stdin.buffer):
            futures.append(pool.submit(_parse_window_worker, (window, valid_speeds, want_rt)))
            if len(futures) >= max_in_flight:
                raw_n, local_cols = futures.pop(0).result()
                count += raw_n
                merge_worker_batch(local_cols)
                maybe_log(len(futures))

        for fut in futures:
            raw_n, local_cols = fut.result()
            count += raw_n
            merge_worker_batch(local_cols)
            maybe_log(len(futures))

    for spd in list(cols_by_spd):
        flush(spd)
    for writer in writers.values():
        writer.close()

    parse_elapsed = time.perf_counter() - t0
    parse_rate = count / parse_elapsed if parse_elapsed > 0 else 0
    print(f"  [done]  {category} {year_month}: {count:,} games parsed in {parse_elapsed:.1f}s ({parse_rate:,.0f} games/s)")

    con = duckdb.connect()
    con.execute("SET memory_limit = '8GB'; SET threads = 2; SET temp_directory = '/tmp/duckdb_spill'; SET preserve_insertion_order = false;")
    try:
        for spd, tmp in tmp_files.items():
            dest = hive_parquet_path(category, year_month, spd, base_dir=base_dir)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            t_sort = time.perf_counter()
            try:
                con.execute(f"COPY (SELECT * FROM '{tmp}' ORDER BY timestamp ASC) TO '{dest}' (FORMAT PARQUET, COMPRESSION ZSTD);")
                (rows,) = con.execute(f"SELECT COUNT(*) FROM '{dest}'").fetchone()
                if rows == 0:
                    os.remove(dest)
                else:
                    print(f"  Saved {rows:,} {category}/{spd} games -> {dest} (sorted in {time.perf_counter() - t_sort:.1f}s)")
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
    finally:
        con.close()


def prepare_datasets_from_lichess(
    targets: list[tuple[str, str]],
    partitions: list[str],
    part_tag: str,
    date_tag: str,
    start_date: str | None = None,
    end_date: str | None = None,
    refresh: bool = False,
    batch_size: int = 500_000,
    max_workers: int = 4,
    base_dir: str = "data",
) -> dict[tuple[str, str], tuple[str, list[str]]]:
    """Resolves existing Hive Parquet shards on disk for downstream tuning and report scripts."""
    all_months: list[str] = []
    for token in expand_partitions(partitions):
        if len(token) == 4 and token.isdigit():
            all_months.extend(f"{token}-{m:02d}" for m in range(1, 13))
        else:
            year, _, month = token.partition("-")
            all_months.append(f"{year}-{month.zfill(2)}")

    ready: dict[tuple[str, str], tuple[str, list[str]]] = {}
    missing: list[str] = []

    for cat, speed in targets:
        earliest = first_available_month(cat, speed)
        active = [ym for ym in all_months if ym >= earliest]
        if not active:
            continue
        label = make_label(cat, speed, part_tag, date_tag)
        existing: list[str] = []
        for ym in active:
            out_path = hive_parquet_path(cat, ym, speed, base_dir=base_dir)
            if os.path.exists(out_path) and not refresh:
                existing.append(out_path)
            else:
                missing.append(out_path)
        if existing:
            ready[(cat, speed)] = (label, existing)

    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} Hive Parquet shard(s) (e.g. {missing[0]}). Ingest them first via: curl -fsSL <url> | pzstd -dc | python3 lichess_loader.py ..."
        )

    return ready


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest uncompressed Lichess PGN from stdin into Hive Parquet.")
    parser.add_argument("--category", nargs="+", default=["all"])
    parser.add_argument("--speed", nargs="+", default=None)
    parser.add_argument("--partitions", nargs="+", default=["2013"])
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    targets = resolve_targets(args.category, args.speed)
    months: list[str] = []
    for token in expand_partitions(args.partitions):
        if len(token) == 4 and token.isdigit():
            months.extend(f"{token}-{m:02d}" for m in range(1, 13))
        else:
            year, _, month = token.partition("-")
            months.append(f"{year}-{month.zfill(2)}")

    grouped: dict[tuple[str, str], set[str]] = defaultdict(set)
    for cat, speed in targets:
        earliest = first_available_month(cat, speed)
        for ym in sorted(set(months)):
            if ym < earliest:
                continue
            out_path = hive_parquet_path(cat, ym, speed)
            if os.path.exists(out_path):
                cached_cols = pq.read_schema(out_path).names
                if cached_cols[:1] != ["game_id"] or "white_elo" in cached_cols or "black_elo" in cached_cols:
                    os.remove(out_path)
            if args.refresh or not os.path.exists(out_path):
                grouped[(cat, ym)].add(speed)

    if len(grouped) > 1:
        raise ValueError(f"Stdin ingestion expects a single (category, year_month) per invocation, got {len(grouped)}: {sorted(grouped.keys())}")

    for (cat, ym), needed_speeds in grouped.items():
        ingest_month(cat, ym, needed_speeds)


if __name__ == "__main__":
    main()
