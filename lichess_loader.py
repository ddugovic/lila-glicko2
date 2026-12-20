import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import BinaryIO, Iterator

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from partitions import expand_partitions, filter_available_year_months, first_available_month, resolve_targets
from pgn_stream import GameRow, iter_pgn_headers, lichess_db_url, parse_game_id, parse_game_row
from stdin_stream import _yield_blocks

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


def shard_path(cat: str, ym: str, spd: str, root: str = "data") -> str:
    yr, _, mo = ym.partition("-")
    return os.path.join(root, cat, f"year={yr}", f"month={mo.zfill(2)}", f"{spd}.parquet")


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


def _parse_window_worker(args: tuple[bytes, set[str], bool]) -> tuple[int, dict[str, list[list]]]:
    """Worker process: extracts headers via C-regex and buckets valid rows by speed."""
    window, valid_speeds, want_rt = args
    local_cols: dict[str, list[list]] = {s: [[] for _ in range(8)] for s in valid_speeds | ({"realtime"} if want_rt else set())}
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


def ingest_month(cat: str, ym: str, speeds: set[str], use_stdin: bool, batch_sz: int = 500_000, root: str = "data") -> None:
    t0 = time.perf_counter()
    valid_speeds = {s for s in speeds if s != "realtime" and filter_available_year_months(cat, s, [ym])}
    want_rt = "realtime" in speeds
    cols_by_spd: dict[str, list[list]] = {s: [[] for _ in range(8)] for s in speeds}
    writers: dict[str, pq.ParquetWriter] = {}
    tmp_files: dict[str, str] = {}

    def flush(spd: str) -> None:
        cols = cols_by_spd[spd]
        if not cols[0]:
            return
        if spd not in writers:
            tmp = f".tmp_{cat}_{spd}_{ym}.parquet"
            writers[spd] = pq.ParquetWriter(tmp, ARROW_FIELDS, compression="zstd")
            tmp_files[spd] = tmp
        writers[spd].write_table(pa.Table.from_arrays(cols, schema=ARROW_FIELDS))
        for c in cols:
            c.clear()

    def merge_worker_batch(local_cols: dict[str, list[list]]) -> None:
        for spd, w_cols in local_cols.items():
            if not w_cols[0]:
                continue
            dst = cols_by_spd[spd]
            for i in range(8):
                dst[i].extend(w_cols[i])
            if len(dst[0]) >= batch_sz:
                flush(spd)

    count = 0
    next_log = 10_000_000

    def maybe_log(queue_info: str = "") -> None:
        nonlocal next_log
        if count >= next_log:
            elapsed = time.perf_counter() - t0
            rate = count / elapsed if elapsed > 0 else 0
            q_str = f", {queue_info}" if queue_info else ""
            print(f"    [{cat} {ym}] {count:,} games in {elapsed:.1f}s ({rate:,.0f} games/s{q_str})...")
            next_log += 10_000_000

    if use_stdin:
        workers = max(1, os.cpu_count() or 2)
        max_in_flight = workers * 2
        print(f"  [start] Streaming {cat} {ym} via stdin across {workers} workers ({', '.join(sorted(speeds))})...")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = []
            for window in _iter_aligned_windows(sys.stdin.buffer):
                futures.append(pool.submit(_parse_window_worker, (window, valid_speeds, want_rt)))
                if len(futures) >= max_in_flight:
                    raw_n, local_cols = futures.pop(0).result()
                    count += raw_n
                    merge_worker_batch(local_cols)
                    maybe_log(f"queue={len(futures)}/{max_in_flight}")

            for fut in futures:
                raw_n, local_cols = fut.result()
                count += raw_n
                merge_worker_batch(local_cols)
                maybe_log(f"queue={len(futures)}/{max_in_flight}")
    else:
        print(f"  [start] Streaming {cat} {ym} via HTTP ({', '.join(sorted(speeds))})...")
        for tags in iter_pgn_headers(lichess_db_url(cat, ym)):
            count += 1
            maybe_log()
            row = parse_game_row(tags)
            if row is None:
                continue
            matched = [s for s in (row.speed,) if s in valid_speeds]
            if want_rt and row.speed != "correspondence":
                matched.append("realtime")
            if not matched:
                continue
            site = tags.get("Site", "")
            gid = site[20:] if len(site) == 28 and site.startswith("https://lichess.org") else parse_game_id(site)
            for spd in matched:
                b = cols_by_spd[spd]
                b[0].append(gid)
                b[1].append(row.white)
                b[2].append(row.black)
                b[3].append(row.score)
                b[4].append(row.timestamp)
                b[5].append(row.time_control)
                b[6].append(row.white_title)
                b[7].append(row.black_title)
                if len(b[0]) >= batch_sz:
                    flush(spd)

    for spd in list(cols_by_spd):
        flush(spd)
    for w in writers.values():
        w.close()

    parse_elapsed = time.perf_counter() - t0
    parse_rate = count / parse_elapsed if parse_elapsed > 0 else 0
    print(f"  [done]  {cat} {ym}: {count:,} games parsed in {parse_elapsed:.1f}s ({parse_rate:,.0f} games/s)")

    con = duckdb.connect()
    con.execute("SET memory_limit = '8GB'; SET threads = 2; SET temp_directory = '/tmp/duckdb_spill'; SET preserve_insertion_order = false;")
    try:
        for spd, tmp in tmp_files.items():
            dest = shard_path(cat, ym, spd, root)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            t_sort = time.perf_counter()
            try:
                con.execute(f"COPY (SELECT * FROM '{tmp}' ORDER BY timestamp ASC) TO '{dest}' (FORMAT PARQUET, COMPRESSION ZSTD);")
                (rows,) = con.execute(f"SELECT COUNT(*) FROM '{dest}'").fetchone()
                if rows == 0:
                    os.remove(dest)
                else:
                    print(f"  Saved {rows:,} {cat}/{spd} games -> {dest} (sorted in {time.perf_counter() - t_sort:.1f}s)")
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
    finally:
        con.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", nargs="+", default=["all"])
    ap.add_argument("--speed", nargs="+", default=None)
    ap.add_argument("--partitions", nargs="+", default=["2013"])
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--stdin", action="store_true")
    args = ap.parse_args()

    targets = resolve_targets(args.category, args.speed)
    months = [
        f"{y}-{m:02d}"
        for t in expand_partitions(args.partitions)
        for y, m in ([(int(t), m) for m in range(1, 13)] if len(t) == 4 and t.isdigit() else [(int(t.split("-")[0]), int(t.split("-")[1]))])
    ]
    for cat in sorted({c for c, _ in targets}):
        for ym in sorted(set(months)):
            needed = {s for c, s in targets if c == cat and ym >= first_available_month(c, s) and (args.refresh or not os.path.exists(shard_path(c, ym, s)))}
            if needed:
                ingest_month(cat, ym, needed, use_stdin=args.stdin)


def hive_parquet_path(category: str, year_month: str, speed: str, base_dir: str = "data") -> str:
    return shard_path(category, year_month, speed, root=base_dir)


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
    use_stdin: bool = False,
) -> dict[tuple[str, str], tuple[str, list[str]]]:
    """Ensures Hive-partitioned ZSTD Parquet shards exist for all requested targets and partitions."""
    from collections import defaultdict

    from partitions import make_label

    all_months: list[str] = []
    for token in expand_partitions(partitions):
        if len(token) == 4 and token.isdigit():
            all_months.extend(f"{token}-{m:02d}" for m in range(1, 13))
        else:
            y, _, m = token.partition("-")
            all_months.append(f"{y}-{m.zfill(2)}")

    ready: dict[tuple[str, str], tuple[str, list[str]]] = {}
    target_months: dict[tuple[str, str], list[str]] = {}
    missing_by_cat_month: dict[tuple[str, str], set[str]] = defaultdict(set)

    for cat, speed in targets:
        earliest = first_available_month(cat, speed)
        active = [ym for ym in all_months if ym >= earliest]
        if not active:
            continue
        target_months[(cat, speed)] = active
        for ym in active:
            out_path = hive_parquet_path(cat, ym, speed, base_dir=base_dir)
            if os.path.exists(out_path):
                cached_cols = pq.read_schema(out_path).names
                if cached_cols[:1] != ["game_id"] or "white_elo" in cached_cols or "black_elo" in cached_cols:
                    os.remove(out_path)
            if refresh or not os.path.exists(out_path):
                missing_by_cat_month[(cat, ym)].add(speed)

    for (cat, ym), needed_speeds in sorted(missing_by_cat_month.items()):
        ingest_month(cat, ym, needed_speeds, use_stdin=use_stdin, batch_sz=batch_size, root=base_dir)

    for (cat, speed), active in target_months.items():
        label = make_label(cat, speed, part_tag, date_tag)
        paths = [hive_parquet_path(cat, ym, speed, base_dir=base_dir) for ym in active]
        existing = [p for p in paths if os.path.exists(p)]
        if existing:
            ready[(cat, speed)] = (label, existing)

    return ready


if __name__ == "__main__":
    main()
