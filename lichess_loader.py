import argparse
import os
import time
import urllib.error
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from partitions import expand_partitions, filter_available_year_months, first_available_month, make_label, resolve_targets
from pgn_stream import iter_pgn_headers, lichess_db_url, parse_game_row

CHUNK_SCHEMA = pa.schema(
    [
        ("white", pa.string()),
        ("black", pa.string()),
        ("score", pa.float64()),
        ("timestamp", pa.int64()),
        ("white_elo", pa.int32()),
        ("black_elo", pa.int32()),
        ("time_control", pa.string()),
    ]
)


def _expand_year_months(partitions: list[str]) -> list[str]:
    month_list: list[str] = []
    for token in expand_partitions(partitions):
        if len(token) == 4 and token.isdigit():
            month_list.extend(f"{token}-{m:02d}" for m in range(1, 13))
        else:
            y, _, m = token.partition("-")
            month_list.append(f"{y}-{m.zfill(2)}")
    return month_list


def _stream_single_month(
    category: str,
    year_month: str,
    month_idx: int,
    wanted_speeds: set[str],
    include_realtime: bool,
    start_date: str | None,
    end_date: str | None,
    batch_size: int,
) -> dict[str, str]:
    """Worker function: streams one YYYY-MM .pgn.zst into per-speed temp Parquet files."""
    url = lichess_db_url(category, year_month)
    t_month = time.perf_counter()
    print(f"  [start] Streaming {category} {year_month}...")
    buffers: dict[str, list[list]] = {s: [[] for _ in range(7)] for s in wanted_speeds}
    writers: dict[str, pq.ParquetWriter] = {}
    written_paths: dict[str, str] = {}

    def flush_speed(spd: str):
        cols = buffers[spd]
        if not cols[0]:
            return
        if spd not in writers:
            p_path = f".tmp_lichess_{category}_{spd}_{month_idx:04d}.parquet"
            writers[spd] = pq.ParquetWriter(p_path, CHUNK_SCHEMA, compression="zstd")
            written_paths[spd] = p_path
        table = pa.Table.from_arrays(
            [
                pa.array(cols[0], type=pa.string()),
                pa.array(cols[1], type=pa.string()),
                pa.array(cols[2], type=pa.float64()),
                pa.array(cols[3], type=pa.int64()),
                pa.array(cols[4], type=pa.int32()),
                pa.array(cols[5], type=pa.int32()),
                pa.array(cols[6], type=pa.string()),
            ],
            schema=CHUNK_SCHEMA,
        )
        writers[spd].write_table(table)
        for col in cols:
            col.clear()

    parsed = 0
    try:
        for tags in iter_pgn_headers(url):
            parsed += 1
            if parsed % 10_000_000 == 0:
                print(f"    [{category} {year_month}] {parsed:,} games parsed ({time.perf_counter() - t_month:.0f}s)...")
            row = parse_game_row(tags, start_date=start_date, end_date=end_date)
            if row is None:
                continue
            game_speed = row[7]
            matched: list[str] = []
            if game_speed in wanted_speeds and filter_available_year_months(category, game_speed, [year_month]):
                matched.append(game_speed)
            if include_realtime and game_speed != "correspondence":
                matched.append("realtime")

            for spd in matched:
                buf = buffers[spd]
                for col_i in range(7):
                    buf[col_i].append(row[col_i])
                if len(buf[0]) >= batch_size:
                    flush_speed(spd)

        for spd in list(buffers):
            flush_speed(spd)
        print(f"  [done]  {category} {year_month}: {parsed:,} games in {time.perf_counter() - t_month:.1f}s")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            print(f"  [skip]  {category} {year_month}: HTTP 404 (not available).")
        else:
            raise
    finally:
        for w in writers.values():
            w.close()

    return written_paths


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
) -> dict[tuple[str, str], tuple[str, str]]:
    """Streams .pgn.zst dumps from database.lichess.org into sorted ZSTD Parquet files."""
    all_year_months = _expand_year_months(partitions)
    ready: dict[tuple[str, str], tuple[str, str]] = {}
    by_cat: dict[str, list[tuple[str, str, str, str, list[str]]]] = defaultdict(list)

    for cat, speed in targets:
        earliest = first_available_month(cat, speed)
        active_months = [year_month for year_month in all_year_months if year_month >= earliest]
        skipped_months = [year_month for year_month in all_year_months if year_month < earliest]
        if skipped_months:
            span = skipped_months[0] if len(skipped_months) == 1 else f"{skipped_months[0]}..{skipped_months[-1]}"
            print(f"[{cat}/{speed}] Skipping {span} (first available: {earliest}).")
        if not active_months:
            continue

        label = make_label(cat, speed, part_tag, date_tag)
        out_path = f"{label}_rd_tuning.parquet"
        if not refresh and os.path.exists(out_path):
            print(f"Using cached Parquet file: {out_path}")
            ready[(cat, speed)] = (label, out_path)
            continue
        by_cat[cat].append((cat, speed, label, out_path, active_months))

    if not by_cat:
        return ready

    con = duckdb.connect()
    con.execute("SET memory_limit = '8GB';")
    con.execute("SET temp_directory = '/tmp/duckdb_spill';")
    con.execute("SET preserve_insertion_order = false;")

    try:
        for cat, cat_targets in by_cat.items():
            needed_months = sorted({year_month for _, _, _, _, months in cat_targets for year_month in months})
            wanted_speeds = {speed for _, speed, _, _, _ in cat_targets}
            include_realtime = "realtime" in wanted_speeds
            desc = ", ".join(f"{c}/{s}" for c, s, _, _, _ in cat_targets)
            workers = min(max_workers, len(needed_months))
            print(f"Streaming {len(needed_months)} month(s) from database.lichess.org for [{desc}] ({workers} workers)...")
            t0 = time.perf_counter()
            parts_by_speed: dict[str, list[str]] = defaultdict(list)

            try:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    futures = [
                        pool.submit(
                            _stream_single_month,
                            cat,
                            year_month,
                            m_idx,
                            wanted_speeds,
                            include_realtime,
                            start_date,
                            end_date,
                            batch_size,
                        )
                        for m_idx, year_month in enumerate(needed_months, 1)
                    ]
                    for fut in as_completed(futures):
                        for spd, p_path in fut.result().items():
                            parts_by_speed[spd].append(p_path)

                for _, speed, label, out_path, _ in cat_targets:
                    plist = sorted(parts_by_speed[speed])
                    if not plist:
                        print(f"  Skipping {cat}/{speed}: 0 games matched.")
                        continue
                    try:
                        con.execute(f"""
                            COPY (SELECT * FROM read_parquet({plist}) ORDER BY timestamp ASC)
                            TO '{out_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
                        """)
                    finally:
                        for p in plist:
                            if os.path.exists(p):
                                os.remove(p)

                    count, first_ts, last_ts = con.execute(f"SELECT COUNT(*), MIN(to_timestamp(timestamp)), MAX(to_timestamp(timestamp)) FROM '{out_path}'").fetchone()
                    if count == 0:
                        os.remove(out_path)
                        print(f"  Skipping {cat}/{speed}: 0 games matched.")
                    else:
                        print(f"  Saved {count:,} {cat}/{speed} games ({first_ts} to {last_ts})")
                        ready[(cat, speed)] = (label, out_path)
            finally:
                for plist in parts_by_speed.values():
                    for p in plist:
                        if os.path.exists(p):
                            os.remove(p)

            print(f"Finished {cat} extraction in {time.perf_counter() - t0:.2f}s")
    finally:
        con.close()

    return ready


def main():
    parser = argparse.ArgumentParser(description="Prepare Glicko-2 Parquet datasets from database.lichess.org.")
    parser.add_argument("--category", type=str, nargs="+", default=["all"])
    parser.add_argument("--speed", type=str, nargs="+", default=None)
    parser.add_argument("--partitions", type=str, nargs="+", default=["2013"])
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    targets = resolve_targets(args.category, args.speed)
    partitions = expand_partitions(args.partitions)
    first_part = next(iter(partitions))
    part_tag = first_part if len(partitions) == 1 else f"{first_part}-to-{partitions[-1]}"
    prepare_datasets_from_lichess(
        targets=targets,
        partitions=partitions,
        part_tag=part_tag,
        date_tag="",
        refresh=args.refresh,
    )


if __name__ == "__main__":
    main()
