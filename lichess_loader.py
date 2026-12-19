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
from pgn_stream import iter_pgn_headers, lichess_db_url, parse_game_id, parse_game_row

CHUNK_SCHEMA = pa.schema(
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


def _expand_year_months(partitions: list[str]) -> list[str]:
    month_list: list[str] = []
    for token in expand_partitions(partitions):
        if len(token) == 4 and token.isdigit():
            month_list.extend(f"{token}-{m:02d}" for m in range(1, 13))
        else:
            y, _, m = token.partition("-")
            month_list.append(f"{y}-{m.zfill(2)}")
    return month_list


def hive_parquet_path(category: str, year_month: str, speed: str, base_dir: str = "data") -> str:
    year, _, month = year_month.partition("-")
    return os.path.join(base_dir, category, f"year={year}", f"month={month.zfill(2)}", f"{speed}.parquet")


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
    print(f"  [start] Streaming {category} {year_month} ({', '.join(sorted(wanted_speeds))})...")
    buffers: dict[str, list[list]] = {s: [[] for _ in range(8)] for s in wanted_speeds}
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
                pa.array(cols[2], type=pa.string()),
                pa.array(cols[3], type=pa.float64()),
                pa.array(cols[4], type=pa.int64()),
                pa.array(cols[5], type=pa.string()),
                pa.array(cols[6], type=pa.string()),
                pa.array(cols[7], type=pa.string()),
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

            matched: list[str] = []
            if row.speed in wanted_speeds and filter_available_year_months(category, row.speed, [year_month]):
                matched.append(row.speed)
            if include_realtime and row.speed != "correspondence":
                matched.append("realtime")
            if not matched:
                continue

            game_id = parse_game_id(tags.get("Site"))
            for spd in matched:
                buf = buffers[spd]
                buf[0].append(game_id)
                buf[1].append(row.white)
                buf[2].append(row.black)
                buf[3].append(row.score)
                buf[4].append(row.timestamp)
                buf[5].append(row.time_control)
                buf[6].append(row.white_title)
                buf[7].append(row.black_title)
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
    base_dir: str = "data",
) -> dict[tuple[str, str], tuple[str, list[str]]]:
    """Streams .pgn.zst dumps from database.lichess.org into Hive-partitioned ZSTD Parquet shards."""
    all_year_months = _expand_year_months(partitions)
    ready: dict[tuple[str, str], tuple[str, list[str]]] = {}
    target_months: dict[tuple[str, str], list[str]] = {}
    missing_by_cat_month: dict[tuple[str, str], set[str]] = defaultdict(set)

    for cat, speed in targets:
        earliest = first_available_month(cat, speed)
        active_months = [year_month for year_month in all_year_months if year_month >= earliest]
        skipped_months = [year_month for year_month in all_year_months if year_month < earliest]
        if skipped_months:
            span = skipped_months[0] if len(skipped_months) == 1 else f"{skipped_months[0]}..{skipped_months[-1]}"
            print(f"[{cat}/{speed}] Skipping {span} (first available: {earliest}).")
        if not active_months:
            continue

        target_months[(cat, speed)] = active_months
        for ym in active_months:
            out_path = hive_parquet_path(cat, ym, speed, base_dir=base_dir)
            if os.path.exists(out_path):
                cached_columns = pq.read_schema(out_path).names
                if cached_columns[:1] != ["game_id"] or "white_elo" in cached_columns or "black_elo" in cached_columns:
                    print(f"Rebuilding cached Hive with an outdated schema: {out_path}")
                    os.remove(out_path)
            if refresh or not os.path.exists(out_path):
                missing_by_cat_month[(cat, ym)].add(speed)

    if missing_by_cat_month:
        con = duckdb.connect()
        con.execute("SET memory_limit = '8GB';")
        con.execute("SET threads = 2;")
        con.execute("SET temp_directory = '/tmp/duckdb_spill';")
        con.execute("SET preserve_insertion_order = false;")

        try:
            by_cat: dict[str, list[tuple[str, set[str]]]] = defaultdict(list)
            for (cat, ym), speeds in sorted(missing_by_cat_month.items()):
                by_cat[cat].append((ym, speeds))

            for cat, month_jobs in by_cat.items():
                workers = min(max_workers, len(month_jobs))
                print(f"Streaming {len(month_jobs)} missing month(s) from database.lichess.org for [{cat}] ({workers} workers)...")
                t0 = time.perf_counter()

                with ProcessPoolExecutor(max_workers=workers) as pool:
                    future_to_meta = {
                        pool.submit(
                            _stream_single_month,
                            cat,
                            ym,
                            m_idx,
                            wanted_speeds,
                            "realtime" in wanted_speeds,
                            start_date,
                            end_date,
                            batch_size,
                        ): (ym, wanted_speeds)
                        for m_idx, (ym, wanted_speeds) in enumerate(month_jobs, 1)
                    }
                    for fut in as_completed(future_to_meta):
                        ym, wanted_speeds = future_to_meta[fut]
                        written_map = fut.result()
                        for spd in sorted(wanted_speeds):
                            tmp_path = written_map.get(spd)
                            if not tmp_path:
                                continue
                            out_path = hive_parquet_path(cat, ym, spd, base_dir=base_dir)
                            os.makedirs(os.path.dirname(out_path), exist_ok=True)
                            try:
                                con.execute(f"""
                                    COPY (SELECT * FROM '{tmp_path}' ORDER BY timestamp ASC)
                                    TO '{out_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
                                """)
                                (count,) = con.execute(f"SELECT COUNT(*) FROM '{out_path}'").fetchone()
                                if count == 0:
                                    os.remove(out_path)
                                else:
                                    print(f"  Saved {count:,} {cat}/{spd} games -> {out_path}")
                            finally:
                                if os.path.exists(tmp_path):
                                    os.remove(tmp_path)

                print(f"Finished {cat} extraction in {time.perf_counter() - t0:.2f}s")
        finally:
            con.close()

    for (cat, speed), active_months in target_months.items():
        label = make_label(cat, speed, part_tag, date_tag)
        paths = [hive_parquet_path(cat, ym, speed, base_dir=base_dir) for ym in active_months]
        existing = [p for p in paths if os.path.exists(p)]
        if not existing:
            print(f"  Skipping {cat}/{speed}: 0 games matched.")
            continue
        print(f"[{cat}/{speed}] Ready with {len(existing)} Hive partition(s) ({existing[0]} .. {existing[-1]})")
        ready[(cat, speed)] = (label, existing)

    return ready


def main():
    parser = argparse.ArgumentParser(description="Prepare Hive-partitioned Glicko-2 Parquet datasets from database.lichess.org.")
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
