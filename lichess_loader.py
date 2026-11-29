import os
import time
import urllib.error
from collections import defaultdict

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from partitions import expand_partitions, make_label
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
    ym_list: list[str] = []
    for token in expand_partitions(partitions):
        if len(token) == 4 and token.isdigit():
            ym_list.extend(f"{token}-{m:02d}" for m in range(1, 13))
        else:
            y, _, m = token.partition("-")
            ym_list.append(f"{y}-{m.zfill(2)}")
    return ym_list


def prepare_datasets_from_lichess(
    targets: list[tuple[str, str]],
    partitions: list[str],
    part_tag: str,
    date_tag: str,
    start_date: str | None = None,
    end_date: str | None = None,
    refresh: bool = False,
    batch_size: int = 500_000,
) -> dict[tuple[str, str], tuple[str, str]]:
    """Streams .pgn.zst dumps from database.lichess.org into sorted ZSTD Parquet files."""
    ready: dict[tuple[str, str], tuple[str, str]] = {}
    by_cat: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)

    for cat, speed in targets:
        active_parts = [p for p in partitions if int(p[:4]) >= 2017] if speed == "ultrabullet" else partitions
        if not active_parts:
            print(f"[{cat}/{speed}] Skipping: UltraBullet did not exist before 2017.")
            continue
        label = make_label(cat, speed, part_tag, date_tag)
        out_path = f"{label}_rd_tuning.parquet"
        if not refresh and os.path.exists(out_path):
            print(f"Using cached Parquet file: {out_path}")
            ready[(cat, speed)] = (label, out_path)
            continue
        by_cat[cat].append((cat, speed, label, out_path))

    if not by_cat:
        return ready

    con = duckdb.connect()
    con.execute("SET memory_limit = '8GB';")
    con.execute("SET temp_directory = '/tmp/duckdb_spill';")
    con.execute("SET preserve_insertion_order = false;")

    try:
        for cat, cat_targets in by_cat.items():
            needed_parts: set[str] = set()
            for _, speed, _, _ in cat_targets:
                active = [p for p in partitions if int(p[:4]) >= 2017] if speed == "ultrabullet" else partitions
                needed_parts.update(active)
            year_months = _expand_year_months(sorted(needed_parts))

            wanted_speeds = {speed for _, speed, _, _ in cat_targets}
            include_realtime = "realtime" in wanted_speeds
            desc = ", ".join(f"{c}/{s}" for c, s, _, _ in cat_targets)
            print(f"Streaming {len(year_months)} month(s) from database.lichess.org for [{desc}]...")
            t0 = time.perf_counter()
            parts_by_speed: dict[str, list[str]] = defaultdict(list)

            try:
                for m_idx, ym in enumerate(year_months, 1):
                    url = lichess_db_url(cat, ym)
                    print(f"  [{m_idx}/{len(year_months)}] Streaming {cat} {ym}...")
                    buffers: dict[str, list[list]] = {s: [[] for _ in range(7)] for s in wanted_speeds}
                    writers: dict[str, pq.ParquetWriter] = {}

                    def flush_speed(spd: str, month_idx: int = m_idx):
                        cols = buffers[spd]
                        if not cols[0]:
                            return
                        if spd not in writers:
                            p_path = f".tmp_lichess_{cat}_{spd}_{month_idx:04d}.parquet"
                            writers[spd] = pq.ParquetWriter(p_path, CHUNK_SCHEMA, compression="zstd")
                            parts_by_speed[spd].append(p_path)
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

                    try:
                        for tags in iter_pgn_headers(url):
                            row = parse_game_row(tags, start_date=start_date, end_date=end_date)
                            if row is None:
                                continue
                            game_speed = row[7]
                            matched: list[str] = []
                            if game_speed in wanted_speeds and not (game_speed == "ultrabullet" and int(ym[:4]) < 2017):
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
                    except urllib.error.HTTPError as exc:
                        if exc.code == 404:
                            print(f"    Skipping {cat} {ym}: HTTP 404 (not available).")
                        else:
                            raise
                    finally:
                        for w in writers.values():
                            w.close()

                for _, speed, label, out_path in cat_targets:
                    plist = parts_by_speed[speed]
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
