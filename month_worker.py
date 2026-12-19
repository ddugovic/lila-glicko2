import os
import time
import urllib.error

import pyarrow as pa
import pyarrow.parquet as pq

from parquet_writer import CHUNK_SCHEMA
from partitions import filter_available_year_months
from pgn_stream import iter_pgn_headers, lichess_db_url, parse_game_id, parse_game_row


def process_single_month(
    category: str,
    year_month: str,
    month_idx: int,
    wanted_speeds: set[str],
    include_realtime: bool,
    start_date: str | None,
    end_date: str | None,
    batch_size: int,
    local_zst_path: str | None = None,
) -> dict[str, str]:
    """Parses one YYYY-MM .pgn.zst (local or remote) into per-speed temp Parquet files."""
    source = local_zst_path if local_zst_path else lichess_db_url(category, year_month)
    mode_label = "local SSD" if local_zst_path else "HTTP stream"
    t_month = time.perf_counter()
    print(f"  [start] Parsing {category} {year_month} via {mode_label} ({', '.join(sorted(wanted_speeds))})...")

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
        for tags in iter_pgn_headers(source):
            parsed += 1
            if parsed % 10_000_000 == 0:
                elapsed = time.perf_counter() - t_month
                print(f"    [{category} {year_month}] {parsed:,} games parsed ({elapsed:.0f}s)...")

            row = parse_game_row(tags, start_date=start_date, end_date=end_date)
            if row is None:
                continue

            game_speed = row[5]
            matched: list[str] = []
            if game_speed in wanted_speeds and filter_available_year_months(category, game_speed, [year_month]):
                matched.append(game_speed)
            if include_realtime and game_speed != "correspondence":
                matched.append("realtime")
            if not matched:
                continue

            game_id = parse_game_id(tags.get("Site"))
            for spd in matched:
                buf = buffers[spd]
                buf[0].append(game_id)
                for col_i in range(4):
                    buf[col_i + 1].append(row[col_i])
                buf[5].append(row[4])
                buf[6].append(row[6])
                buf[7].append(row[7])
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
        if local_zst_path and os.path.exists(local_zst_path):
            os.remove(local_zst_path)

    return written_paths
