import os

import duckdb
import pyarrow as pa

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


def hive_parquet_path(category: str, year_month: str, speed: str, base_dir: str = "data") -> str:
    year, _, month = year_month.partition("-")
    return os.path.join(
        base_dir,
        category,
        f"year={year}",
        f"month={month.zfill(2)}",
        f"{speed}.parquet",
    )


def create_duckdb_connection() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET memory_limit = '8GB';")
    con.execute("SET threads = 2;")
    con.execute("SET temp_directory = '/tmp/duckdb_spill';")
    con.execute("SET preserve_insertion_order = false;")
    return con


def save_sorted_parquet(
    con: duckdb.DuckDBPyConnection,
    tmp_path: str,
    out_path: str,
    category: str,
    speed: str,
) -> None:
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
            print(f"  Saved {count:,} {category}/{speed} games -> {out_path}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
