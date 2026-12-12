import math
import time

import duckdb
import numpy as np
from numba import get_num_threads, njit, prange

from glicko2_calc import (
    STANDARD_COLOR_ADV_ELO,
    STANDARD_RANKABLE_RD,
    TAU,
)
from glicko2_cohorts import compute_reference_rds
from glicko2_math import evaluate_rating_period


def format_duration(seconds: float) -> str:
    if seconds < 90.0:
        return f"{seconds:.1f}s"
    if seconds < 5400.0:
        return f"{seconds / 60.0:.1f} min"
    return f"{seconds / 3600.0:.2f} hr"


def load_encoded_games(parquet_path: str | list[str], include_bot_flags: bool = False):
    """Factorizes white/black usernames into contiguous 0-based int32 IDs inside DuckDB."""
    src_sql = f"'{parquet_path}'" if isinstance(parquet_path, str) else f"read_parquet({parquet_path!r})"
    con = duckdb.connect()
    con.execute("SET memory_limit = '12GB';")
    con.execute("SET temp_directory = '/tmp/duckdb_spill';")
    con.execute("SET preserve_insertion_order = false;")
    con.execute("SET threads = 2;")
    try:
        try:
            con.execute(f"SELECT white_title, black_title FROM {src_sql} LIMIT 0")
            has_titles = True
        except Exception:
            has_titles = False

        if has_titles:
            con.execute(f"""
                CREATE TEMP TABLE player_titles AS
                SELECT username, MAX(is_bot)::BOOLEAN AS is_bot
                FROM (
                    SELECT white AS username, UPPER(TRIM(COALESCE(white_title, ''))) = 'BOT' AS is_bot
                    FROM {src_sql}
                    UNION ALL
                    SELECT black AS username, UPPER(TRIM(COALESCE(black_title, ''))) = 'BOT' AS is_bot
                    FROM {src_sql}
                )
                GROUP BY username;
            """)
            con.execute(f"""
                CREATE TEMP TABLE players AS
                SELECT p.username, (ROW_NUMBER() OVER (ORDER BY p.username) - 1)::INTEGER AS id
                FROM (
                    SELECT DISTINCT username FROM player_titles
                ) p;
            """)
            con.execute("""
                CREATE TEMP TABLE player_flags AS
                SELECT p.id, COALESCE(t.is_bot, FALSE) AS is_bot
                FROM players p
                LEFT JOIN player_titles t ON t.username = p.username;
            """)
        else:
            con.execute(f"""
                CREATE TEMP TABLE players AS
                SELECT username, (ROW_NUMBER() OVER (ORDER BY username) - 1)::INTEGER AS id
                FROM (
                    SELECT white AS username FROM {src_sql}
                    UNION
                    SELECT black AS username FROM {src_sql}
                );
            """)
        (n_players,) = con.execute("SELECT COUNT(*) FROM players").fetchone()

        encoded = con.execute(f"""
            SELECT
                pw.id AS white_id,
                pb.id AS black_id,
                g.score::FLOAT AS score,
                g.timestamp::INTEGER AS timestamp
            FROM {src_sql} g
            JOIN players pw ON g.white = pw.username
            JOIN players pb ON g.black = pb.username
            ORDER BY g.timestamp ASC
        """).fetchnumpy()
        bot_flags = (
            con.execute("SELECT is_bot FROM player_flags ORDER BY id").fetchnumpy()["is_bot"].astype(np.bool_)
            if has_titles
            else np.zeros(int(n_players), dtype=np.bool_)
        )
    finally:
        con.close()

    result = (
        encoded["white_id"],
        encoded["black_id"],
        encoded["score"],
        encoded["timestamp"],
        int(n_players),
    )
    if include_bot_flags:
        return (*result, bot_flags)
    return result


@njit(parallel=True, fastmath=True, cache=True)
def _sweep_parallel(
    white_ids: np.ndarray,
    black_ids: np.ndarray,
    scores: np.ndarray,
    days: np.ndarray,
    ref_rd_w: np.ndarray,
    ref_rd_b: np.ndarray,
    n_players: int,
    est_target_n: int,
    rank_target_n: int,
    period_days_grid: np.ndarray,
    rankable_rd: float,
    white_adv_elo: float,
    tau: float,
    warmup_games: int,
    min_idle_days: float,
    bot_flags: np.ndarray,
):
    n_p = len(period_days_grid)
    metrics = np.empty((n_p, 28), dtype=np.float64)
    counts = np.empty((n_p, 24), dtype=np.int64)

    for idx in prange(n_p):
        m_row, c_row = evaluate_rating_period(
            white_ids,
            black_ids,
            scores,
            days,
            ref_rd_w,
            ref_rd_b,
            n_players,
            est_target_n=est_target_n,
            rank_target_n=rank_target_n,
            rating_period_days=period_days_grid[idx],
            rankable_rd=rankable_rd,
            white_adv_elo=white_adv_elo,
            tau=tau,
            warmup_games=warmup_games,
            min_idle_days=min_idle_days,
            bot_flags=bot_flags,
        )
        metrics[idx] = m_row
        counts[idx] = c_row

    return metrics, counts


def sweep_rating_periods(
    white_ids: np.ndarray,
    black_ids: np.ndarray,
    scores: np.ndarray,
    days: np.ndarray,
    n_players: int,
    period_days_grid: np.ndarray,
    rankable_rd: float = STANDARD_RANKABLE_RD,
    white_adv_elo: float = STANDARD_COLOR_ADV_ELO,
    tau: float = TAU,
    warmup_games: int = 500_000,
    min_idle_days: float = 0.0,
    contention_factor: float = 1.45,
    bot_flags: np.ndarray | None = None,
):
    """Computes baseline reference RDs & target player cohort counts once, then sweeps in parallel."""
    t_ref = time.perf_counter()
    ref_rd_w, ref_rd_b, est_target_n, rank_target_n = compute_reference_rds(
        white_ids,
        black_ids,
        scores,
        days,
        n_players,
        rankable_rd=rankable_rd,
        white_adv_elo=white_adv_elo,
        tau=tau,
        warmup_games=warmup_games,
        min_idle_days=min_idle_days,
    )
    ref_sec = time.perf_counter() - t_ref

    waves = math.ceil(len(period_days_grid) / max(1, active_numba_threads()))
    est_sweep_sec = ref_sec * waves * contention_factor
    print(f"Reference RDs computed in {format_duration(ref_sec)} | Est. parallel sweep: ~{format_duration(est_sweep_sec)}")

    if bot_flags is None:
        bot_flags = np.zeros(n_players, dtype=np.bool_)

    return _sweep_parallel(
        white_ids,
        black_ids,
        scores,
        days,
        ref_rd_w,
        ref_rd_b,
        n_players,
        est_target_n,
        rank_target_n,
        period_days_grid,
        rankable_rd,
        white_adv_elo,
        tau,
        warmup_games,
        min_idle_days,
        bot_flags,
    )


def active_numba_threads() -> int:
    return get_num_threads()
