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
from glicko2_cohorts import CHESS_TITLES, N_TITLE_COHORTS, TITLE_GPP_OFFSET, compute_reference_rds
from glicko2_math import evaluate_rating_period


def format_duration(seconds: float) -> str:
    if seconds < 90.0:
        return f"{seconds:.1f}s"
    if seconds < 5400.0:
        return f"{seconds / 60.0:.1f} min"
    return f"{seconds / 3600.0:.2f} hr"


def _title_id_sql(column: str) -> str:
    title_cases = " ".join(f"WHEN '{title}' THEN {idx}" for idx, title in enumerate(CHESS_TITLES))
    return f"CASE UPPER(TRIM(COALESCE({column}, ''))) {title_cases} ELSE -1 END"


def load_encoded_games(parquet_path: str | list[str], include_bot_flags: bool = False, include_title_ids: bool = False):
    """Factorizes white/black usernames into contiguous 0-based int32 IDs inside DuckDB."""
    src_sql = f"'{parquet_path}'" if isinstance(parquet_path, str) else f"read_parquet({parquet_path!r})"
    con = duckdb.connect()
    con.execute("SET memory_limit = '12GB';")
    con.execute("SET temp_directory = '/tmp/duckdb_spill';")
    con.execute("SET preserve_insertion_order = false;")
    con.execute("SET threads = 2;")
    try:
        cols = {row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {src_sql}").fetchall()}
        if {"White", "Black", "Result", "UTCDate", "UTCTime"}.issubset(cols):
            has_titles = {"WhiteTitle", "BlackTitle"}.issubset(cols)
            title_select = "COALESCE(WhiteTitle, '') AS white_title, COALESCE(BlackTitle, '') AS black_title" if has_titles else "'' AS white_title, '' AS black_title"
            con.execute(f"""
                CREATE TEMP VIEW normalized_games AS
                SELECT
                    White AS white,
                    Black AS black,
                    CASE Result WHEN '1-0' THEN 1.0 WHEN '0-1' THEN 0.0 ELSE 0.5 END AS score,
                    (epoch(UTCDate) + epoch(UTCTime))::BIGINT AS timestamp,
                    {title_select}
                FROM {src_sql}
                WHERE White IS NOT NULL
                  AND Black IS NOT NULL
                  AND Result IN ('1-0', '0-1', '1/2-1/2')
                  AND UTCDate IS NOT NULL
                  AND UTCTime IS NOT NULL;
            """)
        else:
            has_titles = {"white_title", "black_title"}.issubset(cols)
            title_select = "COALESCE(white_title, '') AS white_title, COALESCE(black_title, '') AS black_title" if has_titles else "'' AS white_title, '' AS black_title"
            con.execute(f"""
                CREATE TEMP VIEW normalized_games AS
                SELECT
                    white,
                    black,
                    score,
                    timestamp,
                    {title_select}
                FROM {src_sql};
            """)

        con.execute("""
            CREATE TEMP TABLE players AS
            SELECT username, (ROW_NUMBER() OVER (ORDER BY username) - 1)::INTEGER AS id
            FROM (
                SELECT white AS username FROM normalized_games
                UNION
                SELECT black AS username FROM normalized_games
            );
        """)

        if has_titles:
            con.execute(f"""
                CREATE TEMP TABLE title_players AS
                SELECT username, title_id,
                    (ROW_NUMBER() OVER (ORDER BY username, title_id) - 1)::INTEGER AS cohort_player_id
                FROM (
                    SELECT DISTINCT username, title_id
                    FROM (
                        SELECT white AS username, {_title_id_sql("white_title")} AS title_id
                        FROM normalized_games
                        UNION ALL
                        SELECT black AS username, {_title_id_sql("black_title")} AS title_id
                        FROM normalized_games
                    )
                    WHERE title_id >= 0
                );
            """)
            con.execute("""
                CREATE TEMP TABLE player_flags AS
                SELECT p.id, COALESCE(MAX(t.title_id = 10), FALSE) AS is_bot
                FROM players p
                LEFT JOIN title_players t ON t.username = p.username
                GROUP BY p.id;
            """)
        (n_players,) = con.execute("SELECT COUNT(*) FROM players").fetchone()

        title_columns = ""
        title_joins = ""
        if has_titles:
            title_columns = """,
                COALESCE(ptw.cohort_player_id, -1)::INTEGER AS white_title_player_id,
                COALESCE(ptb.cohort_player_id, -1)::INTEGER AS black_title_player_id
            """
            title_joins = f"""
                LEFT JOIN title_players ptw
                    ON ptw.username = g.white AND ptw.title_id = {_title_id_sql("g.white_title")}
                LEFT JOIN title_players ptb
                    ON ptb.username = g.black AND ptb.title_id = {_title_id_sql("g.black_title")}
            """

        encoded = con.execute(f"""
            SELECT
                pw.id AS white_id,
                pb.id AS black_id,
                g.score::FLOAT AS score,
                g.timestamp::INTEGER AS timestamp
                {title_columns}
            FROM normalized_games g
            JOIN players pw ON g.white = pw.username
            JOIN players pb ON g.black = pb.username
            {title_joins}
            ORDER BY g.timestamp ASC
        """).fetchnumpy()
        if has_titles:
            white_title_player_ids = encoded.pop("white_title_player_id")
            black_title_player_ids = encoded.pop("black_title_player_id")
            title_player_titles = con.execute("SELECT title_id FROM title_players ORDER BY cohort_player_id").fetchnumpy()["title_id"].astype(np.int8)
        else:
            white_title_player_ids = np.full(len(encoded["score"]), -1, dtype=np.int32)
            black_title_player_ids = np.full(len(encoded["score"]), -1, dtype=np.int32)
            title_player_titles = np.empty(0, dtype=np.int8)
        bot_flags = (
            con.execute("SELECT is_bot FROM player_flags ORDER BY id").fetchnumpy()["is_bot"].astype(np.bool_) if has_titles else np.zeros(int(n_players), dtype=np.bool_)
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
    if include_bot_flags and include_title_ids:
        return (*result, bot_flags, white_title_player_ids, black_title_player_ids, title_player_titles)
    if include_bot_flags:
        return (*result, bot_flags)
    if include_title_ids:
        return (*result, white_title_player_ids, black_title_player_ids, title_player_titles)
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
    white_title_player_ids: np.ndarray,
    black_title_player_ids: np.ndarray,
    title_player_titles: np.ndarray,
):
    n_p = len(period_days_grid)
    metrics = np.empty((n_p, TITLE_GPP_OFFSET + 3 * N_TITLE_COHORTS), dtype=np.float64)
    counts = np.empty((n_p, 24 + 2 * N_TITLE_COHORTS), dtype=np.int64)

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
            white_title_player_ids=white_title_player_ids,
            black_title_player_ids=black_title_player_ids,
            title_player_titles=title_player_titles,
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
    white_title_player_ids: np.ndarray | None = None,
    black_title_player_ids: np.ndarray | None = None,
    title_player_titles: np.ndarray | None = None,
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
    if white_title_player_ids is None:
        white_title_player_ids = np.full(len(scores), -1, dtype=np.int32)
    if black_title_player_ids is None:
        black_title_player_ids = np.full(len(scores), -1, dtype=np.int32)
    if title_player_titles is None:
        title_player_titles = np.empty(0, dtype=np.int8)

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
        white_title_player_ids,
        black_title_player_ids,
        title_player_titles,
    )


def active_numba_threads() -> int:
    return get_num_threads()
