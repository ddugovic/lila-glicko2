import math

import numpy as np
from numba import njit, prange

from glicko2_calc import (
    GLICKO2_SCALE,
    INIT_RATING,
    INIT_VOL,
    MAX_RATING,
    MAX_RD,
    MIN_RATING,
    MIN_RD,
    PROVISIONAL_RD,
    STANDARD_COLOR_ADV_ELO,
    STANDARD_RANKABLE_RD,
    TAU,
    age_phi,
    expected_score,
    update_player_m1,
)
from glicko2_cohorts import summarize_player_cohorts
from partitions import LILA_RATING_PERIOD_DAYS

INV_SECONDS_PER_DAY = 1.0 / 86400.0


@njit(fastmath=True, cache=True)
def evaluate_rating_period(
    white_ids: np.ndarray,
    black_ids: np.ndarray,
    scores: np.ndarray,
    timestamps: np.ndarray,
    ref_rd_w: np.ndarray,
    ref_rd_b: np.ndarray,
    n_players: int,
    est_target_n: int,
    rank_target_n: int,
    rating_period_days: float = LILA_RATING_PERIOD_DAYS,
    rankable_rd: float = STANDARD_RANKABLE_RD,
    white_adv_elo: float = STANDARD_COLOR_ADV_ELO,
    tau: float = TAU,
    warmup_games: int = 500_000,
    min_idle_days: float = 0.0,
    bot_flags: np.ndarray | None = None,
    white_title_player_ids: np.ndarray | None = None,
    black_title_player_ids: np.ndarray | None = None,
    title_player_titles: np.ndarray | None = None,
):
    """Simulate full game stream for a candidate rating_period_days."""
    min_mu = (MIN_RATING - INIT_RATING) / GLICKO2_SCALE
    max_mu = (MAX_RATING - INIT_RATING) / GLICKO2_SCALE
    max_phi = MAX_RD / GLICKO2_SCALE
    min_phi = MIN_RD / GLICKO2_SCALE
    white_adv_mu = white_adv_elo / GLICKO2_SCALE

    mus = np.zeros(n_players, dtype=np.float32)
    phis = np.full(n_players, max_phi, dtype=np.float32)
    sigmas = np.full(n_players, INIT_VOL, dtype=np.float32)
    last_played = np.full(n_players, -1, dtype=np.int32)

    all_ll_sum = np.zeros(n_players, dtype=np.float64)
    all_bs_sum = np.zeros(n_players, dtype=np.float64)
    all_cnt = np.zeros(n_players, dtype=np.int32)
    est_ll_sum = np.zeros(n_players, dtype=np.float64)
    est_bs_sum = np.zeros(n_players, dtype=np.float64)
    est_cnt = np.zeros(n_players, dtype=np.int32)
    rank_ll_sum = np.zeros(n_players, dtype=np.float64)
    rank_bs_sum = np.zeros(n_players, dtype=np.float64)
    rank_cnt = np.zeros(n_players, dtype=np.int32)
    bot_ll_sum = np.zeros(n_players, dtype=np.float64)
    bot_bs_sum = np.zeros(n_players, dtype=np.float64)
    bot_cnt = np.zeros(n_players, dtype=np.int32)
    if title_player_titles is None:
        title_player_titles = np.empty(0, dtype=np.int8)
    title_player_ll_sum = np.zeros(len(title_player_titles), dtype=np.float64)
    title_player_bs_sum = np.zeros(len(title_player_titles), dtype=np.float64)
    title_player_cnt = np.zeros(len(title_player_titles), dtype=np.int32)
    ref_min_rd = np.full(n_players, 1e9, dtype=np.float32)

    total_log_loss, total_brier, eval_count = 0.0, 0.0, 0
    if bot_flags is None:
        bot_flags = np.zeros(n_players, dtype=np.bool_)
    first_eval_ts = -1
    last_eval_ts = -1

    for i in range(len(scores)):
        w, b, s_w, t = white_ids[i], black_ids[i], scores[i], timestamps[i]
        dt_w = float(t - last_played[w]) * INV_SECONDS_PER_DAY if last_played[w] >= 0 else -1.0
        dt_b = float(t - last_played[b]) * INV_SECONDS_PER_DAY if last_played[b] >= 0 else -1.0

        phi_star_w = age_phi(float(phis[w]), float(sigmas[w]), dt_w, rating_period_days, max_phi) if dt_w >= 0.0 else max_phi
        phi_star_b = age_phi(float(phis[b]), float(sigmas[b]), dt_b, rating_period_days, max_phi) if dt_b >= 0.0 else max_phi

        phi_comb = math.sqrt(phi_star_w * phi_star_w + phi_star_b * phi_star_b)
        e_pred = expected_score(float(mus[w]) + white_adv_mu, float(mus[b]), phi_comb)

        if i >= warmup_games:
            qualifies = True if min_idle_days <= 0.0 else ((dt_w >= min_idle_days) or (dt_b >= min_idle_days))
            if qualifies:
                if first_eval_ts < 0:
                    first_eval_ts = int(t)
                last_eval_ts = int(t)

                p = min(max(e_pred, 1e-12), 1.0 - 1e-12)
                g_ll = -(s_w * math.log(p) + (1.0 - s_w) * math.log(1.0 - p))
                err = s_w - e_pred
                g_bs = err * err

                total_log_loss += g_ll
                total_brier += g_bs
                eval_count += 1

                if bot_flags[w]:
                    bot_ll_sum[w] += g_ll
                    bot_bs_sum[w] += g_bs
                    bot_cnt[w] += 1
                if bot_flags[b]:
                    bot_ll_sum[b] += g_ll
                    bot_bs_sum[b] += g_bs
                    bot_cnt[b] += 1
                title_player_w = white_title_player_ids[i] if white_title_player_ids is not None else -1
                if title_player_w >= 0:
                    title_player_ll_sum[title_player_w] += g_ll
                    title_player_bs_sum[title_player_w] += g_bs
                    title_player_cnt[title_player_w] += 1
                title_player_b = black_title_player_ids[i] if black_title_player_ids is not None else -1
                if title_player_b >= 0:
                    title_player_ll_sum[title_player_b] += g_ll
                    title_player_bs_sum[title_player_b] += g_bs
                    title_player_cnt[title_player_b] += 1

                rd_w = float(phi_star_w * GLICKO2_SCALE)
                rd_b = float(phi_star_b * GLICKO2_SCALE)
                fix_w = ref_rd_w[i]
                fix_b = ref_rd_b[i]

                all_ll_sum[w] += g_ll
                all_bs_sum[w] += g_bs
                all_cnt[w] += 1
                all_ll_sum[b] += g_ll
                all_bs_sum[b] += g_bs
                all_cnt[b] += 1

                if fix_w < ref_min_rd[w]:
                    ref_min_rd[w] = fix_w
                if fix_b < ref_min_rd[b]:
                    ref_min_rd[b] = fix_b

                if rd_w < PROVISIONAL_RD:
                    est_ll_sum[w] += g_ll
                    est_bs_sum[w] += g_bs
                    est_cnt[w] += 1
                    if rd_w <= rankable_rd:
                        rank_ll_sum[w] += g_ll
                        rank_bs_sum[w] += g_bs
                        rank_cnt[w] += 1

                if rd_b < PROVISIONAL_RD:
                    est_ll_sum[b] += g_ll
                    est_bs_sum[b] += g_bs
                    est_cnt[b] += 1
                    if rd_b <= rankable_rd:
                        rank_ll_sum[b] += g_ll
                        rank_bs_sum[b] += g_bs
                        rank_cnt[b] += 1

        nw_mu, nw_phi, nw_sig = update_player_m1(float(mus[w]), phi_star_w, float(sigmas[w]), float(mus[b]) - white_adv_mu, phi_star_b, s_w, tau, min_phi, min_mu, max_mu)
        nb_mu, nb_phi, nb_sig = update_player_m1(
            float(mus[b]), phi_star_b, float(sigmas[b]), float(mus[w]) + white_adv_mu, phi_star_w, 1.0 - s_w, tau, min_phi, min_mu, max_mu
        )
        mus[w], phis[w], sigmas[w] = np.float32(nw_mu), np.float32(nw_phi), np.float32(nw_sig)
        mus[b], phis[b], sigmas[b] = np.float32(nb_mu), np.float32(nb_phi), np.float32(nb_sig)
        last_played[w], last_played[b] = t, t

    eval_span = float(last_eval_ts - first_eval_ts) * INV_SECONDS_PER_DAY if first_eval_ts >= 0 else 1.0
    return summarize_player_cohorts(
        white_ids,
        black_ids,
        scores,
        timestamps,
        warmup_games,
        min_idle_days,
        all_ll_sum,
        all_bs_sum,
        all_cnt,
        est_ll_sum,
        est_bs_sum,
        est_cnt,
        rank_ll_sum,
        rank_bs_sum,
        rank_cnt,
        ref_min_rd,
        total_log_loss,
        total_brier,
        eval_count,
        est_target_n,
        rank_target_n,
        rankable_rd,
        rating_period_days,
        eval_span,
        bot_ll_sum,
        bot_bs_sum,
        bot_cnt,
        title_player_ll_sum,
        title_player_bs_sum,
        title_player_cnt,
        title_player_titles,
    )


@njit(parallel=True, cache=True)
def sweep_color_advantages(
    white_ids: np.ndarray,
    black_ids: np.ndarray,
    scores: np.ndarray,
    timestamps: np.ndarray,
    ref_rd_w: np.ndarray,
    ref_rd_b: np.ndarray,
    n_players: int,
    est_target_n: int,
    rank_target_n: int,
    adv_grid: np.ndarray,
    rankable_rd: float = STANDARD_RANKABLE_RD,
    warmup_games: int = 500_000,
):
    """Evaluate a 1D grid of white_adv_elo values in parallel across CPU cores."""
    n_pts = len(adv_grid)
    game_ll = np.empty(n_pts, dtype=np.float64)
    game_bs = np.empty(n_pts, dtype=np.float64)
    est_lk_ll = np.empty(n_pts, dtype=np.float64)
    rank_lk_ll = np.empty(n_pts, dtype=np.float64)

    for idx in prange(n_pts):
        m, _ = evaluate_rating_period(
            white_ids,
            black_ids,
            scores,
            timestamps,
            ref_rd_w,
            ref_rd_b,
            n_players,
            est_target_n=est_target_n,
            rank_target_n=rank_target_n,
            rating_period_days=LILA_RATING_PERIOD_DAYS,
            rankable_rd=rankable_rd,
            white_adv_elo=float(adv_grid[idx]),
            warmup_games=warmup_games,
        )
        game_ll[idx] = m[0]
        game_bs[idx] = m[1]
        est_lk_ll[idx] = m[6]
        rank_lk_ll[idx] = m[8]

    return game_ll, game_bs, est_lk_ll, rank_lk_ll
