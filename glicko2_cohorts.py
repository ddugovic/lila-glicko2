import numpy as np
from numba import njit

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
    update_player_m1,
)
from partitions import LILA_RATING_PERIOD_DAYS

INV_SECONDS_PER_DAY = 1.0 / 86400.0
CHESS_TITLES = ("GM", "IM", "FM", "CM", "WGM", "WIM", "WFM", "WCM", "NM", "LM", "BOT")
N_TITLE_COHORTS = len(CHESS_TITLES)
TITLE_GPP_OFFSET = 26 + 2 * N_TITLE_COHORTS


@njit(fastmath=True, cache=True)
def compute_reference_rds(
    white_ids: np.ndarray,
    black_ids: np.ndarray,
    scores: np.ndarray,
    timestamps: np.ndarray,
    n_players: int,
    rankable_rd: float = STANDARD_RANKABLE_RD,
    white_adv_elo: float = STANDARD_COLOR_ADV_ELO,
    tau: float = TAU,
    warmup_games: int = 500_000,
    min_idle_days: float = 0.0,
):
    """Run Lila baseline (4.665d) once to record fixed pre-game RDs and exact Established/Rankable counts."""
    n_games = len(scores)
    ref_rd_w = np.empty(n_games, dtype=np.float32)
    ref_rd_b = np.empty(n_games, dtype=np.float32)

    min_mu = (MIN_RATING - INIT_RATING) / GLICKO2_SCALE
    max_mu = (MAX_RATING - INIT_RATING) / GLICKO2_SCALE
    max_phi = MAX_RD / GLICKO2_SCALE
    min_phi = MIN_RD / GLICKO2_SCALE
    white_adv_mu = white_adv_elo / GLICKO2_SCALE

    mus = np.zeros(n_players, dtype=np.float32)
    phis = np.full(n_players, max_phi, dtype=np.float32)
    sigmas = np.full(n_players, INIT_VOL, dtype=np.float32)
    last_played = np.full(n_players, -1, dtype=np.int32)

    ref_min_rd = np.full(n_players, 1e9, dtype=np.float32)
    eval_cnt = np.zeros(n_players, dtype=np.int32)

    for i in range(n_games):
        w, b, s_w, t = white_ids[i], black_ids[i], scores[i], timestamps[i]
        dt_w = float(t - last_played[w]) * INV_SECONDS_PER_DAY if last_played[w] >= 0 else -1.0
        dt_b = float(t - last_played[b]) * INV_SECONDS_PER_DAY if last_played[b] >= 0 else -1.0

        phi_star_w = age_phi(float(phis[w]), float(sigmas[w]), dt_w, LILA_RATING_PERIOD_DAYS, max_phi) if dt_w >= 0.0 else max_phi
        phi_star_b = age_phi(float(phis[b]), float(sigmas[b]), dt_b, LILA_RATING_PERIOD_DAYS, max_phi) if dt_b >= 0.0 else max_phi

        rd_w = np.float32(phi_star_w * GLICKO2_SCALE)
        rd_b = np.float32(phi_star_b * GLICKO2_SCALE)
        ref_rd_w[i] = rd_w
        ref_rd_b[i] = rd_b

        if i >= warmup_games:
            qualifies = True if min_idle_days <= 0.0 else ((dt_w >= min_idle_days) or (dt_b >= min_idle_days))
            if qualifies:
                eval_cnt[w] += 1
                eval_cnt[b] += 1
                if rd_w < ref_min_rd[w]:
                    ref_min_rd[w] = rd_w
                if rd_b < ref_min_rd[b]:
                    ref_min_rd[b] = rd_b

        nw_mu, nw_phi, nw_sig = update_player_m1(float(mus[w]), phi_star_w, float(sigmas[w]), float(mus[b]) - white_adv_mu, phi_star_b, s_w, tau, min_phi, min_mu, max_mu)
        nb_mu, nb_phi, nb_sig = update_player_m1(
            float(mus[b]), phi_star_b, float(sigmas[b]), float(mus[w]) + white_adv_mu, phi_star_w, 1.0 - s_w, tau, min_phi, min_mu, max_mu
        )
        mus[w], phis[w], sigmas[w] = np.float32(nw_mu), np.float32(nw_phi), np.float32(nw_sig)
        mus[b], phis[b], sigmas[b] = np.float32(nb_mu), np.float32(nb_phi), np.float32(nb_sig)
        last_played[w], last_played[b] = t, t

    est_target_n = 0
    rank_target_n = 0
    for u in range(n_players):
        if eval_cnt[u] > 0:
            m_rd = float(ref_min_rd[u])
            if m_rd < PROVISIONAL_RD:
                est_target_n += 1
                if m_rd <= rankable_rd:
                    rank_target_n += 1

    return ref_rd_w, ref_rd_b, est_target_n, rank_target_n


@njit(fastmath=True, cache=True)
def _write_gpp_quartiles(out_m: np.ndarray, offset: int, gpp_vals: np.ndarray):
    if len(gpp_vals) == 0:
        return
    q25, q50, q75 = np.quantile(gpp_vals, np.array([0.25, 0.50, 0.75]))
    out_m[offset] = float(q25)
    out_m[offset + 1] = float(q50)
    out_m[offset + 2] = float(q75)


@njit(fastmath=True, cache=True)
def _write_locked_wdl(
    out_c: np.ndarray,
    white_ids: np.ndarray,
    black_ids: np.ndarray,
    scores: np.ndarray,
    timestamps: np.ndarray,
    n_players: int,
    warmup_games: int,
    min_idle_days: float,
    in_est_lk: np.ndarray,
    in_rank_lk: np.ndarray,
):
    last_played = np.full(n_players, -1, dtype=np.int32)
    elw = eld = ell = 0
    rlw = rld = rll = 0

    for i in range(len(scores)):
        w, b, s_w, t = white_ids[i], black_ids[i], scores[i], timestamps[i]
        dt_w = float(t - last_played[w]) * INV_SECONDS_PER_DAY if last_played[w] >= 0 else -1.0
        dt_b = float(t - last_played[b]) * INV_SECONDS_PER_DAY if last_played[b] >= 0 else -1.0

        if i >= warmup_games:
            qualifies = True if min_idle_days <= 0.0 else ((dt_w >= min_idle_days) or (dt_b >= min_idle_days))
            if qualifies:
                if in_est_lk[w] and in_est_lk[b]:
                    if s_w == 1.0:
                        elw += 1
                    elif s_w == 0.5:
                        eld += 1
                    else:
                        ell += 1
                if in_rank_lk[w] and in_rank_lk[b]:
                    if s_w == 1.0:
                        rlw += 1
                    elif s_w == 0.5:
                        rld += 1
                    else:
                        rll += 1

        last_played[w], last_played[b] = t, t

    out_c[8] = elw + eld + ell
    out_c[9] = rlw + rld + rll
    out_c[16:22] = np.array([elw, eld, ell, rlw, rld, rll], dtype=np.int64)


@njit(fastmath=True, cache=True)
def summarize_player_cohorts(
    white_ids: np.ndarray,
    black_ids: np.ndarray,
    scores: np.ndarray,
    timestamps: np.ndarray,
    warmup_games: int,
    min_idle_days: float,
    all_ll_sum: np.ndarray,
    all_bs_sum: np.ndarray,
    all_cnt: np.ndarray,
    est_ll_sum: np.ndarray,
    est_bs_sum: np.ndarray,
    est_cnt: np.ndarray,
    rank_ll_sum: np.ndarray,
    rank_bs_sum: np.ndarray,
    rank_cnt: np.ndarray,
    ref_min_rd: np.ndarray,
    total_log_loss: float,
    total_brier: float,
    eval_count: int,
    est_target_n: int,
    rank_target_n: int,
    rankable_rd: float,
    rating_period_days: float,
    eval_span_days: float,
    bot_ll_sum: np.ndarray | None = None,
    bot_bs_sum: np.ndarray | None = None,
    bot_cnt: np.ndarray | None = None,
    title_player_ll_sum: np.ndarray | None = None,
    title_player_bs_sum: np.ndarray | None = None,
    title_player_cnt: np.ndarray | None = None,
    title_player_titles: np.ndarray | None = None,
):
    n_players = len(all_cnt)
    n_act = int(np.sum(all_cnt > 0))
    out_m = np.full(TITLE_GPP_OFFSET + 3 * N_TITLE_COHORTS, np.nan, dtype=np.float64)
    out_c = np.zeros(24 + 2 * N_TITLE_COHORTS, dtype=np.int64)
    out_m[0] = (total_log_loss / eval_count) if eval_count > 0 else np.nan
    out_m[1] = (total_brier / eval_count) if eval_count > 0 else np.nan
    out_c[0] = eval_count
    out_c[1] = n_act
    if bot_ll_sum is not None and bot_bs_sum is not None and bot_cnt is not None:
        n_bot = int(np.sum(bot_cnt > 0))
        if n_bot > 0:
            b_ll = np.empty(n_bot, dtype=np.float64)
            b_bs = np.empty(n_bot, dtype=np.float64)
            tot_b_games = 0
            j = 0
            for u in range(n_players):
                c = bot_cnt[u]
                if c > 0:
                    b_ll[j] = bot_ll_sum[u] / c
                    b_bs[j] = bot_bs_sum[u] / c
                    tot_b_games += c
                    j += 1
            out_m[24] = float(np.mean(b_ll))
            out_m[25] = float(np.mean(b_bs))
            out_c[22] = n_bot
            out_c[23] = tot_b_games

    if title_player_ll_sum is not None and title_player_bs_sum is not None and title_player_cnt is not None and title_player_titles is not None:
        for title_idx in range(N_TITLE_COHORTS):
            title_ll = 0.0
            title_bs = 0.0
            title_players = 0
            title_games = 0
            for u in range(len(title_player_titles)):
                c = title_player_cnt[u]
                if title_player_titles[u] == title_idx and c > 0:
                    title_ll += title_player_ll_sum[u] / c
                    title_bs += title_player_bs_sum[u] / c
                    title_players += 1
                    title_games += c
            if title_players > 0:
                out_m[26 + 2 * title_idx] = title_ll / title_players
                out_m[27 + 2 * title_idx] = title_bs / title_players
                out_c[24 + 2 * title_idx] = title_players
                out_c[25 + 2 * title_idx] = title_games
                title_gpp = np.empty(title_players, dtype=np.float64)
                j = 0
                for u in range(len(title_player_titles)):
                    c = title_player_cnt[u]
                    if title_player_titles[u] == title_idx and c > 0:
                        title_span = eval_span_days if eval_span_days > 1e-6 else 1.0
                        title_gpp[j] = (c / title_span) * rating_period_days
                        j += 1
                _write_gpp_quartiles(out_m, TITLE_GPP_OFFSET + 3 * title_idx, title_gpp)

    if n_act == 0:
        return out_m, out_c

    span = eval_span_days if eval_span_days > 1e-6 else 1.0

    # RD-Filtered Established (Top): score only player-games where pre-game RD < PROVISIONAL_RD
    n_est_top = int(np.sum(est_cnt > 0))
    if n_est_top > 0:
        e_ll = np.empty(n_est_top, dtype=np.float64)
        e_bs = np.empty(n_est_top, dtype=np.float64)
        e_gpp = np.empty(n_est_top, dtype=np.float64)
        tot_e_games = 0
        j = 0
        for u in range(n_players):
            c = est_cnt[u]
            if c > 0:
                e_ll[j] = est_ll_sum[u] / c
                e_bs[j] = est_bs_sum[u] / c
                e_gpp[j] = (c / span) * rating_period_days
                tot_e_games += c
                j += 1
        out_m[2] = float(np.mean(e_ll))
        out_m[3] = float(np.mean(e_bs))
        out_m[10] = float(PROVISIONAL_RD)
        out_c[2] = n_est_top
        out_c[6] = tot_e_games
        _write_gpp_quartiles(out_m, 12, e_gpp)

    # RD-Filtered Rankable (Top): score only player-games where pre-game RD <= rankable_rd
    n_rank_top = int(np.sum(rank_cnt > 0))
    if n_rank_top > 0:
        r_ll = np.empty(n_rank_top, dtype=np.float64)
        r_bs = np.empty(n_rank_top, dtype=np.float64)
        r_gpp = np.empty(n_rank_top, dtype=np.float64)
        tot_r_games = 0
        j = 0
        for u in range(n_players):
            c = rank_cnt[u]
            if c > 0:
                r_ll[j] = rank_ll_sum[u] / c
                r_bs[j] = rank_bs_sum[u] / c
                r_gpp[j] = (c / span) * rating_period_days
                tot_r_games += c
                j += 1
        out_m[4] = float(np.mean(r_ll))
        out_m[5] = float(np.mean(r_bs))
        out_m[11] = float(rankable_rd)
        out_c[3] = n_rank_top
        out_c[7] = tot_r_games
        _write_gpp_quartiles(out_m, 15, r_gpp)

    # Locked cohorts: fixed Lila (4.665d) players, all post-warmup games
    act_uids = np.empty(n_act, dtype=np.int32)
    p_ll = np.empty(n_act, dtype=np.float64)
    p_bs = np.empty(n_act, dtype=np.float64)
    p_ref_rd = np.empty(n_act, dtype=np.float32)
    p_gpp = np.empty(n_act, dtype=np.float64)

    j = 0
    for u in range(n_players):
        c = all_cnt[u]
        if c > 0:
            act_uids[j] = u
            p_ll[j] = all_ll_sum[u] / c
            p_bs[j] = all_bs_sum[u] / c
            p_ref_rd[j] = ref_min_rd[u]
            p_gpp[j] = (c / span) * rating_period_days
            j += 1

    in_est_lk = np.zeros(n_players, dtype=np.bool_)
    in_rank_lk = np.zeros(n_players, dtype=np.bool_)

    ref_order = np.argsort(p_ref_rd)
    n_est = min(est_target_n, n_act)
    n_rank = min(rank_target_n, n_act)

    if n_est > 0:
        est_lk_idx = ref_order[:n_est]
        out_m[6] = float(np.mean(p_ll[est_lk_idx]))
        out_m[7] = float(np.mean(p_bs[est_lk_idx]))
        out_c[4] = n_est
        _write_gpp_quartiles(out_m, 18, p_gpp[est_lk_idx])
        in_est_lk[act_uids[est_lk_idx]] = True

    if n_rank > 0:
        rank_lk_idx = ref_order[:n_rank]
        out_m[8] = float(np.mean(p_ll[rank_lk_idx]))
        out_m[9] = float(np.mean(p_bs[rank_lk_idx]))
        out_c[5] = n_rank
        _write_gpp_quartiles(out_m, 21, p_gpp[rank_lk_idx])
        in_rank_lk[act_uids[rank_lk_idx]] = True

    _write_locked_wdl(
        out_c,
        white_ids,
        black_ids,
        scores,
        timestamps,
        n_players,
        warmup_games,
        min_idle_days,
        in_est_lk,
        in_rank_lk,
    )
    return out_m, out_c
