import math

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
    TAU,
    age_phi,
    update_player_m1,
)
from partitions import LILA_RATING_PERIOD_DAYS

INV_PI_SQ_3 = 3.0 / (math.pi * math.pi)


@njit(fastmath=True, cache=True)
def build_quintile_masks(
    white_ids: np.ndarray,
    black_ids: np.ndarray,
    scores: np.ndarray,
    timestamps: np.ndarray,
    n_players: int,
    rankable_rd: float,
    warmup_games: int,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Runs baseline (white_adv=0) once to lock central quintile (Q40..Q60) and 1500-centered quintile game masks."""
    n_games = len(scores)
    min_mu = (MIN_RATING - INIT_RATING) / GLICKO2_SCALE
    max_mu = (MAX_RATING - INIT_RATING) / GLICKO2_SCALE
    max_phi = MAX_RD / GLICKO2_SCALE
    min_phi = MIN_RD / GLICKO2_SCALE

    mus = np.zeros(n_players, dtype=np.float32)
    phis = np.full(n_players, max_phi, dtype=np.float32)
    sigmas = np.full(n_players, INIT_VOL, dtype=np.float32)
    last_played = np.full(n_players, -1, dtype=np.int32)

    pre_elo_w = np.full(n_games, np.nan, dtype=np.float32)
    pre_elo_b = np.full(n_games, np.nan, dtype=np.float32)
    both_conv = np.zeros(n_games, dtype=np.bool_)

    conv_elos = np.empty(max(1, (n_games - warmup_games) * 2), dtype=np.float32)
    n_conv = 0

    for i in range(n_games):
        w, b, s_w, t = white_ids[i], black_ids[i], scores[i], timestamps[i]
        dt_w = float(t - last_played[w]) / 86400.0 if last_played[w] >= 0 else -1.0
        dt_b = float(t - last_played[b]) / 86400.0 if last_played[b] >= 0 else -1.0

        phi_star_w = age_phi(float(phis[w]), float(sigmas[w]), dt_w, LILA_RATING_PERIOD_DAYS, max_phi) if dt_w >= 0.0 else max_phi
        phi_star_b = age_phi(float(phis[b]), float(sigmas[b]), dt_b, LILA_RATING_PERIOD_DAYS, max_phi) if dt_b >= 0.0 else max_phi

        mu_w = float(mus[w])
        mu_b = float(mus[b])

        if i >= warmup_games:
            cw = phi_star_w * GLICKO2_SCALE <= rankable_rd
            cb = phi_star_b * GLICKO2_SCALE <= rankable_rd
            ew = np.float32(mu_w * GLICKO2_SCALE + INIT_RATING)
            eb = np.float32(mu_b * GLICKO2_SCALE + INIT_RATING)
            pre_elo_w[i] = ew
            pre_elo_b[i] = eb
            if cw:
                conv_elos[n_conv] = ew
                n_conv += 1
            if cb:
                conv_elos[n_conv] = eb
                n_conv += 1
            if cw and cb:
                both_conv[i] = True

        nw_mu, nw_phi, nw_sig = update_player_m1(mu_w, phi_star_w, float(sigmas[w]), mu_b, phi_star_b, s_w, TAU, min_phi, min_mu, max_mu)
        nb_mu, nb_phi, nb_sig = update_player_m1(mu_b, phi_star_b, float(sigmas[b]), mu_w, phi_star_w, 1.0 - s_w, TAU, min_phi, min_mu, max_mu)
        mus[w], phis[w], sigmas[w] = np.float32(nw_mu), np.float32(nw_phi), np.float32(nw_sig)
        mus[b], phis[b], sigmas[b] = np.float32(nb_mu), np.float32(nb_phi), np.float32(nb_sig)
        last_played[w], last_played[b] = t, t

    q40_mask = np.zeros(n_games, dtype=np.bool_)
    nom_mask = np.zeros(n_games, dtype=np.bool_)
    if n_conv == 0:
        return q40_mask, nom_mask, float(INIT_RATING), float(INIT_RATING), float(INIT_RATING)

    elos_f64 = conv_elos[:n_conv].astype(np.float64)
    q40, q50, q60 = np.quantile(elos_f64, np.array([0.40, 0.50, 0.60]))
    # 1500-centered quintile: 20% of converged player-games closest to 1500 Elo
    nom_radius = float(np.quantile(np.abs(elos_f64 - INIT_RATING), 0.20))

    for i in range(warmup_games, n_games):
        if both_conv[i]:
            ew = float(pre_elo_w[i])
            eb = float(pre_elo_b[i])
            if q40 <= ew <= q60 and q40 <= eb <= q60:
                q40_mask[i] = True
            if abs(ew - INIT_RATING) <= nom_radius and abs(eb - INIT_RATING) <= nom_radius:
                nom_mask[i] = True

    return q40_mask, nom_mask, float(q40), float(q50), float(q60)


@njit(fastmath=True, cache=True)
def eval_masked_ll(
    white_ids: np.ndarray,
    black_ids: np.ndarray,
    scores: np.ndarray,
    timestamps: np.ndarray,
    n_players: int,
    white_adv_elo: float,
    game_mask: np.ndarray,
) -> float:
    """Evaluates mean log-loss over a fixed boolean game_mask."""
    n_games = len(scores)
    min_mu = (MIN_RATING - INIT_RATING) / GLICKO2_SCALE
    max_mu = (MAX_RATING - INIT_RATING) / GLICKO2_SCALE
    max_phi = MAX_RD / GLICKO2_SCALE
    min_phi = MIN_RD / GLICKO2_SCALE
    white_adv_mu = white_adv_elo / GLICKO2_SCALE

    mus = np.zeros(n_players, dtype=np.float32)
    phis = np.full(n_players, max_phi, dtype=np.float32)
    sigmas = np.full(n_players, INIT_VOL, dtype=np.float32)
    last_played = np.full(n_players, -1, dtype=np.int32)

    ll_sum = 0.0
    cnt = 0

    for i in range(n_games):
        w, b, s_w, t = white_ids[i], black_ids[i], scores[i], timestamps[i]
        dt_w = float(t - last_played[w]) / 86400.0 if last_played[w] >= 0 else -1.0
        dt_b = float(t - last_played[b]) / 86400.0 if last_played[b] >= 0 else -1.0

        phi_star_w = age_phi(float(phis[w]), float(sigmas[w]), dt_w, LILA_RATING_PERIOD_DAYS, max_phi) if dt_w >= 0.0 else max_phi
        phi_star_b = age_phi(float(phis[b]), float(sigmas[b]), dt_b, LILA_RATING_PERIOD_DAYS, max_phi) if dt_b >= 0.0 else max_phi

        mu_w = float(mus[w])
        mu_b = float(mus[b])

        if game_mask[i]:
            g_b = 1.0 / math.sqrt(1.0 + INV_PI_SQ_3 * phi_star_b * phi_star_b)
            p = 1.0 / (1.0 + math.exp(-g_b * (mu_w - (mu_b - white_adv_mu))))
            p = min(max(p, 1e-12), 1.0 - 1e-12)
            ll_sum += -(s_w * math.log(p) + (1.0 - s_w) * math.log(1.0 - p))
            cnt += 1

        nw_mu, nw_phi, nw_sig = update_player_m1(mu_w, phi_star_w, float(sigmas[w]), mu_b - white_adv_mu, phi_star_b, s_w, TAU, min_phi, min_mu, max_mu)
        nb_mu, nb_phi, nb_sig = update_player_m1(mu_b, phi_star_b, float(sigmas[b]), mu_w + white_adv_mu, phi_star_w, 1.0 - s_w, TAU, min_phi, min_mu, max_mu)
        mus[w], phis[w], sigmas[w] = np.float32(nw_mu), np.float32(nw_phi), np.float32(nw_sig)
        mus[b], phis[b], sigmas[b] = np.float32(nb_mu), np.float32(nb_phi), np.float32(nb_sig)
        last_played[w], last_played[b] = t, t

    return ll_sum / cnt if cnt > 0 else np.nan
