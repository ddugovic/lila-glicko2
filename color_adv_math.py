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
def compute_pool_median_elo(
    white_ids: np.ndarray,
    black_ids: np.ndarray,
    scores: np.ndarray,
    timestamps: np.ndarray,
    n_players: int,
    rankable_rd: float,
    warmup_games: int,
) -> float:
    """Finds the empirical median pre-game rating (Elo) among converged (RD <= rankable_rd) player-games."""
    n_games = len(scores)
    min_mu = (MIN_RATING - INIT_RATING) / GLICKO2_SCALE
    max_mu = (MAX_RATING - INIT_RATING) / GLICKO2_SCALE
    max_phi = MAX_RD / GLICKO2_SCALE
    min_phi = MIN_RD / GLICKO2_SCALE

    mus = np.zeros(n_players, dtype=np.float32)
    phis = np.full(n_players, max_phi, dtype=np.float32)
    sigmas = np.full(n_players, INIT_VOL, dtype=np.float32)
    last_played = np.full(n_players, -1, dtype=np.int32)

    buf = np.empty(max(1, (n_games - warmup_games) * 2), dtype=np.float32)
    cnt = 0

    for i in range(n_games):
        w, b, s_w, t = white_ids[i], black_ids[i], scores[i], timestamps[i]
        dt_w = float(t - last_played[w]) / 86400.0 if last_played[w] >= 0 else -1.0
        dt_b = float(t - last_played[b]) / 86400.0 if last_played[b] >= 0 else -1.0

        phi_star_w = age_phi(float(phis[w]), float(sigmas[w]), dt_w, LILA_RATING_PERIOD_DAYS, max_phi) if dt_w >= 0.0 else max_phi
        phi_star_b = age_phi(float(phis[b]), float(sigmas[b]), dt_b, LILA_RATING_PERIOD_DAYS, max_phi) if dt_b >= 0.0 else max_phi

        mu_w = float(mus[w])
        mu_b = float(mus[b])

        if i >= warmup_games:
            if phi_star_w * GLICKO2_SCALE <= rankable_rd:
                buf[cnt] = np.float32(mu_w * GLICKO2_SCALE + INIT_RATING)
                cnt += 1
            if phi_star_b * GLICKO2_SCALE <= rankable_rd:
                buf[cnt] = np.float32(mu_b * GLICKO2_SCALE + INIT_RATING)
                cnt += 1

        nw_mu, nw_phi, nw_sig = update_player_m1(mu_w, phi_star_w, float(sigmas[w]), mu_b, phi_star_b, s_w, TAU, min_phi, min_mu, max_mu)
        nb_mu, nb_phi, nb_sig = update_player_m1(mu_b, phi_star_b, float(sigmas[b]), mu_w, phi_star_w, 1.0 - s_w, TAU, min_phi, min_mu, max_mu)
        mus[w], phis[w], sigmas[w] = np.float32(nw_mu), np.float32(nw_phi), np.float32(nw_sig)
        mus[b], phis[b], sigmas[b] = np.float32(nb_mu), np.float32(nb_phi), np.float32(nb_sig)
        last_played[w], last_played[b] = t, t

    if cnt == 0:
        return float(INIT_RATING)
    return float(np.median(buf[:cnt].astype(np.float64)))


@njit(fastmath=True, cache=True)
def eval_median_band_ll(
    white_ids: np.ndarray,
    black_ids: np.ndarray,
    scores: np.ndarray,
    timestamps: np.ndarray,
    n_players: int,
    white_adv_elo: float,
    rankable_rd: float,
    warmup_games: int,
    center_elo: float = 1500.0,
    band_half_width_elo: float = 150.0,
) -> tuple[float, int]:
    """Evaluates mean log-loss on converged (RD <= rankable_rd) games within center_elo +/- band_half_width_elo."""
    n_games = len(scores)
    min_mu = (MIN_RATING - INIT_RATING) / GLICKO2_SCALE
    max_mu = (MAX_RATING - INIT_RATING) / GLICKO2_SCALE
    max_phi = MAX_RD / GLICKO2_SCALE
    min_phi = MIN_RD / GLICKO2_SCALE
    white_adv_mu = white_adv_elo / GLICKO2_SCALE
    center_mu = (center_elo - INIT_RATING) / GLICKO2_SCALE
    band_mu = band_half_width_elo / GLICKO2_SCALE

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

        if i >= warmup_games:
            rd_w = phi_star_w * GLICKO2_SCALE
            rd_b = phi_star_b * GLICKO2_SCALE
            if rd_w <= rankable_rd and rd_b <= rankable_rd and abs(mu_w - center_mu) <= band_mu and abs(mu_b - center_mu) <= band_mu:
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

    return (ll_sum / cnt if cnt > 0 else np.nan), cnt
