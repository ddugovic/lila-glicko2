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
def extract_converged_games(
    white_ids: np.ndarray,
    black_ids: np.ndarray,
    scores: np.ndarray,
    timestamps: np.ndarray,
    n_players: int,
    rankable_rd: float,
    warmup_games: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extracts (mu_w, mu_b, phi_star_b, score_w) for all post-warmup converged (RD <= rankable_rd) games."""
    n_games = len(scores)
    min_mu = (MIN_RATING - INIT_RATING) / GLICKO2_SCALE
    max_mu = (MAX_RATING - INIT_RATING) / GLICKO2_SCALE
    max_phi = MAX_RD / GLICKO2_SCALE
    min_phi = MIN_RD / GLICKO2_SCALE

    mus = np.zeros(n_players, dtype=np.float32)
    phis = np.full(n_players, max_phi, dtype=np.float32)
    sigmas = np.full(n_players, INIT_VOL, dtype=np.float32)
    last_played = np.full(n_players, -1, dtype=np.int32)

    cap = max(1, n_games - warmup_games)
    out_mu_w = np.empty(cap, dtype=np.float64)
    out_mu_b = np.empty(cap, dtype=np.float64)
    out_phi_b = np.empty(cap, dtype=np.float64)
    out_s = np.empty(cap, dtype=np.float64)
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
            if phi_star_w * GLICKO2_SCALE <= rankable_rd and phi_star_b * GLICKO2_SCALE <= rankable_rd:
                out_mu_w[cnt] = mu_w
                out_mu_b[cnt] = mu_b
                out_phi_b[cnt] = phi_star_b
                out_s[cnt] = float(s_w)
                cnt += 1

        nw_mu, nw_phi, nw_sig = update_player_m1(mu_w, phi_star_w, float(sigmas[w]), mu_b, phi_star_b, s_w, TAU, min_phi, min_mu, max_mu)
        nb_mu, nb_phi, nb_sig = update_player_m1(mu_b, phi_star_b, float(sigmas[b]), mu_w, phi_star_w, 1.0 - s_w, TAU, min_phi, min_mu, max_mu)
        mus[w], phis[w], sigmas[w] = np.float32(nw_mu), np.float32(nw_phi), np.float32(nw_sig)
        mus[b], phis[b], sigmas[b] = np.float32(nb_mu), np.float32(nb_phi), np.float32(nb_sig)
        last_played[w], last_played[b] = t, t

    return out_mu_w[:cnt], out_mu_b[:cnt], out_phi_b[:cnt], out_s[:cnt]


@njit(fastmath=True, cache=True)
def eval_linear_adv_ll(
    mu_w: np.ndarray,
    mu_b: np.ndarray,
    phi_b: np.ndarray,
    scores: np.ndarray,
    alpha_elo: float,
    beta_per_100_elo: float,
) -> float:
    """Evaluates mean log-loss for ColorAdvantage(R) = alpha + beta * ((mean_elo - 1500) / 100)."""
    n = len(scores)
    if n == 0:
        return np.nan
    ll_sum = 0.0
    for i in range(n):
        mean_elo_offset = 0.5 * (mu_w[i] + mu_b[i]) * GLICKO2_SCALE
        adv_elo = alpha_elo + beta_per_100_elo * (mean_elo_offset / 100.0)
        adv_mu = adv_elo / GLICKO2_SCALE
        g_b = 1.0 / math.sqrt(1.0 + INV_PI_SQ_3 * phi_b[i] * phi_b[i])
        p = 1.0 / (1.0 + math.exp(-g_b * (mu_w[i] - (mu_b[i] - adv_mu))))
        p = min(max(p, 1e-12), 1.0 - 1e-12)
        ll_sum += -(scores[i] * math.log(p) + (1.0 - scores[i]) * math.log(1.0 - p))
    return ll_sum / n
