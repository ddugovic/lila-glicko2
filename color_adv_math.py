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
    expected_score,
    update_player_m1,
)
from partitions import LILA_RATING_PERIOD_DAYS


@njit(fastmath=True, cache=True)
def eval_linear_adv_sim(
    white_ids: np.ndarray,
    black_ids: np.ndarray,
    scores: np.ndarray,
    timestamps: np.ndarray,
    ref_rd_w: np.ndarray,
    ref_rd_b: np.ndarray,
    n_players: int,
    rankable_rd: float,
    warmup_games: int,
    alpha_elo: float,
    beta_per_100_elo: float,
) -> tuple[float, int]:
    """Simulates full Glicko-2 updates with rating-dependent ColorAdvantage(R) = alpha + beta * ((mean_elo - 1500) / 100)
    and scores converged (baseline RD <= rankable_rd) games using phi_comb."""
    if abs(alpha_elo) > 100.0 or abs(beta_per_100_elo) > 25.0:
        return 10.0 + 0.01 * (alpha_elo * alpha_elo + beta_per_100_elo * beta_per_100_elo), 0

    n_games = len(scores)
    min_mu = (MIN_RATING - INIT_RATING) / GLICKO2_SCALE
    max_mu = (MAX_RATING - INIT_RATING) / GLICKO2_SCALE
    max_phi = MAX_RD / GLICKO2_SCALE
    min_phi = MIN_RD / GLICKO2_SCALE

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

        mean_elo_offset = 0.5 * (mu_w + mu_b) * GLICKO2_SCALE
        adv_elo = alpha_elo + beta_per_100_elo * (mean_elo_offset / 100.0)
        adv_elo = min(max(adv_elo, -150.0), 150.0)
        adv_mu = adv_elo / GLICKO2_SCALE

        if i >= warmup_games and ref_rd_w[i] <= rankable_rd and ref_rd_b[i] <= rankable_rd:
            phi_comb = math.sqrt(phi_star_w * phi_star_w + phi_star_b * phi_star_b)
            e_pred = expected_score(mu_w + adv_mu, mu_b, phi_comb)
            p = min(max(e_pred, 1e-12), 1.0 - 1e-12)
            ll_sum += -(s_w * math.log(p) + (1.0 - s_w) * math.log(1.0 - p))
            cnt += 1

        nw_mu, nw_phi, nw_sig = update_player_m1(mu_w, phi_star_w, float(sigmas[w]), mu_b - adv_mu, phi_star_b, s_w, TAU, min_phi, min_mu, max_mu)
        nb_mu, nb_phi, nb_sig = update_player_m1(mu_b, phi_star_b, float(sigmas[b]), mu_w + adv_mu, phi_star_w, 1.0 - s_w, TAU, min_phi, min_mu, max_mu)
        mus[w], phis[w], sigmas[w] = np.float32(nw_mu), np.float32(nw_phi), np.float32(nw_sig)
        mus[b], phis[b], sigmas[b] = np.float32(nb_mu), np.float32(nb_phi), np.float32(nb_sig)
        last_played[w], last_played[b] = t, t

    return (ll_sum / cnt if cnt > 0 else np.nan), cnt
