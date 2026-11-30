import argparse
import os
import time

import numpy as np
from scipy.optimize import minimize_scalar

from color_adv_math import compute_pool_median_elo, eval_median_band_ll
from dataset_loader import prepare_datasets
from glicko2 import load_encoded_games
from glicko2_calc import STANDARD_RANKABLE_RD, VARIANT_RANKABLE_RD
from glicko2_cohorts import compute_reference_rds
from glicko2_math import evaluate_rating_period, sweep_color_advantages
from partitions import CATEGORY_REPOS, LILA_RATING_PERIOD_DAYS, STANDARD_SPEEDS, VALID_SPEEDS, expand_partitions, resolve_targets


def _pick(eval_fn, idx: int, adv_elo: float) -> float:
    return eval_fn(adv_elo)[idx]


def _bracket_for_grid(grid: np.ndarray, losses: np.ndarray) -> tuple[float, float]:
    best_i = int(np.nanargmin(losses))
    lo = float(grid[max(0, best_i - 1)])
    hi = float(grid[min(len(grid) - 1, best_i + 1)])
    return lo, hi


def optimize_color_advantage(
    name: str,
    parquet_path: str,
    rankable_rd: float,
    warmup_days: float | None = None,
    summary_path: str | None = None,
):
    white_ids, black_ids, scores, timestamps, n_players = load_encoded_games(parquet_path)
    warmup = int(timestamps.searchsorted(int(timestamps[0]) + int(round(warmup_days * 86400.0)))) if warmup_days is not None else min(500_000, len(scores) // 10)
    eval_scores = scores[warmup:]
    w_all = int((eval_scores == 1.0).sum())
    d_all = int((eval_scores == 0.5).sum())
    l_all = int((eval_scores == 0.0).sum())

    ref_rd_w, ref_rd_b, est_n, rank_n = compute_reference_rds(
        white_ids,
        black_ids,
        scores,
        timestamps,
        n_players,
        rankable_rd=rankable_rd,
        white_adv_elo=0.0,
        warmup_games=warmup,
    )

    cache: dict[float, tuple[float, float, float, float, tuple]] = {}

    def eval_adv(adv_elo: float):
        key = round(float(adv_elo), 8)
        if key not in cache:
            (game_ll, game_brier, _, _, _, _, est_lk_ll, _, rank_lk_ll, *_), c = evaluate_rating_period(
                white_ids,
                black_ids,
                scores,
                timestamps,
                ref_rd_w,
                ref_rd_b,
                n_players,
                est_target_n=est_n,
                rank_target_n=rank_n,
                rating_period_days=LILA_RATING_PERIOD_DAYS,
                rankable_rd=rankable_rd,
                white_adv_elo=key,
                warmup_games=warmup,
            )
            cache[key] = (float(game_ll), float(game_brier), float(est_lk_ll), float(rank_lk_ll), c)
        return cache[key]

    t0 = time.perf_counter()
    ll_zero, bs_zero, _, _, c_base = eval_adv(0.0)
    elw, eld, ell, rlw, rld, rll = c_base[16:22]

    adv_grid = np.array([-15.0, -5.0, 0.0, 5.0, 10.0, 15.0, 25.0, 40.0], dtype=np.float64)
    g_ll, _, g_est_ll, g_rank_ll = sweep_color_advantages(
        white_ids,
        black_ids,
        scores,
        timestamps,
        ref_rd_w,
        ref_rd_b,
        n_players,
        est_target_n=est_n,
        rank_target_n=rank_n,
        adv_grid=adv_grid,
        rankable_rd=rankable_rd,
        warmup_games=warmup,
    )

    res_all = minimize_scalar(
        lambda x: _pick(eval_adv, 0, x),
        bounds=_bracket_for_grid(adv_grid, g_ll),
        method="bounded",
        options={"xatol": 1e-4},
    )
    best_all = float(res_all.x)
    ll_best, bs_best, *_ = eval_adv(best_all)

    # 1) Nominal 1500 +/- 150 band
    _, med1500_cnt = eval_median_band_ll(white_ids, black_ids, scores, timestamps, n_players, 0.0, rankable_rd, warmup, 1500.0)
    best_1500 = float("nan")
    if med1500_cnt > 0:
        res_1500 = minimize_scalar(
            lambda x: eval_median_band_ll(white_ids, black_ids, scores, timestamps, n_players, x, rankable_rd, warmup, 1500.0)[0],
            bounds=_bracket_for_grid(adv_grid, g_ll),
            method="bounded",
            options={"xatol": 1e-4},
        )
        best_1500 = float(res_1500.x)

    # 2) Empirical Pool Median +/- 150 band
    pool_med_elo = compute_pool_median_elo(white_ids, black_ids, scores, timestamps, n_players, rankable_rd, warmup)
    _, pool_med_cnt = eval_median_band_ll(white_ids, black_ids, scores, timestamps, n_players, 0.0, rankable_rd, warmup, pool_med_elo)
    best_pool_med = float("nan")
    if pool_med_cnt > 0:
        res_pool = minimize_scalar(
            lambda x: eval_median_band_ll(white_ids, black_ids, scores, timestamps, n_players, x, rankable_rd, warmup, pool_med_elo)[0],
            bounds=_bracket_for_grid(adv_grid, g_ll),
            method="bounded",
            options={"xatol": 1e-4},
        )
        best_pool_med = float(res_pool.x)

    best_est_lk = float("nan")
    if est_n > 0:
        res_est_lk = minimize_scalar(
            lambda x: _pick(eval_adv, 2, x),
            bounds=_bracket_for_grid(adv_grid, g_est_ll),
            method="bounded",
            options={"xatol": 1e-4},
        )
        best_est_lk = float(res_est_lk.x)

    best_rank_lk = float("nan")
    if rank_n > 0:
        res_rank_lk = minimize_scalar(
            lambda x: _pick(eval_adv, 3, x),
            bounds=_bracket_for_grid(adv_grid, g_rank_ll),
            method="bounded",
            options={"xatol": 1e-4},
        )
        best_rank_lk = float(res_rank_lk.x)

    elapsed = time.perf_counter() - t0
    print(
        f"{name:28s} | All={best_all:9.6f}d ({w_all} {d_all} {l_all}) "
        f"| 1500±150(n={med1500_cnt})={best_1500:9.6f}d "
        f"| Med({pool_med_elo:.0f}±150,n={pool_med_cnt})={best_pool_med:9.6f}d "
        f"| Est(n={est_n})={best_est_lk:9.6f}d ({int(elw)} {int(eld)} {int(ell)}) "
        f"| Rank(n={rank_n})={best_rank_lk:9.6f}d ({int(rlw)} {int(rld)} {int(rll)}) "
        f"| LL: {ll_zero:.6f} -> {ll_best:.6f} ({elapsed:.2f}s)"
    )

    if summary_path:
        all_wdl = f"{w_all:,} {d_all:,} {l_all:,}"
        med1500_str = f"`{best_1500:.6f}d` ({med1500_cnt:,})" if med1500_cnt > 0 else "—"
        pool_med_str = f"`{best_pool_med:.6f}d` ({pool_med_elo:.0f}, {pool_med_cnt:,})" if pool_med_cnt > 0 else "—"
        est_lk_str = f"`{best_est_lk:.6f}d` ({int(elw):,} {int(eld):,} {int(ell):,})" if est_n > 0 else "—"
        rank_lk_str = f"`{best_rank_lk:.6f}d` ({int(rlw):,} {int(rld):,} {int(rll):,})" if rank_n > 0 else "—"
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(
                f"| `{name}` | {all_wdl} | `{best_all:.6f}d` | {med1500_str} | {pool_med_str} | {est_lk_str} | {rank_lk_str} "
                f"| `{ll_zero:.6f}` -> `{ll_best:.6f}` | `{bs_zero:.6f}` -> `{bs_best:.6f}` |\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Derive exact Glicko-2 White ColorAdvantage (Elo) via Brent MLE.")
    parser.add_argument(
        "--category",
        type=str,
        nargs="+",
        default=["variants"],
        help=f"all, variants, {', '.join([*CATEGORY_REPOS, *STANDARD_SPEEDS])}",
    )
    parser.add_argument("--speed", type=str, nargs="+", default=None, help=f"all, {', '.join(VALID_SPEEDS)}")
    parser.add_argument("--partitions", type=str, nargs="+", default=["2013"])
    parser.add_argument("--warmup-days", type=float, default=None)
    parser.add_argument("--summary", type=str, default=os.environ.get("GITHUB_STEP_SUMMARY"))
    parser.add_argument("--source", type=str, choices=["lichess", "hf"], default="lichess", help="Data source (lichess or hf)")
    args = parser.parse_args()

    targets = resolve_targets(args.category, args.speed)
    partitions = expand_partitions(args.partitions)
    first_part = next(iter(partitions))
    part_tag = first_part if len(partitions) == 1 else f"{first_part}-to-{partitions[-1]}"

    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as f:
            f.write(f"## Glicko-2 ColorAdvantage Derivation (`{part_tag}`)\n\n")
            f.write(
                "| Dataset | W D L | All Games `ColorAdvantage` | `1500±150` Band | `Pool Median±150` "
                "| Established (Locked) | Rankable (Locked) | Log-Loss (`0` -> Optimal) | Brier (`0` -> Optimal) |\n"
            )
            f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")

    datasets = prepare_datasets(
        targets=targets,
        partitions=partitions,
        part_tag=part_tag,
        date_tag="",
        start_date=None,
        end_date=None,
        refresh=False,
        hf_token=os.environ.get("HF_TOKEN"),
        source=args.source,
    )
    for cat, speed in targets:
        if (cat, speed) in datasets:
            label, path = datasets[(cat, speed)]
            rank_rd = STANDARD_RANKABLE_RD if cat == "standard" else VARIANT_RANKABLE_RD
            optimize_color_advantage(label, path, rank_rd, warmup_days=args.warmup_days, summary_path=args.summary)
