import argparse
import json
import os
import time

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from color_adv_math import eval_linear_adv_sim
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
        options={"xatol": 1e-6},
    )
    best_all = float(res_all.x)
    ll_best, bs_best, *_ = eval_adv(best_all)

    # Full-simulation linear model on locked converged games (ref_rd <= rankable_rd)
    ll_conv_const, n_conv = eval_linear_adv_sim(white_ids, black_ids, scores, timestamps, ref_rd_w, ref_rd_b, n_players, rankable_rd, warmup, best_all, 0.0)
    alpha_hat = float("nan")
    beta_hat = float("nan")
    ll_conv_lin = float("nan")
    if n_conv > 0:
        res_const = minimize_scalar(
            lambda a: eval_linear_adv_sim(white_ids, black_ids, scores, timestamps, ref_rd_w, ref_rd_b, n_players, rankable_rd, warmup, a, 0.0)[0],
            bounds=(-25.0, 55.0),
            method="bounded",
            options={"xatol": 1e-6},
        )
        ll_conv_const = float(res_const.fun)
        a0 = float(res_const.x)
        init_simplex = np.array([a0, 0.0]) + [[0.0, -1.5], [2.0, 0.0], [0.0, 1.5]]
        res_lin = minimize(
            lambda p: eval_linear_adv_sim(white_ids, black_ids, scores, timestamps, ref_rd_w, ref_rd_b, n_players, rankable_rd, warmup, float(p[0]), float(p[1]))[0],
            x0=[a0, 0.0],
            method="Nelder-Mead",
            options={"initial_simplex": init_simplex, "xatol": 1e-6, "fatol": 1e-11, "maxiter": 500},
        )
        alpha_hat = float(res_lin.x[0])
        beta_hat = float(res_lin.x[1])
        ll_conv_lin = float(res_lin.fun)

    est_lk_games = int(elw + eld + ell)
    best_est_lk = float("nan")
    if est_lk_games > 0:
        res_est_lk = minimize_scalar(
            lambda x: _pick(eval_adv, 2, x),
            bounds=_bracket_for_grid(adv_grid, g_est_ll),
            method="bounded",
            options={"xatol": 1e-6},
        )
        best_est_lk = float(res_est_lk.x)

    rank_lk_games = int(rlw + rld + rll)
    best_rank_lk = float("nan")
    if rank_lk_games > 0:
        res_rank_lk = minimize_scalar(
            lambda x: _pick(eval_adv, 3, x),
            bounds=_bracket_for_grid(adv_grid, g_rank_ll),
            method="bounded",
            options={"xatol": 1e-6},
        )
        best_rank_lk = float(res_rank_lk.x)

    elapsed = time.perf_counter() - t0
    print(
        f"{name:28s} | All={best_all:9.6f}d ({w_all} {d_all} {l_all}) "
        f"| ConvLin(n={n_conv})={alpha_hat:+.6f} {beta_hat:+.6f}/100Elo (dLL={ll_conv_const - ll_conv_lin:+.6f}) "
        f"| Est(n={est_n})={best_est_lk:9.6f}d ({int(elw)} {int(eld)} {int(ell)}) "
        f"| Rank(n={rank_n})={best_rank_lk:9.6f}d ({int(rlw)} {int(rld)} {int(rll)}) "
        f"| LL: {ll_zero:.6f} -> {ll_best:.6f} ({elapsed:.2f}s)"
    )

    if summary_path:
        all_wdl = f"{w_all:,} {d_all:,} {l_all:,}"
        lin_str = f"`{alpha_hat:+.6f}` `{beta_hat:+.6f}/100` (`ΔLL={ll_conv_const - ll_conv_lin:+.6f}`, n={n_conv:,})" if n_conv > 0 else "—"
        est_lk_str = f"`{best_est_lk:.6f}d` ({int(elw):,} {int(eld):,} {int(ell):,})" if est_lk_games > 0 else "—"
        rank_lk_str = f"`{best_rank_lk:.6f}d` ({int(rlw):,} {int(rld):,} {int(rll):,})" if rank_lk_games > 0 else "—"
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(
                f"| `{name}` | {all_wdl} | `{best_all:.6f}d` | {lin_str} | {est_lk_str} | {rank_lk_str} "
                f"| `{ll_zero:.6f}` -> `{ll_best:.6f}` | `{bs_zero:.6f}` -> `{bs_best:.6f}` |\n"
            )

    return best_all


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
                "| Dataset | W D L | All Games `ColorAdvantage` | Converged Linear (`α @ 1500`, `β / +100 Elo`) "
                "| Established (Locked) | Rankable (Locked) | Log-Loss (`0` -> Optimal) | Brier (`0` -> Optimal) |\n"
            )
            f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")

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
    if args.summary and datasets:
        with open(args.summary, "a", encoding="utf-8") as f:
            f.write(f"## Glicko-2 ColorAdvantage Derivation (`{part_tag}`)\n\n")
            f.write(
                "| Dataset | W D L | All Games `ColorAdvantage` | Converged Linear (`α @ 1500`, `β / +100 Elo`) "
                "| Established (Locked) | Rankable (Locked) | Log-Loss (`0` -> Optimal) | Brier (`0` -> Optimal) |\n"
            )
            f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")

    derived_map: dict[str, float] = {}
    if os.path.exists("color_adv_derived.json"):
        with open("color_adv_derived.json", encoding="utf-8") as f:
            derived_map.update(json.load(f))

    for cat, speed in targets:
        if (cat, speed) in datasets:
            label, path = datasets[(cat, speed)]
            rank_rd = STANDARD_RANKABLE_RD if cat == "standard" else VARIANT_RANKABLE_RD
            derived_adv = optimize_color_advantage(label, path, rank_rd, warmup_days=args.warmup_days, summary_path=args.summary)
            derived_map[label] = derived_adv

    if derived_map:
        with open("color_adv_derived.json", "w", encoding="utf-8") as f:
            json.dump(derived_map, f, indent=2, sort_keys=True)
