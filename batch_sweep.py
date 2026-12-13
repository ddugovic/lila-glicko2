import argparse
import gc
import json
import os
import time

import numpy as np

from dataset_loader import list_available_partitions, prepare_datasets
from glicko2 import (
    STANDARD_RANKABLE_RD,
    active_numba_threads,
    load_encoded_games,
    sweep_rating_periods,
)
from glicko2_calc import VARIANT_RANKABLE_RD
from partitions import (
    CATEGORY_REPOS,
    COLOR_ADV_ELO,
    LILA_RATING_PERIOD_DAYS,
    STANDARD_SPEEDS,
    VALID_SPEEDS,
    expand_partitions,
    resolve_targets,
)
from sweep_report import report_sweep_results


def run_sweep(
    name: str,
    path: str | list[str],
    grid: np.ndarray,
    rankable_rd: float = STANDARD_RANKABLE_RD,
    adv_runs: list[tuple[str, float]] | None = None,
    warmup_days: float | None = None,
    min_idle_days: float = 0.0,
    summary_path: str | None = None,
    csv_prefix: str | None = None,
    top_k: int = 5,
):
    if adv_runs is None:
        adv_runs = [("zero", 0.0)]

    print(f"\n=== Dataset: {name} ({path}) ===")
    t0 = time.perf_counter()
    (
        white_ids,
        black_ids,
        scores,
        timestamps,
        n_players,
        bot_flags,
        white_title_player_ids,
        black_title_player_ids,
        title_player_titles,
    ) = load_encoded_games(path, include_bot_flags=True, include_title_ids=True)
    print(f"Loaded {len(scores):,} games ({n_players:,} players) in {time.perf_counter() - t0:.2f}s")

    warmup = (
        int(np.searchsorted(timestamps, int(next(iter(timestamps))) + int(round(warmup_days * 86400.0)))) if warmup_days is not None else min(500_000, len(scores) // 10)
    )

    for tag, adv_elo in adv_runs:
        print(
            f"Warmup: {warmup:,} games | Min idle: {min_idle_days:.2f}d | Rankable RD <= {rankable_rd:.0f} "
            f"| White adv ({tag}): {adv_elo:+.2f} Elo | Grid points: {len(grid)}"
        )

        t1 = time.perf_counter()
        metrics, counts = sweep_rating_periods(
            white_ids,
            black_ids,
            scores,
            timestamps,
            n_players,
            grid,
            rankable_rd=rankable_rd,
            white_adv_elo=adv_elo,
            warmup_games=warmup,
            min_idle_days=min_idle_days,
            bot_flags=bot_flags,
            white_title_player_ids=white_title_player_ids,
            black_title_player_ids=black_title_player_ids,
            title_player_titles=title_player_titles,
        )
        elapsed = time.perf_counter() - t1

        csv_path = f"{csv_prefix}_{tag}_sweep.csv" if csv_prefix else None

        report_sweep_results(
            name=name,
            grid=grid,
            metrics=metrics,
            counts=counts,
            rankable_rd=rankable_rd,
            white_adv_elo=adv_elo,
            warmup=warmup,
            min_idle_days=min_idle_days,
            elapsed=elapsed,
            summary_path=summary_path,
            csv_path=csv_path,
            top_k=top_k,
        )

    del white_ids, black_ids, scores, timestamps, bot_flags, white_title_player_ids, black_title_player_ids, title_player_titles
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description="Download and stitch Lichess categories/speeds for Glicko-2 sweep.")
    parser.add_argument(
        "--category",
        type=str,
        nargs="+",
        default=["standard"],
        help=f"all, variants, {', '.join([*CATEGORY_REPOS, *STANDARD_SPEEDS])}",
    )
    parser.add_argument("--speed", type=str, nargs="+", default=None, help=f"all, {', '.join(VALID_SPEEDS)}")
    parser.add_argument("--partitions", type=str, nargs="+", default=["2013"])
    parser.add_argument("--start-date", type=str, default=None)
    parser.add_argument("--end-date", type=str, default=None)
    parser.add_argument("--warmup-days", type=float, default=None)
    parser.add_argument("--min-idle-days", type=float, default=0.0)
    parser.add_argument(
        "--white-adv-elo",
        type=float,
        default=None,
        help="Override static White advantage in Elo (defaults to COLOR_ADV_ELO map)",
    )
    parser.add_argument(
        "--compare-zero-adv",
        action="store_true",
        help="Run white_adv=0.0 alongside static and empirical ColorAdvantage values in a single dataset load",
    )
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--list-partitions", action="store_true")
    parser.add_argument("--summary", type=str, default=os.environ.get("GITHUB_STEP_SUMMARY"))
    parser.add_argument("--source", type=str, choices=["lichess", "hf"], default="lichess", help="Data source (lichess or hf)")
    args = parser.parse_args()

    targets = resolve_targets(args.category, args.speed)
    if args.list_partitions:
        list_available_partitions(targets, hf_token=os.environ.get("HF_TOKEN"))
        raise SystemExit(0)

    derived_map: dict[str, float] = {}
    if os.path.exists("color_adv_derived.json"):
        with open("color_adv_derived.json", encoding="utf-8") as f:
            derived_map = json.load(f)

    partitions = expand_partitions(args.partitions)
    print(f"Numba parallel worker threads: {active_numba_threads()}")

    first_part = next(iter(partitions))
    part_tag = first_part if len(partitions) == 1 else f"{first_part}-to-{partitions[-1]}"
    date_tag = f"_{args.start_date or 'start'}_to_{args.end_date or 'end'}" if (args.start_date or args.end_date) else ""

    grid = np.unique(np.r_[0.5:4.26:0.25, LILA_RATING_PERIOD_DAYS, 5.0:10.01:0.5])

    try:
        datasets = prepare_datasets(
            targets=targets,
            partitions=partitions,
            part_tag=part_tag,
            date_tag=date_tag,
            start_date=args.start_date,
            end_date=args.end_date,
            refresh=args.refresh,
            hf_token=os.environ.get("HF_TOKEN"),
            source=args.source,
        )
        for cat, speed in targets:
            if (cat, speed) in datasets:
                label, parquet_path = datasets[(cat, speed)]
                rankable_rd = STANDARD_RANKABLE_RD if cat == "standard" else VARIANT_RANKABLE_RD
                default_adv = float(COLOR_ADV_ELO.get(speed, COLOR_ADV_ELO.get(cat, 0.0)))
                static_adv = float(args.white_adv_elo) if args.white_adv_elo is not None else default_adv

                adv_runs: list[tuple[str, float]] = []
                if args.compare_zero_adv or abs(static_adv) <= 1e-6:
                    adv_runs.append(("zero", 0.0))
                if abs(static_adv) > 1e-6:
                    adv_runs.append(("static", static_adv))
                if label in derived_map and derived_map[label] is not None:
                    emp_adv = float(derived_map[label])
                    if all(abs(emp_adv - existing) > 1e-4 for _, existing in adv_runs):
                        adv_runs.append(("empirical", emp_adv))

                run_sweep(
                    label,
                    parquet_path,
                    grid,
                    rankable_rd=rankable_rd,
                    adv_runs=adv_runs,
                    warmup_days=args.warmup_days,
                    min_idle_days=args.min_idle_days,
                    summary_path=args.summary,
                    csv_prefix=label,
                )
                if os.environ.get("CI") == "true":
                    paths_to_remove = [parquet_path] if isinstance(parquet_path, str) else parquet_path
                    for p in paths_to_remove:
                        if os.path.exists(p):
                            os.remove(p)
    except KeyboardInterrupt:
        print("\nInterrupted; keeping results from completed sweeps.")


if __name__ == "__main__":
    main()
