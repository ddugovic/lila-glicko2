import argparse
import os
import time

import numpy as np
from numba import njit

from dataset_loader import prepare_datasets
from glicko2 import load_encoded_games
from glicko2_calc import (
    PROVISIONAL_RD,
    STANDARD_RANKABLE_RD,
    VARIANT_RANKABLE_RD,
)
from glicko2_cohorts import compute_reference_rds
from partitions import (
    CATEGORY_REPOS,
    COLOR_ADV_ELO,
    STANDARD_SPEEDS,
    VALID_SPEEDS,
    expand_partitions,
    resolve_targets,
)

BUCKET_LABELS = [
    "1",
    "2",
    "3",
    "4",
    "5",
    "6–9",
    "10–14",
    "15–19",
    "20–29",
    "30–49",
    "50–99",
    "100+",
]
N_BUCKETS = len(BUCKET_LABELS)


@njit(fastmath=True, cache=True)
def _game_num_to_bucket(g_num: int) -> int:
    if g_num <= 5:
        return g_num - 1
    if g_num <= 9:
        return 5
    if g_num <= 14:
        return 6
    if g_num <= 19:
        return 7
    if g_num <= 29:
        return 8
    if g_num <= 49:
        return 9
    if g_num <= 99:
        return 10
    return 11


@njit(fastmath=True, cache=True)
def compute_rd_by_game_count(
    white_ids: np.ndarray,
    black_ids: np.ndarray,
    timestamps: np.ndarray,
    ref_rd_w: np.ndarray,
    ref_rd_b: np.ndarray,
    n_players: int,
    rankable_rd: float,
    warmup_games: int,
):
    n_games = len(white_ids)
    games_played = np.zeros(n_players, dtype=np.int32)
    last_played = np.full(n_players, -1, dtype=np.int32)

    # First pass: count post-warmup player-games per bucket
    b_counts = np.zeros(N_BUCKETS, dtype=np.int64)
    for i in range(n_games):
        w, b = white_ids[i], black_ids[i]
        games_played[w] += 1
        games_played[b] += 1
        if i >= warmup_games:
            b_counts[_game_num_to_bucket(games_played[w])] += 1
            b_counts[_game_num_to_bucket(games_played[b])] += 1

    # Allocate flat arrays for exact quantile computation per bucket
    offsets = np.zeros(N_BUCKETS + 1, dtype=np.int64)
    for k in range(N_BUCKETS):
        offsets[k + 1] = offsets[k] + b_counts[k]

    tot_pg = int(offsets[N_BUCKETS])
    rd_flat = np.empty(tot_pg, dtype=np.float32)
    dt_flat = np.empty(tot_pg, dtype=np.float32)
    rank_cnt = np.zeros(N_BUCKETS, dtype=np.int64)
    est_cnt = np.zeros(N_BUCKETS, dtype=np.int64)
    prov_cnt = np.zeros(N_BUCKETS, dtype=np.int64)

    games_played.fill(0)
    cursors = offsets[:-1].copy()

    for i in range(n_games):
        w, b, t = white_ids[i], black_ids[i], timestamps[i]
        games_played[w] += 1
        games_played[b] += 1

        dt_w = float(t - last_played[w]) / 86400.0 if last_played[w] >= 0 else np.nan
        dt_b = float(t - last_played[b]) / 86400.0 if last_played[b] >= 0 else np.nan
        last_played[w], last_played[b] = t, t

        if i >= warmup_games:
            bw = _game_num_to_bucket(games_played[w])
            rw = float(ref_rd_w[i])
            pos_w = cursors[bw]
            rd_flat[pos_w] = np.float32(rw)
            dt_flat[pos_w] = np.float32(dt_w)
            cursors[bw] = pos_w + 1
            if rw <= rankable_rd:
                rank_cnt[bw] += 1
            elif rw < PROVISIONAL_RD:
                est_cnt[bw] += 1
            else:
                prov_cnt[bw] += 1

            bb = _game_num_to_bucket(games_played[b])
            rb = float(ref_rd_b[i])
            pos_b = cursors[bb]
            rd_flat[pos_b] = np.float32(rb)
            dt_flat[pos_b] = np.float32(dt_b)
            cursors[bb] = pos_b + 1
            if rb <= rankable_rd:
                rank_cnt[bb] += 1
            elif rb < PROVISIONAL_RD:
                est_cnt[bb] += 1
            else:
                prov_cnt[bb] += 1

    # stats: [rd_q25, rd_q50, rd_q75, dt_q50]
    stats = np.full((N_BUCKETS, 4), np.nan, dtype=np.float64)
    for k in range(N_BUCKETS):
        s, e = offsets[k], offsets[k + 1]
        if e > s:
            q25, q50, q75 = np.quantile(rd_flat[s:e].astype(np.float64), np.array([0.25, 0.50, 0.75]))
            stats[k, 0] = q25
            stats[k, 1] = q50
            stats[k, 2] = q75
            dt_slice = dt_flat[s:e]
            valid_dt = dt_slice[~np.isnan(dt_slice)]
            if len(valid_dt) > 0:
                stats[k, 3] = float(np.median(valid_dt.astype(np.float64)))

    return b_counts, rank_cnt, est_cnt, prov_cnt, stats


def format_rd_table_md(
    label: str,
    warmup: int,
    rankable_rd: float,
    b_counts: np.ndarray,
    rank_cnt: np.ndarray,
    est_cnt: np.ndarray,
    prov_cnt: np.ndarray,
    stats: np.ndarray,
) -> str:
    tot_pg = int(b_counts.sum())
    lines = [
        f"### Pre-Game RD vs. Game Count: `{label}` (warmup={warmup:,}, rankable_rd<={rankable_rd:.0f}, {tot_pg:,} player-games)\n",
        "| Game # | Player-Games | Share | Pre-Game RD (Q25/50/75) | Median Idle (days) | Rankable | Established | Provisional |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, b_label in enumerate(BUCKET_LABELS):
        n = int(b_counts[k])
        if n == 0:
            continue
        share = 100.0 * n / tot_pg if tot_pg > 0 else 0.0
        q25, q50, q75, dt_med = stats[k]
        dt_str = f"`{dt_med:.2f}d`" if not np.isnan(dt_med) else "`—`"
        r_pct = 100.0 * rank_cnt[k] / n
        e_pct = 100.0 * est_cnt[k] / n
        p_pct = 100.0 * prov_cnt[k] / n
        lines.append(f"| `{b_label}` | `{n:,}` | `{share:.1f}%` | `{q25:.1f} / {q50:.1f} / {q75:.1f}` | {dt_str} | `{r_pct:.1f}%` | `{e_pct:.1f}%` | `{p_pct:.1f}%` |")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Analyze pre-game RD convergence vs. cumulative game count.")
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
    parser.add_argument("--summary", type=str, default=os.environ.get("GITHUB_STEP_SUMMARY"))
    parser.add_argument("--source", type=str, choices=["lichess", "hf"], default="lichess")
    args = parser.parse_args()

    targets = resolve_targets(args.category, args.speed)
    partitions = expand_partitions(args.partitions)
    first_part = next(iter(partitions))
    part_tag = first_part if len(partitions) == 1 else f"{first_part}-to-{partitions[-1]}"
    date_tag = f"_{args.start_date or 'start'}_to_{args.end_date or 'end'}" if (args.start_date or args.end_date) else ""

    datasets = prepare_datasets(
        targets=targets,
        partitions=partitions,
        part_tag=part_tag,
        date_tag=date_tag,
        start_date=args.start_date,
        end_date=args.end_date,
        hf_token=os.environ.get("HF_TOKEN"),
        source=args.source,
    )

    for cat, speed in targets:
        if (cat, speed) not in datasets:
            continue
        label, path = datasets[(cat, speed)]
        rankable_rd = STANDARD_RANKABLE_RD if cat == "standard" else VARIANT_RANKABLE_RD
        white_adv = COLOR_ADV_ELO.get(speed, COLOR_ADV_ELO.get(cat, 0.0))

        t0 = time.perf_counter()
        white_ids, black_ids, scores, timestamps, n_players = load_encoded_games(path)
        warmup = (
            int(np.searchsorted(timestamps, int(timestamps[0]) + int(round(args.warmup_days * 86400.0))))
            if args.warmup_days is not None
            else min(500_000, len(scores) // 10)
        )
        ref_rd_w, ref_rd_b, _, _ = compute_reference_rds(
            white_ids,
            black_ids,
            scores,
            timestamps,
            n_players,
            rankable_rd=rankable_rd,
            white_adv_elo=white_adv,
            warmup_games=warmup,
        )
        b_counts, rank_cnt, est_cnt, prov_cnt, stats = compute_rd_by_game_count(
            white_ids,
            black_ids,
            timestamps,
            ref_rd_w,
            ref_rd_b,
            n_players,
            rankable_rd,
            warmup,
        )
        print(f"Computed RD vs. game count for {label} in {time.perf_counter() - t0:.2f}s")

        md = format_rd_table_md(label, warmup, rankable_rd, b_counts, rank_cnt, est_cnt, prov_cnt, stats) + "\n"
        print(md)
        if args.summary:
            with open(args.summary, "a", encoding="utf-8") as f:
                f.write(md)


if __name__ == "__main__":
    main()
