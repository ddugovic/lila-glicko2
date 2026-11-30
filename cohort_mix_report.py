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


@njit(fastmath=True, cache=True)
def _tier_from_rd(rd: float, rankable_rd: float) -> int:
    # 0 = Rankable (<= rankable_rd), 1 = Established (rankable_rd < RD < 110), 2 = Provisional (>= 110)
    if rd <= rankable_rd:
        return 0
    if rd < PROVISIONAL_RD:
        return 1
    return 2


@njit(fastmath=True, cache=True)
def compute_mixing_matrices(
    white_ids: np.ndarray,
    black_ids: np.ndarray,
    ref_rd_w: np.ndarray,
    ref_rd_b: np.ndarray,
    n_players: int,
    est_target_n: int,
    rank_target_n: int,
    rankable_rd: float,
    warmup_games: int,
):
    n_games = len(white_ids)
    # 3x3 symmetric player-game exposure counts: [player_tier, opponent_tier]
    stream_exp = np.zeros((3, 3), dtype=np.int64)
    locked_exp = np.zeros((3, 3), dtype=np.int64)

    ref_min_rd = np.full(n_players, 1e9, dtype=np.float32)
    eval_cnt = np.zeros(n_players, dtype=np.int32)

    for i in range(warmup_games, n_games):
        w, b = white_ids[i], black_ids[i]
        rw, rb = float(ref_rd_w[i]), float(ref_rd_b[i])
        tw = _tier_from_rd(rw, rankable_rd)
        tb = _tier_from_rd(rb, rankable_rd)
        stream_exp[tw, tb] += 1
        stream_exp[tb, tw] += 1

        eval_cnt[w] += 1
        eval_cnt[b] += 1
        if rw < ref_min_rd[w]:
            ref_min_rd[w] = np.float32(rw)
        if rb < ref_min_rd[b]:
            ref_min_rd[b] = np.float32(rb)

    # Assign Locked tiers matching glicko2_cohorts.py
    n_act = int(np.sum(eval_cnt > 0))
    locked_tier = np.full(n_players, 2, dtype=np.int8)
    if n_act > 0:
        act_uids = np.empty(n_act, dtype=np.int32)
        p_ref_rd = np.empty(n_act, dtype=np.float32)
        j = 0
        for u in range(n_players):
            if eval_cnt[u] > 0:
                act_uids[j] = u
                p_ref_rd[j] = ref_min_rd[u]
                j += 1
        ref_order = np.argsort(p_ref_rd)
        n_est = min(est_target_n, n_act)
        n_rank = min(rank_target_n, n_act)
        for k in range(n_est):
            locked_tier[act_uids[ref_order[k]]] = 1
        for k in range(n_rank):
            locked_tier[act_uids[ref_order[k]]] = 0

    for i in range(warmup_games, n_games):
        tw = locked_tier[white_ids[i]]
        tb = locked_tier[black_ids[i]]
        locked_exp[tw, tb] += 1
        locked_exp[tb, tw] += 1

    return stream_exp, locked_exp


def format_matrix_md(title: str, mat: np.ndarray, rankable_rd: float) -> str:
    labels = [
        f"Rankable (`RD<={rankable_rd:.0f}`)",
        f"Established (`{rankable_rd:.0f}<RD<110`)",
        "Provisional (`RD>=110`)",
    ]
    tot_pg = int(mat.sum())
    lines = [
        f"#### {title} ({tot_pg:,} player-games)\n",
        "| Player Cohort | Player-Games | Share of Pool | vs. Rankable | vs. Established | vs. Provisional |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in range(3):
        row_sum = int(mat[r].sum())
        pool_pct = (100.0 * row_sum / tot_pg) if tot_pg > 0 else 0.0
        cells = []
        for c in range(3):
            pct = (100.0 * mat[r, c] / row_sum) if row_sum > 0 else 0.0
            cells.append(f"`{pct:.1f}%`")
        lines.append(f"| {labels[r]} | `{row_sum:,}` | `{pool_pct:.1f}%` | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Analyze intra- and cross-cohort matchmaking frequencies.")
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
        ref_rd_w, ref_rd_b, est_target_n, rank_target_n = compute_reference_rds(
            white_ids,
            black_ids,
            scores,
            timestamps,
            n_players,
            rankable_rd=rankable_rd,
            white_adv_elo=white_adv,
            warmup_games=warmup,
        )
        stream_exp, locked_exp = compute_mixing_matrices(
            white_ids,
            black_ids,
            ref_rd_w,
            ref_rd_b,
            n_players,
            est_target_n,
            rank_target_n,
            rankable_rd,
            warmup,
        )
        elapsed = time.perf_counter() - t0

        print(f"Computed mixing matrices for {label} in {elapsed:.2f}s")
        md = (
            f"### Cross-Cohort Matchmaking Mix: `{label}` (warmup={warmup:,}, rankable_rd<={rankable_rd:.0f})\n\n"
            + format_matrix_md("Streaming Pre-Game RD Tiers (Atemporal)", stream_exp, rankable_rd)
            + "\n"
            + format_matrix_md("Locked End-of-Data Tiers", locked_exp, rankable_rd)
            + "\n"
        )
        print(md)
        if args.summary:
            with open(args.summary, "a", encoding="utf-8") as f:
                f.write(md)


if __name__ == "__main__":
    main()
