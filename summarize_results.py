import csv
import glob
import json
import math
import os

import numpy as np

from glicko2_cohorts import CHESS_TITLES
from partitions import COLOR_ADV_ELO, LILA_RATING_PERIOD_DAYS

COHORTS = [
    ("Game-Weighted (All Games)", "game_ll", "game_brier", "eval_games", "games", ()),
    ("Player-Weighted: Established (Top)", "est_ll", "est_brier", "est_players", "players", ("est_gpp_q25", "est_gpp_q50", "est_gpp_q75")),
    ("Player-Weighted: Rankable (Top)", "rankable_ll", "rankable_brier", "rankable_players", "players", ("rank_gpp_q25", "rank_gpp_q50", "rank_gpp_q75")),
    (
        "Player-Weighted: Established (Locked)",
        "est_locked_ll",
        "est_locked_brier",
        "est_locked_players",
        "players",
        ("est_lk_gpp_q25", "est_lk_gpp_q50", "est_lk_gpp_q75"),
    ),
    (
        "Player-Weighted: Rankable (Locked)",
        "rankable_locked_ll",
        "rankable_locked_brier",
        "rankable_locked_players",
        "players",
        ("rank_lk_gpp_q25", "rank_lk_gpp_q50", "rank_lk_gpp_q75"),
    ),
    *(
        (
            f"Player-Weighted ({title})",
            f"title_{title.lower()}_ll",
            f"title_{title.lower()}_brier",
            f"title_{title.lower()}_players",
            "players",
            tuple(f"title_{title.lower()}_gpp_q{q}" for q in (25, 50, 75)),
        )
        for title in CHESS_TITLES
    ),
]


def delta_elo(delta_ll: float) -> float:
    if delta_ll <= 0.0 or math.isnan(delta_ll):
        return 0.0
    return (400.0 / math.log(10.0)) * math.sqrt(2.0 * delta_ll)


def _infer_static_adv(dataset: str) -> float:
    base, _, _ = dataset.partition("_")
    for key in sorted(COLOR_ADV_ELO, key=len, reverse=True):
        if base == key or base.endswith(f"_{key}"):
            return float(COLOR_ADV_ELO[key])
    return 0.0


def _format_dataset_label(dataset: str, path: str, first_row: dict[str, str], derived_map: dict[str, float]) -> str:
    if path.endswith("_zero_sweep.csv"):
        return f"{dataset} (zero=+0.00)"
    if path.endswith("_static_sweep.csv"):
        adv = float(first_row["white_adv_elo"]) if first_row.get("white_adv_elo") else _infer_static_adv(dataset)
        return f"{dataset} (static={adv:+.2f})"
    if path.endswith("_empirical_sweep.csv"):
        if dataset in derived_map and derived_map[dataset] is not None:
            return f"{dataset} (empirical={float(derived_map[dataset]):+.2f})"
        return f"{dataset} (empirical)"
    adv = float(first_row["white_adv_elo"]) if first_row.get("white_adv_elo") else _infer_static_adv(dataset)
    return f"{dataset} (adv={adv:+.2f})"


def main():
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    derived_map: dict[str, float] = {}
    for jpath in glob.glob("**/color_adv_derived.json", recursive=True):
        with open(jpath, encoding="utf-8") as f:
            derived_map.update(json.load(f))

    csv_files = sorted(glob.glob("**/*_sweep.csv", recursive=True), key=os.path.basename)
    if not csv_files:
        msg = "No `*_sweep.csv` artifacts were produced by any sweep job.\n"
        print(msg)
        if summary_path:
            with open(summary_path, "a", encoding="utf-8") as f:
                f.write(msg)
        return

    lines: list[str] = [
        "## Combined Glicko-2 Sweep Summary\n\n",
        "| Dataset | Cohort | Units | Games/Period (Q25/50/75) | #1 Period | #1 Log-Loss | #1 Brier | Lila (`4.665d`) Δ Elo |\n",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n",
    ]

    for path in csv_files:
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue

        first_row = next(iter(rows))
        raw_dataset = first_row["dataset"]
        dataset = _format_dataset_label(raw_dataset, path, first_row, derived_map)

        periods = np.array([float(r["period_days"]) for r in rows], dtype=float)
        lila_matches = np.flatnonzero(np.isclose(periods, LILA_RATING_PERIOD_DAYS, atol=1e-4))
        lila_idx = int(next(iter(lila_matches))) if len(lila_matches) > 0 else None

        for title, ll_col, bs_col, cnt_col, unit_lbl, gpp_cols in COHORTS:
            if ll_col not in first_row:
                continue
            ll = np.array([float(r[ll_col]) for r in rows], dtype=float)
            bs = np.array([float(r[bs_col]) for r in rows], dtype=float)
            if np.all(np.isnan(ll)):
                continue

            best_idx = int(np.nanargmin(ll))
            ref_idx = lila_idx if lila_idx is not None else best_idx
            n_units = int(float(rows[ref_idx][cnt_col]))
            if n_units == 0:
                continue

            if lila_idx is not None:
                elo_str = f"`+{delta_elo(float(ll[lila_idx] - ll[best_idx])):.2f} Elo`"
            else:
                elo_str = "N/A"

            if gpp_cols and all(col in first_row for col in gpp_cols):
                q25, q50, q75 = (float(rows[best_idx][col]) for col in gpp_cols)
                gpp_str = f"`{q25:.2f} / {q50:.2f} / {q75:.2f}`"
            else:
                gpp_str = "N/A"

            lines.append(
                f"| `{dataset}` | {title} | {n_units:,} {unit_lbl} | {gpp_str} | `{periods[best_idx]:.3f}d` | "
                f"`{ll[best_idx]:.6f}` | `{bs[best_idx]:.6f}` | {elo_str} |\n"
            )

    output = "".join(lines)
    print(output)
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(output)


if __name__ == "__main__":
    main()
