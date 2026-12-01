import csv
import glob
import math
import os

import numpy as np

from partitions import COLOR_ADV_ELO, LILA_RATING_PERIOD_DAYS

COHORTS = [
    ("Game-Weighted (All Games)", "game_ll", "game_brier", "eval_games", "games"),
    ("Player-Weighted: Established (Top)", "est_ll", "est_brier", "est_players", "players"),
    ("Player-Weighted: Rankable (Top)", "rankable_ll", "rankable_brier", "rankable_players", "players"),
    ("Player-Weighted: Established (Locked)", "est_locked_ll", "est_locked_brier", "est_locked_players", "players"),
    ("Player-Weighted: Rankable (Locked)", "rankable_locked_ll", "rankable_locked_brier", "rankable_locked_players", "players"),
]


def delta_elo(delta_ll: float) -> float:
    if delta_ll <= 0.0 or math.isnan(delta_ll):
        return 0.0
    return (400.0 / math.log(10.0)) * math.sqrt(2.0 * delta_ll)


def _infer_color_adv(dataset: str, first_row: dict[str, str]) -> float:
    if "white_adv_elo" in first_row and first_row["white_adv_elo"] != "":
        return float(first_row["white_adv_elo"])
    base = dataset.partition("_")
    for key in sorted(COLOR_ADV_ELO, key=len, reverse=True):
        if base == key or base.endswith(f"_{key}"):
            return float(COLOR_ADV_ELO[key])
    return 0.0


def main():
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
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
        "| Dataset | Cohort | Units | #1 Period | #1 Log-Loss | #1 Brier | Lila (`4.665d`) Δ Elo |\n",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |\n",
    ]

    for path in csv_files:
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue

        first_row = next(iter(rows))
        dataset = first_row["dataset"]
        if path.endswith("_adv0_sweep.csv"):
            dataset = f"{dataset} (adv=0)"
        else:
            adv = _infer_color_adv(dataset, first_row)
            dataset = f"{dataset} (adv=+{adv:.2f})" if abs(adv) > 1e-9 else f"{dataset} (adv=0)"

        periods = np.array([float(r["period_days"]) for r in rows], dtype=float)
        lila_matches = np.flatnonzero(np.isclose(periods, LILA_RATING_PERIOD_DAYS, atol=1e-4))
        lila_idx = int(next(iter(lila_matches))) if len(lila_matches) > 0 else None

        for title, ll_col, bs_col, cnt_col, unit_lbl in COHORTS:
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

            lines.append(f"| `{dataset}` | {title} | {n_units:,} {unit_lbl} | `{periods[best_idx]:.3f}d` | `{ll[best_idx]:.6f}` | `{bs[best_idx]:.6f}` | {elo_str} |\n")

    output = "".join(lines)
    print(output)
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(output)


if __name__ == "__main__":
    main()
