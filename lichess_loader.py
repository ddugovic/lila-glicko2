import argparse
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import pyarrow.parquet as pq

from downloader import aria2_available, download_wave_with_aria2
from month_worker import process_single_month
from parquet_writer import (
    create_duckdb_connection,
    hive_parquet_path,
    save_sorted_parquet,
)
from partitions import (
    expand_partitions,
    first_available_month,
    make_label,
    resolve_targets,
)
from pgn_stream import lichess_db_url


def _expand_year_months(partitions: list[str]) -> list[str]:
    month_list: list[str] = []
    for token in expand_partitions(partitions):
        if len(token) == 4 and token.isdigit():
            month_list.extend(f"{token}-{m:02d}" for m in range(1, 13))
        else:
            y, _, m = token.partition("-")
            month_list.append(f"{y}-{m.zfill(2)}")
    return month_list


def _collect_missing_jobs(
    targets: list[tuple[str, str]],
    all_year_months: list[str],
    refresh: bool,
    base_dir: str,
) -> tuple[dict[tuple[str, str], list[str]], dict[tuple[str, str], set[str]]]:
    target_months: dict[tuple[str, str], list[str]] = {}
    missing: dict[tuple[str, str], set[str]] = defaultdict(set)

    for cat, speed in targets:
        earliest = first_available_month(cat, speed)
        active = [ym for ym in all_year_months if ym >= earliest]
        skipped = [ym for ym in all_year_months if ym < earliest]
        if skipped:
            span = skipped[0] if len(skipped) == 1 else f"{skipped[0]}..{skipped[-1]}"
            print(f"[{cat}/{speed}] Skipping {span} (first available: {earliest}).")
        if not active:
            continue

        target_months[(cat, speed)] = active
        for ym in active:
            out_path = hive_parquet_path(cat, ym, speed, base_dir=base_dir)
            if os.path.exists(out_path):
                cols = pq.read_schema(out_path).names
                if cols[:1] != ["game_id"] or "white_elo" in cols or "black_elo" in cols:
                    print(f"Rebuilding cached Hive with an outdated schema: {out_path}")
                    os.remove(out_path)
            if refresh or not os.path.exists(out_path):
                missing[(cat, ym)].add(speed)

    return target_months, missing


def prepare_datasets_from_lichess(
    targets: list[tuple[str, str]],
    partitions: list[str],
    part_tag: str,
    date_tag: str,
    start_date: str | None = None,
    end_date: str | None = None,
    refresh: bool = False,
    batch_size: int = 500_000,
    max_workers: int = 4,
    wave_size: int = 3,
    base_dir: str = "data",
) -> dict[tuple[str, str], tuple[str, list[str]]]:
    all_year_months = _expand_year_months(partitions)
    target_months, missing = _collect_missing_jobs(targets, all_year_months, refresh, base_dir)

    if missing:
        con = create_duckdb_connection()
        dl_dir = os.environ.get("RUNNER_TEMP", "/tmp")
        use_aria2 = aria2_available()

        try:
            by_cat: dict[str, list[tuple[str, set[str]]]] = defaultdict(list)
            for (cat, ym), speeds in sorted(missing.items()):
                by_cat[cat].append((ym, speeds))

            for cat, month_jobs in by_cat.items():
                mode = f"aria2c waves of {wave_size}" if use_aria2 else "HTTP streaming"
                print(f"Processing {len(month_jobs)} month(s) for [{cat}] ({mode})...")
                t0 = time.perf_counter()

                for wave_start in range(0, len(month_jobs), wave_size):
                    wave = month_jobs[wave_start : wave_start + wave_size]
                    local_paths: dict[str, str] = {}

                    if use_aria2:
                        dl_jobs = [(ym, lichess_db_url(cat, ym), os.path.join(dl_dir, f"lichess_{cat}_{ym}.pgn.zst")) for ym, _ in wave]
                        local_paths = download_wave_with_aria2(dl_jobs, max_concurrent=len(wave))
                        active_wave = [(ym, speeds) for ym, speeds in wave if ym in local_paths]
                    else:
                        active_wave = wave

                    if not active_wave:
                        continue

                    with ProcessPoolExecutor(max_workers=min(max_workers, len(active_wave))) as pool:
                        futures = {
                            pool.submit(
                                process_single_month,
                                cat,
                                ym,
                                wave_start + idx,
                                speeds,
                                "realtime" in speeds,
                                start_date,
                                end_date,
                                batch_size,
                                local_paths.get(ym),
                            ): (ym, speeds)
                            for idx, (ym, speeds) in enumerate(active_wave, 1)
                        }
                        for fut in as_completed(futures):
                            ym, speeds = futures[fut]
                            written_map = fut.result()
                            for spd in sorted(speeds):
                                if tmp_path := written_map.get(spd):
                                    out_path = hive_parquet_path(cat, ym, spd, base_dir=base_dir)
                                    save_sorted_parquet(con, tmp_path, out_path, cat, spd)

                print(f"Finished {cat} extraction in {time.perf_counter() - t0:.2f}s")
        finally:
            con.close()

    ready: dict[tuple[str, str], tuple[str, list[str]]] = {}
    for (cat, speed), active_months in target_months.items():
        label = make_label(cat, speed, part_tag, date_tag)
        existing = [p for ym in active_months if os.path.exists(p := hive_parquet_path(cat, ym, speed, base_dir=base_dir))]
        if not existing:
            print(f"  Skipping {cat}/{speed}: 0 games matched.")
            continue
        print(f"[{cat}/{speed}] Ready with {len(existing)} Hive partition(s) ({existing[0]} .. {existing[-1]})")
        ready[(cat, speed)] = (label, existing)

    return ready


def main():
    parser = argparse.ArgumentParser(description="Prepare Hive-partitioned Glicko-2 Parquet datasets.")
    parser.add_argument("--category", type=str, nargs="+", default=["all"])
    parser.add_argument("--speed", type=str, nargs="+", default=None)
    parser.add_argument("--partitions", type=str, nargs="+", default=["2013"])
    parser.add_argument("--wave-size", type=int, default=3)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    targets = resolve_targets(args.category, args.speed)
    partitions = expand_partitions(args.partitions)
    first_part = next(iter(partitions))
    part_tag = first_part if len(partitions) == 1 else f"{first_part}-to-{partitions[-1]}"
    prepare_datasets_from_lichess(
        targets=targets,
        partitions=partitions,
        part_tag=part_tag,
        date_tag="",
        refresh=args.refresh,
        max_workers=args.max_workers,
        wave_size=args.wave_size,
    )


if __name__ == "__main__":
    main()
