from datetime import datetime, timezone

LILA_RATING_PERIOD_DAYS = 1.0 / 0.21436  # ~4.66505 days

FIRST_AVAILABLE_MONTH: dict[str, str] = {
    "standard": "2013-01",
    "chess960": "2013-08",
    "king-of-the-hill": "2014-07",
    "three-check": "2014-07",
    "antichess": "2014-12",
    "atomic": "2015-01",
    "horde": "2015-04",
    "crazyhouse": "2016-01",
    "racing-kings": "2016-01",
    "ultrabullet": "2017-01",
}


def latest_completed_month() -> str:
    now = datetime.now(timezone.utc)
    if now.month == 1:
        return f"{now.year - 1}-12"
    return f"{now.year}-{now.month - 1:02d}"


def first_available_month(category: str, speed: str) -> str:
    return max(
        FIRST_AVAILABLE_MONTH.get(category, "2013-01"),
        FIRST_AVAILABLE_MONTH.get(speed, "2013-01"),
    )


def filter_available_year_months(category: str, speed: str, year_months: list[str]) -> list[str]:
    earliest = first_available_month(category, speed)
    return [year_month for year_month in year_months if year_month >= earliest]


CATEGORY_REPOS: dict[str, str] = {
    "standard": "Lichess/standard-chess-games",
    "antichess": "Lichess/antichess-chess-games",
    "atomic": "Lichess/atomic-chess-games",
    "chess960": "Lichess/chess960-chess-games",
    "crazyhouse": "Lichess/crazyhouse-chess-games",
    "horde": "Lichess/horde-chess-games",
    "king-of-the-hill": "Lichess/king-of-the-hill-chess-games",
    "racing-kings": "Lichess/racing-kings-chess-games",
    "three-check": "Lichess/three-check-chess-games",
}

HIVE_REPO_OWNER = "Toadofsky"


def hive_repo_id(category: str, speed: str) -> str:
    repo_name = f"{speed}-chess-indexes" if category == "standard" else f"{category}-chess-indexes"
    return f"{HIVE_REPO_OWNER}/{repo_name}"


VARIANT_CATEGORIES = [c for c in CATEGORY_REPOS if c != "standard"]
STANDARD_SPEEDS = ["ultrabullet", "bullet", "blitz", "rapid", "classical", "correspondence"]
VALID_SPEEDS = ["realtime", *STANDARD_SPEEDS]
COLOR_ADV_ELO: dict[str, float] = {
    "standard": 11.782457,
    "crazyhouse": 20.30966,
}


def speed_where_clause(speed: str) -> str:
    if speed == "realtime":
        return "AND Event NOT LIKE '%Correspondence%' AND TimeControl != '-'"
    if speed == "correspondence":
        return "AND (Event LIKE '%Correspondence%' OR TimeControl = '-')"

    est_sec = "(TRY_CAST(split_part(TimeControl, '+', 1) AS DOUBLE) + 40.0 * COALESCE(TRY_CAST(split_part(TimeControl, '+', 2) AS DOUBLE), 0.0))"
    bounds = {
        "ultrabullet": f"{est_sec} < 30",
        "bullet": f"{est_sec} >= 30 AND {est_sec} < 180",
        "blitz": f"{est_sec} >= 180 AND {est_sec} < 480",
        "rapid": f"{est_sec} >= 480 AND {est_sec} < 1500",
        "classical": f"{est_sec} >= 1500",
    }[speed]
    return f"AND Event NOT LIKE '%Correspondence%' AND TimeControl LIKE '%+%' AND {bounds}"


def resolve_targets(raw_categories: list[str], raw_speeds: list[str] | None) -> list[tuple[str, str]]:
    cats: list[str] = []
    implicit_targets: list[tuple[str, str]] = []

    for item in raw_categories:
        for raw in item.split(","):
            key = raw.strip().lower()
            if not key:
                continue
            if key == "all":
                cats.extend(c for c in CATEGORY_REPOS if c not in cats)
            elif key == "variants":
                cats.extend(c for c in VARIANT_CATEGORIES if c not in cats)
            elif key in CATEGORY_REPOS:
                if key not in cats:
                    cats.append(key)
            elif key in STANDARD_SPEEDS:
                pair = ("standard", key)
                if pair not in implicit_targets:
                    implicit_targets.append(pair)
            else:
                valid = ", ".join(["all", "variants", *CATEGORY_REPOS, *STANDARD_SPEEDS])
                raise ValueError(f"Unknown category '{raw}'. Valid: {valid}")

    speeds: list[str] = []
    include_unsplit_variants = False
    if raw_speeds:
        for item in raw_speeds:
            for raw in item.split(","):
                key = raw.strip().lower().replace("real-time", "realtime")
                if not key:
                    continue
                if key == "all":
                    include_unsplit_variants = True
                    speeds.extend(s for s in STANDARD_SPEEDS if s not in speeds)
                elif key in VALID_SPEEDS:
                    if key not in speeds:
                        speeds.append(key)
                else:
                    raise ValueError(f"Unknown speed '{raw}'. Valid: all, {', '.join(VALID_SPEEDS)}")

    targets: list[tuple[str, str]] = list(implicit_targets)
    for cat in cats:
        if cat == "standard":
            for s in [s for s in speeds if s != "realtime"] or STANDARD_SPEEDS:
                if (cat, s) not in targets:
                    targets.append((cat, s))
        else:
            var_speeds = list(speeds) if speeds else ["realtime"]
            if include_unsplit_variants and "realtime" not in var_speeds:
                var_speeds.insert(0, "realtime")
            for s in var_speeds:
                if (cat, s) not in targets:
                    targets.append((cat, s))
    return targets


def expand_partitions(partitions: list[str]) -> list[str]:
    expanded: list[str] = []
    for raw in partitions:
        token = raw.strip()
        if ".." not in token:
            expanded.append(token)
            continue
        start_s, _, end_s = token.partition("..")
        if len(start_s) == 4 and len(end_s) == 4 and start_s.isdigit() and end_s.isdigit():
            y1, y2 = int(start_s), int(end_s)
            if y1 > y2:
                raise ValueError(f"Invalid year range '{token}': start > end.")
            expanded.extend(str(y) for y in range(y1, y2 + 1))
        elif len(start_s) == 7 and len(end_s) == 7 and start_s[4] == "-" and end_s[4] == "-":
            y1, m1 = int(start_s[:4]), int(start_s[5:])
            y2, m2 = int(end_s[:4]), int(end_s[5:])
            if (y1, m1) > (y2, m2) or not (1 <= m1 <= 12 and 1 <= m2 <= 12):
                raise ValueError(f"Invalid month range '{token}'.")
            cur_y, cur_m = y1, m1
            while (cur_y, cur_m) <= (y2, m2):
                expanded.append(f"{cur_y}-{cur_m:02d}")
                cur_m += 1
                if cur_m > 12:
                    cur_m = 1
                    cur_y += 1
        else:
            raise ValueError(f"Invalid range '{token}'. Use YYYY..YYYY or YYYY-MM..YYYY-MM.")
    return expanded


def resolve_partition_prefixes(partitions: list[str]) -> list[str]:
    prefixes: list[str] = []
    for raw in expand_partitions(partitions):
        p = raw.strip()
        if len(p) == 4 and p.isdigit():
            prefixes.append(f"data/year={p}/")
        else:
            year, sep, month = p.partition("-")
            if sep == "-" and len(year) == 4 and year.isdigit() and len(month) in (1, 2) and month.isdigit():
                prefixes.append(f"data/year={year}/month={month.zfill(2)}/")
            else:
                raise ValueError(f"Invalid partition '{raw}'. Use YYYY, YYYY-MM, YYYY..YYYY, or YYYY-MM..YYYY-MM.")
    return prefixes


def make_label(category: str, speed: str, part_tag: str, date_tag: str) -> str:
    cat_slug = category.replace("-", "_")
    base = speed if category == "standard" else (cat_slug if speed == "realtime" else f"{cat_slug}_{speed}")
    return f"{base}_{part_tag}{date_tag}"


def expand_year_months(partitions: list[str]) -> list[str]:
    latest = latest_completed_month()
    month_list: list[str] = []
    for token in expand_partitions(partitions):
        if len(token) == 4 and token.isdigit():
            month_list.extend(f"{token}-{m:02d}" for m in range(1, 13) if f"{token}-{m:02d}" <= latest)
        else:
            y, _, m = token.partition("-")
            ym = f"{y}-{m.zfill(2)}"
            if ym <= latest:
                month_list.append(ym)
    return month_list


def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Expand partition tokens into YYYY-MM JSON or CI matrices.")
    parser.add_argument("partitions", nargs="+")
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument("--source", type=str, default="hf")
    args = parser.parse_args()

    if args.category is not None:
        if args.category == "all":
            cats = ["standard", *VARIANT_CATEGORIES]
        elif args.category == "variants":
            cats = list(VARIANT_CATEGORIES)
        else:
            cats = [args.category]

        tasks: list[dict[str, str]] = []
        if args.source == "lichess":
            latest = latest_completed_month()
            raw_tokens = expand_partitions(args.partitions)
            for cat in cats:
                earliest = FIRST_AVAILABLE_MONTH.get(cat, "2013-01")
                seen: set[str] = set()
                for tok in raw_tokens:
                    if len(tok) == 4 and tok.isdigit():
                        if f"{tok}-12" < earliest or f"{tok}-01" > latest:
                            continue
                        if cat != "standard" or int(tok) < 2019:
                            if tok not in seen:
                                seen.add(tok)
                                tasks.append({"category": cat, "partition": tok})
                        else:
                            for m in range(1, 13):
                                ym = f"{tok}-{m:02d}"
                                if earliest <= ym <= latest and ym not in seen:
                                    seen.add(ym)
                                    tasks.append({"category": cat, "partition": ym})
                    else:
                        y, _, m = tok.partition("-")
                        ym = f"{y}-{m.zfill(2)}"
                        if earliest <= ym <= latest and ym not in seen:
                            seen.add(ym)
                            tasks.append({"category": cat, "partition": ym})

        print(json.dumps({"categories": cats, "tasks": tasks}))
        return

    print(json.dumps(expand_year_months(args.partitions)))


if __name__ == "__main__":
    main()
