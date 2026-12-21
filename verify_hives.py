import argparse
import os
import sys

from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError

from partitions import (
    CATEGORY_HELP,
    SPEED_HELP,
    expand_year_months,
    first_available_month,
    hive_repo_id,
    resolve_targets,
)


def verify_hives(
    partitions: list[str],
    categories: list[str],
    speeds: list[str] | None = None,
    hf_token: str | None = None,
    api=None,
) -> dict[str, list[str]]:
    """Checks HF dataset repos for missing Hive Parquet partitions and returns missing YYYY-MM lists by repo."""
    if api is None:
        api = HfApi(token=hf_token)

    all_months = expand_year_months(partitions)
    targets = resolve_targets(categories, speeds)
    missing_by_repo: dict[str, list[str]] = {}

    for cat, spd in targets:
        repo = hive_repo_id(cat, spd)
        try:
            existing = {p for p in api.list_repo_files(repo, repo_type="dataset") if p.endswith("/indexes.parquet")}
        except RepositoryNotFoundError:
            existing = set()

        earliest = first_available_month(cat, spd)
        missing = [ym for ym in all_months if ym >= earliest and f"data/year={ym[:4]}/month={ym[5:]}/speed={spd}/indexes.parquet" not in existing]
        missing_by_repo[repo] = missing
        suffix = f" -> {', '.join(missing)}" if missing else ""
        print(f"{repo}: {len(existing)} present, {len(missing)} missing{suffix}")

    return missing_by_repo


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify expected Hive Parquet partitions exist on Hugging Face.")
    parser.add_argument("--category", nargs="+", default=["all"], help=CATEGORY_HELP)
    parser.add_argument("--speed", nargs="+", default=None, help=SPEED_HELP)
    parser.add_argument("--partitions", nargs="+", default=["2013..2026"], help="Partition tokens (default: 2013..2026)")
    args = parser.parse_args()

    missing_by_repo = verify_hives(
        partitions=args.partitions,
        categories=args.category,
        speeds=args.speed,
        hf_token=os.environ.get("HF_TOKEN"),
    )
    total_missing = sum(len(m) for m in missing_by_repo.values())
    if total_missing:
        print(f"\nMissing {total_missing} total partition(s) across {sum(bool(m) for m in missing_by_repo.values())} repo(s).")
        sys.exit(1)
    print("\nAll expected Hive partitions are present.")


if __name__ == "__main__":
    main()
