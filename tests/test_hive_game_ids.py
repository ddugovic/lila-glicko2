import datetime as dt
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from dataset_loader import prepare_datasets
from lichess_loader import ARROW_FIELDS
from partitions import hive_repo_id


class FakeHfApi:
    def __init__(self, entries):
        self.entries = entries
        self.repo_ids = []

    def list_repo_tree(self, repo_id, repo_type, recursive):
        self.repo_ids.append(repo_id)
        return self.entries


class HfHiveLoaderTests(unittest.TestCase):
    def test_routes_standard_speed_to_personal_repo_and_loads_hive_schema(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            original_cwd = os.getcwd()
            try:
                root = Path(temp_dir)
                os.chdir(root)
                hive = root / "source.parquet"
                pq.write_table(
                    pa.table(
                        {
                            "Event": ["Rated Blitz game", "Rated Blitz game"],
                            "Site": ["https://lichess.org", "https://lichess.org"],
                            "White": ["alpha", "gamma"],
                            "Black": ["beta", "delta"],
                            "Result": ["1-0", "1/2-1/2"],
                            "WhiteTitle": ["FM", ""],
                            "BlackTitle": ["", "IM"],
                            "UTCDate": [dt.date(2020, 1, 1), dt.date(2020, 1, 2)],
                            "UTCTime": [dt.time(0, 0, 0), dt.time(0, 0, 0)],
                            "Termination": ["Normal", "Time forfeit"],
                            "TimeControl": ["180+0", "180+0"],
                        },
                        schema=ARROW_FIELDS,
                    ),
                    hive,
                )
                entry = SimpleNamespace(
                    path="data/year=2020/month=01/speed=blitz/indexes.parquet",
                    size=hive.stat().st_size,
                )
                api = FakeHfApi([entry])

                with (
                    patch("dataset_loader.HfApi", return_value=api),
                    patch("dataset_loader.hf_hub_download", return_value=str(hive)),
                    patch("dataset_loader._cleanup_hf_file"),
                ):
                    ready = prepare_datasets(
                        targets=[("standard", "blitz")],
                        partitions=["2020"],
                        part_tag="2020",
                        date_tag="",
                        end_date="2020-01-01",
                        source="hf",
                        batch_size=1,
                    )

                self.assertEqual(api.repo_ids, ["Toadofsky/blitz-chess-indexes"])
                self.assertEqual(hive_repo_id("atomic", "realtime"), "Toadofsky/atomic-chess-indexes")
                path = ready[("standard", "blitz")][1]
                result = pq.read_table(path)
                self.assertEqual(
                    result.column_names,
                    ["white", "black", "score", "timestamp", "time_control", "white_title", "black_title"],
                )
                self.assertEqual(result["white"].to_pylist(), ["alpha"])
                self.assertEqual(result["timestamp"].to_pylist(), [1577836800])
                self.assertEqual(result["white_title"].to_pylist(), ["FM"])
                self.assertNotIn("Site", result.column_names)
            finally:
                os.chdir(original_cwd)


if __name__ == "__main__":
    unittest.main()
