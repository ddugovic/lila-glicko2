import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub.errors import RepositoryNotFoundError

from upload_hives import destination_for_hive, upload_hives


class FakeHfApi:
    def __init__(self, existing_repos: set[str] | None = None):
        self.existing_repos = set(existing_repos or ())
        self.created = []
        self.commits = []

    def create_repo(self, **kwargs):
        self.existing_repos.add(kwargs["repo_id"])
        self.created.append(kwargs)

    def create_commit(self, **kwargs):
        if kwargs["repo_id"] not in self.existing_repos:
            resp = SimpleNamespace(
                status_code=404,
                headers={},
                text="Not Found",
                request=SimpleNamespace(method="POST", url="https://huggingface.co"),
                json=lambda: {},
            )
            raise RepositoryNotFoundError("Repository not found", response=resp)
        self.commits.append(kwargs)


class UploadHivesTests(unittest.TestCase):
    def test_standard_speed_and_variant_routes(self):
        self.assertEqual(
            destination_for_hive("Toadofsky", "standard", "2025", "03", "blitz"),
            ("Toadofsky/blitz-chess-indexes", "data/year=2025/month=03/speed=blitz/indexes.parquet"),
        )
        self.assertEqual(
            destination_for_hive("Toadofsky", "atomic", "2025", "03", "realtime"),
            ("Toadofsky/atomic-chess-indexes", "data/year=2025/month=03/speed=realtime/indexes.parquet"),
        )

    def test_uploads_public_hive_and_repeats_to_same_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            hive = Path(temp_dir) / "standard/year=2025/month=03/blitz.parquet"
            hive.parent.mkdir(parents=True)
            pq.write_table(pa.table({"game_id": ["fixture"], "white": ["alpha"]}), hive)
            empty_hive = hive.with_name("bullet.parquet")
            pq.write_table(
                pa.table({"game_id": pa.array([], type=pa.string()), "white": pa.array([], type=pa.string())}),
                empty_hive,
            )
            (hive.parent / "rapid.parquet").touch()
            api = FakeHfApi()

            self.assertEqual(upload_hives(temp_dir, api=api), 1)
            self.assertEqual(upload_hives(temp_dir, api=api), 1)

        self.assertEqual(len(api.created), 1)
        self.assertFalse(api.created[0]["private"])
        self.assertEqual(len(api.commits), 2)
        self.assertEqual(api.commits[0]["repo_id"], "Toadofsky/blitz-chess-indexes")
        self.assertEqual(
            api.commits[0]["operations"][0].path_in_repo,
            api.commits[1]["operations"][0].path_in_repo,
        )

    def test_batches_multiple_variant_files_into_single_commit(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            for speed in ("blitz", "bullet", "realtime"):
                hive = Path(temp_dir) / f"atomic/year=2025/month=03/{speed}.parquet"
                hive.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.table({"game_id": ["fixture"], "white": ["alpha"]}), hive)

            api = FakeHfApi(existing_repos={"Toadofsky/atomic-chess-indexes"})
            self.assertEqual(upload_hives(temp_dir, api=api), 3)

        self.assertEqual(len(api.created), 0)
        self.assertEqual(len(api.commits), 1)
        self.assertEqual(api.commits[0]["repo_id"], "Toadofsky/atomic-chess-indexes")
        self.assertEqual(
            [op.path_in_repo for op in api.commits[0]["operations"]],
            [
                "data/year=2025/month=03/speed=blitz/indexes.parquet",
                "data/year=2025/month=03/speed=bullet/indexes.parquet",
                "data/year=2025/month=03/speed=realtime/indexes.parquet",
            ],
        )

    def test_empty_data_directories_skip_upload(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing = Path(temp_dir) / "missing"
            empty = Path(temp_dir) / "empty"
            empty.mkdir()

            self.assertEqual(upload_hives(missing), 0)
            self.assertEqual(upload_hives(empty), 0)


if __name__ == "__main__":
    unittest.main()
