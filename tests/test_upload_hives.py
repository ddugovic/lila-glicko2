import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from upload_hives import destination_for_hive, upload_hives


class FakeHfApi:
    def __init__(self):
        self.created = []
        self.settings = []
        self.uploads = []

    def create_repo(self, **kwargs):
        self.created.append(kwargs)

    def update_repo_settings(self, **kwargs):
        self.settings.append(kwargs)

    def upload_file(self, **kwargs):
        self.uploads.append(kwargs)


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
            pq.write_table(pa.table({"game_id": pa.array([], type=pa.string()), "white": pa.array([], type=pa.string())}), empty_hive)
            (hive.parent / "rapid.parquet").touch()
            api = FakeHfApi()

            self.assertEqual(upload_hives(temp_dir, api=api), 1)
            self.assertEqual(upload_hives(temp_dir, api=api), 1)

        self.assertEqual(len(api.created), 2)
        self.assertTrue(all(call["private"] is False for call in api.created))
        self.assertTrue(all(call["private"] is False for call in api.settings))
        self.assertEqual(len(api.uploads), 2)
        self.assertEqual(api.uploads[0]["repo_id"], "Toadofsky/blitz-chess-indexes")
        self.assertEqual(api.uploads[0]["path_in_repo"], api.uploads[1]["path_in_repo"])

    def test_empty_data_directories_skip_upload(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing = Path(temp_dir) / "missing"
            empty = Path(temp_dir) / "empty"
            empty.mkdir()

            self.assertEqual(upload_hives(missing), 0)
            self.assertEqual(upload_hives(empty), 0)


if __name__ == "__main__":
    unittest.main()
