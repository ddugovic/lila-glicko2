import os
import tempfile
import unittest
from unittest.mock import patch

import pyarrow.parquet as pq

from ingest_lichess import PARQUET_SCHEMA, stream_month_to_parquet
from lichess_loader import CHUNK_SCHEMA, _stream_single_month
from pgn_stream import WANTED_KEYS, parse_game_id


class HiveGameIdTests(unittest.TestCase):
    def test_extracts_id_from_lichess_site_url(self):
        self.assertIn(b"Site", WANTED_KEYS)
        self.assertEqual(parse_game_id("https://lichess.org/PpwPOZMq"), "PpwPOZMq")

    def test_ingestion_schemas_omit_elo_columns(self):
        for schema in (CHUNK_SCHEMA, PARQUET_SCHEMA):
            self.assertNotIn("white_elo", schema.names)
            self.assertNotIn("black_elo", schema.names)

    def test_header_ingestion_parquet_omits_elo_columns(self):
        tags = {
            "Event": "Rated Bullet",
            "White": "Abbot",
            "Black": "Costello",
            "Result": "0-1",
            "UTCDate": "2017.04.01",
            "UTCTime": "11:32:01",
            "TimeControl": "300+0",
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            original_cwd = os.getcwd()
            try:
                os.chdir(temp_dir)
                out_path = "games.parquet"
                with patch("ingest_lichess.iter_pgn_headers", return_value=iter([tags])):
                    self.assertEqual(stream_month_to_parquet("standard", "2017-04", out_path, batch_size=1), 1)

                table = pq.read_table(out_path)
                self.assertEqual(table.column_names, ["white", "black", "score", "timestamp", "time_control", "speed"])
            finally:
                os.chdir(original_cwd)

    def test_hive_parquet_contains_game_id(self):
        tags = {
            "Site": "https://lichess.org/PpwPOZMq",
            "Event": "Rated Bullet",
            "White": "Abbot",
            "Black": "Costello",
            "Result": "0-1",
            "UTCDate": "2017.04.01",
            "UTCTime": "11:32:01",
            "TimeControl": "300+0",
            "WhiteTitle": "FM",
            "BlackTitle": "",
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            original_cwd = os.getcwd()
            try:
                os.chdir(temp_dir)
                with patch("lichess_loader.iter_pgn_headers", return_value=iter([tags])):
                    written_paths = _stream_single_month(
                        category="standard",
                        year_month="2017-04",
                        month_idx=1,
                        wanted_speeds={"blitz"},
                        include_realtime=False,
                        start_date=None,
                        end_date=None,
                        batch_size=10,
                    )

                self.assertEqual(CHUNK_SCHEMA.names[0], "game_id")
                self.assertNotIn("white_elo", CHUNK_SCHEMA.names)
                self.assertNotIn("black_elo", CHUNK_SCHEMA.names)
                table = pq.read_table(written_paths["blitz"])
                self.assertEqual(
                    table.column_names,
                    ["game_id", "white", "black", "score", "timestamp", "time_control", "white_title", "black_title"],
                )
                self.assertEqual(table["game_id"].to_pylist(), ["PpwPOZMq"])
            finally:
                os.chdir(original_cwd)


if __name__ == "__main__":
    unittest.main()
