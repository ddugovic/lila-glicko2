import io
import tempfile
import unittest
from unittest.mock import patch

import pyarrow.parquet as pq

from lichess_loader import ARROW_FIELDS, hive_parquet_path, ingest_month
from pgn_stream import WANTED_KEYS, _iter_header_tags, parse_game_id

BASE_URL = "https://lichess.org"
SAMPLE_PGN = (
    b'[Event "Rated Bullet"]\n'
    b'[Site "' + BASE_URL.encode() + b'/PpwPOZMq"]\n'
    b'[White "Abbot"]\n'
    b'[Black "Costello"]\n'
    b'[Result "0-1"]\n'
    b'[UTCDate "2017.04.01"]\n'
    b'[UTCTime "11:32:01"]\n'
    b'[TimeControl "300+0"]\n'
    b'[WhiteTitle "FM"]\n'
    b'[BlackTitle ""]\n\n'
    b"1. e4 c5 0-1\n\n"
)


class HiveGameIdTests(unittest.TestCase):
    def test_extracts_id_from_lichess_site_url(self):
        self.assertIn(b"Site", WANTED_KEYS)
        self.assertEqual(parse_game_id(f"{BASE_URL}/PpwPOZMq"), "PpwPOZMq")
        self.assertEqual(parse_game_id(f"{BASE_URL}/game/YMtjhTSi"), "YMtjhTSi")

    def test_ingestion_schemas_omit_elo_columns(self):
        self.assertEqual(ARROW_FIELDS.names[0], "game_id")
        self.assertNotIn("white_elo", ARROW_FIELDS.names)
        self.assertNotIn("black_elo", ARROW_FIELDS.names)

    def test_hive_parquet_stream_contains_game_id(self):
        expected_cols = ["game_id", "white", "black", "score", "timestamp", "time_control", "white_title", "black_title"]

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("lichess_loader.iter_pgn_headers", side_effect=lambda _url: _iter_header_tags(io.BytesIO(SAMPLE_PGN))):
                ingest_month("standard", "2017-04", {"blitz"}, batch_size=10, base_dir=temp_dir)

            out_path = hive_parquet_path("standard", "2017-04", "blitz", base_dir=temp_dir)
            table = pq.read_table(out_path)
            self.assertEqual(table.column_names, expected_cols)
            self.assertEqual(table["game_id"].to_pylist(), ["PpwPOZMq"])


if __name__ == "__main__":
    unittest.main()
