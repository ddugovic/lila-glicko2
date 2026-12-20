import unittest

from pgn_stream import lichess_db_url, parse_game_row


class PgnStreamTests(unittest.TestCase):
    def test_rejects_self_play_games(self):
        tags = {
            "Event": "Rated Blitz game",
            "Site": "https://lichess.org",
            "White": "SamePlayer",
            "Black": "SamePlayer",
            "Result": "1-0",
            "UTCDate": "2015.06.01",
            "UTCTime": "12:00:00",
            "TimeControl": "180+0",
        }
        self.assertIsNone(parse_game_row(tags))

    def test_parses_without_date_or_round_tags(self):
        tags = {
            "Event": "Rated Bullet game",
            "Site": "https://lichess.org",
            "White": "Abbot",
            "Black": "Costello",
            "Result": "0-1",
            "UTCDate": "2017.04.01",
            "UTCTime": "11:32:01",
            "TimeControl": "60+0",
        }
        row = parse_game_row(tags)
        self.assertIsNotNone(row)
        self.assertEqual(row.speed, "bullet")
        self.assertEqual(row.score, 0.0)

    def test_lichess_db_url_formatting(self):
        url = lichess_db_url("king-of-the-hill", "2020-01")
        self.assertTrue(url.endswith("/kingOfTheHill/lichess_db_kingOfTheHill_rated_2020-01.pgn.zst"))


if __name__ == "__main__":
    unittest.main()
