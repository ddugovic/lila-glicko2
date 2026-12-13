import csv
import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np

from glicko2 import load_encoded_games, sweep_rating_periods
from glicko2_cohorts import CHESS_TITLES, TITLE_GPP_OFFSET
from partitions import LILA_RATING_PERIOD_DAYS
from sweep_report import build_cohorts, report_sweep_results


class TitleCohortTests(unittest.TestCase):
    def _write_games(self, rows: list[tuple], with_titles: bool = True) -> str:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        path = str(Path(temp_dir.name) / "games.parquet")
        con = duckdb.connect()
        self.addCleanup(con.close)
        if with_titles:
            con.execute(
                """
                CREATE TABLE games(
                    white VARCHAR, black VARCHAR, score FLOAT, timestamp INTEGER,
                    white_title VARCHAR, black_title VARCHAR
                )
                """
            )
        else:
            con.execute("CREATE TABLE games(white VARCHAR, black VARCHAR, score FLOAT, timestamp INTEGER)")
        con.executemany("INSERT INTO games VALUES (" + ",".join("?" for _ in rows[0]) + ")", rows)
        con.execute("COPY games TO ? (FORMAT PARQUET)", [path])
        return path

    def test_title_changes_create_distinct_game_scoped_players(self):
        path = self._write_games(
            [
                ("alpha", "beta", 1.0, 100, "IM", "FM"),
                ("beta", "bot", 0.0, 200, "FM", "BOT"),
                ("alpha", "plain", 0.5, 300, "GM", ""),
                ("bot", "plain", 1.0, 400, "BOT", ""),
            ]
        )
        white_ids, black_ids, scores, timestamps, n_players, bot_flags, white_title_players, black_title_players, player_titles = load_encoded_games(
            path, include_bot_flags=True, include_title_ids=True
        )

        im_player = white_title_players[0]
        gm_player = white_title_players[2]
        self.assertNotEqual(im_player, gm_player)
        self.assertEqual(player_titles[im_player], CHESS_TITLES.index("IM"))
        self.assertEqual(player_titles[gm_player], CHESS_TITLES.index("GM"))

        metrics, counts = sweep_rating_periods(
            white_ids,
            black_ids,
            scores,
            timestamps,
            n_players,
            np.array([LILA_RATING_PERIOD_DAYS]),
            warmup_games=0,
            bot_flags=bot_flags,
            white_title_player_ids=white_title_players,
            black_title_player_ids=black_title_players,
            title_player_titles=player_titles,
        )

        for title, expected_games in (("GM", 1), ("IM", 1), ("FM", 2), ("BOT", 2)):
            idx = CHESS_TITLES.index(title)
            self.assertEqual(counts[0, 24 + 2 * idx], 1)
            self.assertEqual(counts[0, 25 + 2 * idx], expected_games)
            self.assertTrue(np.isfinite(metrics[0, 26 + 2 * idx]))
            self.assertTrue(np.all(np.isfinite(metrics[0, TITLE_GPP_OFFSET + 3 * idx : TITLE_GPP_OFFSET + 3 * idx + 3])))

        gm_cohort = next(cohort for cohort in build_cohorts() if cohort[0] == "Player-Weighted (GM)")
        self.assertEqual(gm_cohort[5], TITLE_GPP_OFFSET)
        with tempfile.TemporaryDirectory() as output_dir:
            csv_path = str(Path(output_dir) / "sweep.csv")
            summary_path = str(Path(output_dir) / "summary.md")
            report_sweep_results(
                "fixture",
                np.array([LILA_RATING_PERIOD_DAYS]),
                metrics,
                counts,
                110,
                0,
                0,
                0,
                1,
                summary_path=summary_path,
                csv_path=csv_path,
            )
            with open(csv_path, newline="", encoding="utf-8") as f:
                row = next(iter(csv.DictReader(f)))
            self.assertAlmostEqual(float(row["title_gm_gpp_q25"]), metrics[0, TITLE_GPP_OFFSET])
            with open(summary_path, encoding="utf-8") as f:
                markdown = f.read()
            self.assertIn("Games/Period (Q25/50/75)", markdown)
            self.assertIn("Player-Weighted (GM)", markdown)

    def test_games_without_title_columns_have_empty_title_cohorts(self):
        path = self._write_games([("alpha", "beta", 1.0, 100)], with_titles=False)
        white_ids, black_ids, scores, timestamps, n_players, bot_flags, white_title_players, black_title_players, player_titles = load_encoded_games(
            path, include_bot_flags=True, include_title_ids=True
        )

        self.assertFalse(bot_flags.any())
        self.assertTrue(np.all(white_title_players == -1))
        self.assertTrue(np.all(black_title_players == -1))
        self.assertEqual(len(player_titles), 0)

        metrics, counts = sweep_rating_periods(
            white_ids,
            black_ids,
            scores,
            timestamps,
            n_players,
            np.array([LILA_RATING_PERIOD_DAYS]),
            warmup_games=0,
            bot_flags=bot_flags,
            white_title_player_ids=white_title_players,
            black_title_player_ids=black_title_players,
            title_player_titles=player_titles,
        )
        self.assertTrue(np.all(np.isnan(metrics[0, 26:])))
        self.assertTrue(np.all(counts[0, 24:] == 0))


if __name__ == "__main__":
    unittest.main()
