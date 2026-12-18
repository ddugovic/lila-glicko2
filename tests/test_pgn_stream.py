import unittest
from io import BytesIO

from pgn_stream import _iter_header_tags


class PgnHeaderStreamingTests(unittest.TestCase):
    def test_yields_wanted_headers_before_moves(self):
        pgn = (
            b'[Event "Rated Blitz"]\n[White "Alice"]\n[Black "Bob"]\n[Result "1-0"]\n[WhiteElo "2000"]\n\n'
            b"1. e4 e5 1-0\n\n"
            b'[Event "Rated Rapid"]\n[White "Carol"]\n[Black "Dan"]\n[Result "0-1"]\n\n'
            b"1. d4 d5 0-1\n"
        )

        games = list(_iter_header_tags(BytesIO(pgn)))

        self.assertEqual(len(games), 2)
        self.assertEqual(games[0]["White"], "Alice")
        self.assertNotIn("WhiteElo", games[0])
        self.assertEqual(games[1]["Black"], "Dan")

    def test_yields_final_header_block_at_eof(self):
        pgn = b'[White "Alice"]\n[Black "Bob"]\n'

        self.assertEqual(list(_iter_header_tags(BytesIO(pgn))), [{"White": "Alice", "Black": "Bob"}])


if __name__ == "__main__":
    unittest.main()
