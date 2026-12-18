import subprocess
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

from pgn_stream import _iter_pgn_extract_headers


class PgnExtractStreamingTests(unittest.TestCase):
    def test_streams_pgn_through_native_parser(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            parser = Path(temp_dir, "pgn-extract")
            parser.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "sys.stdout.buffer.write(sys.stdin.buffer.read())\n",
                encoding="utf-8",
            )
            parser.chmod(0o755)
            pgn = (
                b'[Event "Rated Blitz"]\n[White "Alice"]\n[Black "Bob"]\n[Result "1-0"]\n\n'
                b"1. e4 e5 1-0\n\n"
                b'[Event "Rated Rapid"]\n[White "Carol"]\n[Black "Dan"]\n[Result "0-1"]\n\n'
                b"1. d4 d5 0-1\n"
            )

            games = list(_iter_pgn_extract_headers(BytesIO(pgn), str(parser)))

        self.assertEqual(len(games), 2)
        self.assertEqual(games[0]["White"], "Alice")
        self.assertEqual(games[1]["Black"], "Dan")

    def test_reports_native_parser_failure(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            parser = Path(temp_dir, "pgn-extract")
            parser.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "sys.stderr.write('parser failed')\n"
                "sys.exit(2)\n",
                encoding="utf-8",
            )
            parser.chmod(0o755)

            with self.assertRaises(subprocess.CalledProcessError) as raised:
                list(_iter_pgn_extract_headers(BytesIO(b""), str(parser)))
            self.assertIn("parser failed", raised.exception.stderr)


if __name__ == "__main__":
    unittest.main()
