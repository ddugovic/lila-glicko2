import json
import subprocess
import sys
import unittest
from unittest.mock import patch

import partitions


class PartitionsTests(unittest.TestCase):
    def test_expand_year_months_clamps_to_latest_completed_month(self):
        with patch("partitions.latest_completed_month", return_value="2026-11"):
            self.assertEqual(
                partitions.expand_year_months(["2026"]),
                [f"2026-{m:02d}" for m in range(1, 12)],
            )
            self.assertEqual(partitions.expand_year_months(["2026-11", "2026-12"]), ["2026-11"])

    def test_matrix_batches_variants_by_year_for_full_year_tokens(self):
        code = (
            "import sys, json; "
            "import partitions; "
            "partitions.latest_completed_month = lambda: '2026-11'; "
            "sys.argv = ['partitions.py', '2020', '--category', 'all', '--source', 'lichess']; "
            "partitions.main()"
        )
        out = subprocess.check_output([sys.executable, "-c", code], text=True)
        payload = json.loads(out)
        tasks = payload["tasks"]

        std_tasks = [t["partition"] for t in tasks if t["category"] == "standard"]
        anti_tasks = [t["partition"] for t in tasks if t["category"] == "antichess"]

        self.assertEqual(std_tasks, [f"2020-{m:02d}" for m in range(1, 13)])
        self.assertEqual(anti_tasks, ["2020"])

    def test_matrix_preserves_exact_months_for_month_tokens(self):
        code = (
            "import sys, json; "
            "import partitions; "
            "partitions.latest_completed_month = lambda: '2026-11'; "
            "sys.argv = ['partitions.py', '2026-10..2026-12', '--category', 'all', '--source', 'lichess']; "
            "partitions.main()"
        )
        out = subprocess.check_output([sys.executable, "-c", code], text=True)
        payload = json.loads(out)
        tasks = payload["tasks"]

        std_tasks = [t["partition"] for t in tasks if t["category"] == "standard"]
        anti_tasks = [t["partition"] for t in tasks if t["category"] == "antichess"]

        self.assertEqual(std_tasks, ["2026-10", "2026-11"])
        self.assertEqual(anti_tasks, ["2026-10", "2026-11"])


if __name__ == "__main__":
    unittest.main()
