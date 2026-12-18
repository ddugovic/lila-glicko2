## Glicko-2 Tuning for Lichess

Research with Google Gemini, powered by https://database.lichess.org/

### Background

Lichess ratings are useful for:
- match-making (lobby, puzzle, tournament)
- global ranking (leaderboard)
- TV and self-assessment (provisional - print question mark)

A properly configured Glicko-2 system offers great predictive accuracy
maximizing orthogonality of system characteristics, in stark contrast
to ad-hoc US Chess Rating system (age, half-K, bonus, effective N)
thresholds and piece-wise functions which are hard to tune, but also
in contrast to TrueSkill which can be sensitive to immediate outcomes.
This allows for testing evidence-based changes (first-move advantage).

### Lichess system parameters

	val minDeviation = 45
	val maxDeviation = 500d
	val defaultVolatility = 0.09d
	val maxVolatility = 0.1d
	val default = new Glicko(1500d, maxDeviation, defaultVolatility)

### References

- Glicko: https://glicko.net/glicko/glicko.pdf
- Glicko-2: https://glicko.net/glicko/glicko2.pdf
- Glicko-Boost: https://glicko.net/glicko/glicko-boost.pdf

### Uploading Hive indexes

Set `HF_TOKEN` to a Hugging Face token with write access, then run:

```sh
python upload_hives.py
```

The uploader scans `data/<category>/year=YYYY/month=MM/<speed>.parquet`. Standard
speeds go to separate repos such as `Toadofsky/blitz-chess-indexes`; each variant
goes to its own repo such as `Toadofsky/atomic-chess-indexes`. Repositories are
public, and uploading an existing partition replaces the file at the same path.
Hive Parquets include the Lichess game ID as their first column. Use `--owner` or
`--data-dir` to override the defaults. Cached hives without that leading column
or containing Elo columns are rebuilt by the loader. Both the Lichess and
Hugging Face ingestion paths omit the unused player Elo columns.
If there are no Hive files to upload, it logs that fact and exits successfully.
Zero-byte and zero-row Parquet files are skipped rather than uploaded.

Use `--source hf` in tuning/report commands to load the prepared Hive indexes
from the corresponding `Toadofsky/*-chess-indexes` dataset repositories.

### High-throughput Lichess PGN parsing

Both Lichess ingestion paths automatically use `pgn-extract` when it is
available on `PATH`, streaming decompressed PGN through the native parser.
Install `pgn-extract` for maximum throughput on multi-gigabyte database dumps.
If it is unavailable, ingestion falls back to the built-in Python header
scanner.
