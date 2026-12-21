import calendar
import io
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple
from urllib.parse import urlsplit, urlunsplit

import urllib3
import zstandard as zstd
from urllib3.util.retry import Retry

LICHESS_DB_CATEGORY: dict[str, str] = {
    "standard": "standard",
    "antichess": "antichess",
    "atomic": "atomic",
    "chess960": "chess960",
    "crazyhouse": "crazyhouse",
    "horde": "horde",
    "king-of-the-hill": "kingOfTheHill",
    "racing-kings": "racingKings",
    "three-check": "threeCheck",
}

RESULT_SCORES: dict[str, float] = {
    "1-0": 1.0,
    "0-1": 0.0,
    "1/2-1/2": 0.5,
}

WANTED_KEYS: dict[bytes, str] = {
    b"Event": "Event",
    b"Site": "Site",
    b"White": "White",
    b"Black": "Black",
    b"Result": "Result",
    b"UTCDate": "UTCDate",
    b"UTCTime": "UTCTime",
    b"TimeControl": "TimeControl",
    b"WhiteTitle": "WhiteTitle",
    b"BlackTitle": "BlackTitle",
    b"Termination": "Termination",
}


class GameRow(NamedTuple):
    event: str
    site: str
    white: str
    black: str
    result: str
    score: float
    timestamp: int
    utc_date_days: int
    utc_time_ms: int
    time_control: str
    speed: str
    white_title: str
    black_title: str
    termination: str


def lichess_db_url(category: str, year_month: str) -> str:
    """Builds the official Lichess database URL for a category and YYYY-MM string."""
    db_cat = LICHESS_DB_CATEGORY[category]
    netloc = ".".join(("database", "lichess", "org"))
    path = f"/{db_cat}/lichess_db_{db_cat}_rated_{year_month}.pgn.zst"
    return urlunsplit(("https", netloc, path, "", ""))


def parse_game_id(site: str | None) -> str:
    """Extracts a Lichess game ID from its PGN Site URL."""
    if not site:
        raise ValueError("Missing PGN Site tag; cannot determine Lichess game ID.")

    parsed = urlsplit(site)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"lichess.org", "www.lichess.org"}:
        raise ValueError(f"Invalid Lichess game Site URL: {site!r}")

    path = parsed.path.strip("/")
    if path.startswith("game/"):
        path = path.removeprefix("game/")
    game_id = path.split("/", 1)[0]

    if not game_id or not game_id.isalnum():
        raise ValueError(f"Invalid Lichess game ID in Site URL: {site!r}")
    return game_id


def _iter_header_tags(byte_stream):
    """Parses PGN header blocks from a byte stream and yields one tag dict per game."""
    tags: dict[str, str] = {}

    for raw_line in byte_stream:
        if raw_line.startswith(b"["):
            space_idx = raw_line.find(b" ")
            if space_idx != -1 and (key := WANTED_KEYS.get(raw_line[1:space_idx])):
                first_q = raw_line.find(b'"', space_idx + 1)
                last_q = raw_line.rfind(b'"')
                if first_q != -1 and last_q > first_q:
                    tags[key] = raw_line[first_q + 1 : last_q].decode("utf-8", errors="replace")
        elif tags:
            yield tags
            tags = {}

    if tags:
        yield tags


class _ParallelRangeReader(io.RawIOBase):
    """Fetches a URL in parallel HTTP Range chunks and yields bytes sequentially."""

    def __init__(
        self,
        url: str,
        workers: int = 2,
        chunk_size: int = 64 * 1024 * 1024,
        timeout: int = 60,
    ):
        self.url = url
        self.chunk_size = chunk_size
        self.timeout = float(timeout)
        retries = Retry(
            total=10,
            backoff_factor=30.0,
            backoff_max=120.0,
            status_forcelist=[429, 500, 502, 503, 504],
            respect_retry_after_header=True,
        )
        self.http = urllib3.PoolManager(
            num_pools=1,
            maxsize=workers,
            retries=retries,
            headers={"User-Agent": "ddugovic/lila-glicko2"},
        )

        # Probe total file size via a 1-byte Range GET (avoids HEAD Content-Length issues)
        probe = self.http.request("GET", url, headers={"Range": "bytes=0-0"}, timeout=self.timeout)
        if probe.status not in (200, 206):
            raise RuntimeError(f"HTTP {probe.status} probing {url}")
        if probe.status == 206 and "Content-Range" in probe.headers:
            self.size = int(probe.headers["Content-Range"].rsplit("/", 1)[-1])
        else:
            self.size = int(probe.headers["Content-Length"])

        self.total_chunks = (self.size + chunk_size - 1) // chunk_size
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.futures = {}
        self.next_submit = 0
        self.next_read = 0
        self.buf = b""
        self.pos = 0
        self._fill_window(workers * 2)

    def _fetch(self, idx: int) -> bytes:
        start = idx * self.chunk_size
        end = min(start + self.chunk_size - 1, self.size - 1)
        resp = self.http.request(
            "GET",
            self.url,
            headers={"Range": f"bytes={start}-{end}"},
            timeout=self.timeout,
        )
        if resp.status not in (200, 206):
            raise RuntimeError(f"HTTP {resp.status} fetching bytes {start}-{end}")
        return resp.data

    def _fill_window(self, limit: int) -> None:
        while self.next_submit < self.total_chunks and len(self.futures) < limit:
            idx = self.next_submit
            self.futures[idx] = self.pool.submit(self._fetch, idx)
            self.next_submit += 1

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        if self.pos >= len(self.buf):
            if self.next_read >= self.total_chunks:
                return 0
            self.buf = self.futures.pop(self.next_read).result()
            self.pos = 0
            self.next_read += 1
            self._fill_window(self.pool._max_workers * 2)
        n = min(len(b), len(self.buf) - self.pos)
        b[:n] = self.buf[self.pos : self.pos + n]
        self.pos += n
        return n

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.http.clear()
        super().close()


def iter_pgn_headers(url: str, timeout: int = 60, workers: int = 2):
    """Streams a .pgn.zst URL over parallel HTTP Range connections and yields PGN header dicts."""
    with _ParallelRangeReader(url, workers=workers, timeout=timeout) as raw_stream:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(raw_stream, read_size=1 << 20) as zreader:
            byte_stream = io.BufferedReader(zreader, buffer_size=1 << 20)
            yield from _iter_header_tags(byte_stream)


def classify_speed(event: str, time_control: str) -> str | None:
    """Matches partitions.speed_where_clause exactly."""
    if "Correspondence" in event or time_control == "-":
        return "correspondence"
    if "+" not in time_control:
        return None
    base_s, _, inc_s = time_control.partition("+")
    try:
        est_sec = float(base_s) + 40.0 * float(inc_s)
    except ValueError:
        return None
    if est_sec < 30.0:
        return "ultrabullet"
    if est_sec < 180.0:
        return "bullet"
    if est_sec < 480.0:
        return "blitz"
    if est_sec < 1500.0:
        return "rapid"
    return "classical"


def parse_utc_epoch(utc_date: str, utc_time: str) -> tuple[int, int, int, str] | None:
    """Converts 'YYYY.MM.DD' + 'HH:MM:SS' into (unix_epoch_s, date32_days, time32_ms, 'YYYY-MM-DD')."""
    if len(utc_date) != 10 or len(utc_time) != 8:
        return None
    try:
        year, month, day = int(utc_date[:4]), int(utc_date[5:7]), int(utc_date[8:10])
        hour, minute, second = int(utc_time[:2]), int(utc_time[3:5]), int(utc_time[6:8])
        ts = calendar.timegm((year, month, day, hour, minute, second))
        days = ts // 86400
        time_ms = ((hour * 60 + minute) * 60 + second) * 1000
        return ts, days, time_ms, f"{year:04d}-{month:02d}-{day:02d}"
    except ValueError:
        return None


def parse_game_row(
    tags: dict[str, str],
    start_date: str | None = None,
    end_date: str | None = None,
) -> GameRow | None:
    """Validates and converts a rated PGN header dict into a typed GameRow."""
    result = tags.get("Result", "")
    score = RESULT_SCORES.get(result)
    if score is None:
        return None

    white = tags.get("White")
    black = tags.get("Black")
    if not white or white == "?" or not black or black == "?" or white == black:
        return None

    parsed_dt = parse_utc_epoch(tags.get("UTCDate", ""), tags.get("UTCTime", ""))
    if parsed_dt is None:
        return None
    timestamp, utc_date_days, utc_time_ms, iso_date = parsed_dt
    # Lichess DB outage on 2021-03-12 (OVH Strasbourg datacenter fire aftermath)
    # produced corrupted game results; TODO: narrow to exact outage UTC window.
    if iso_date == "2021-03-12":
        return None
    if start_date and iso_date < start_date:
        return None
    if end_date and iso_date > end_date:
        return None

    event = tags.get("Event", "")
    time_control = tags.get("TimeControl", "")
    speed = classify_speed(event, time_control)
    if speed is None:
        return None

    return GameRow(
        event=event,
        site=tags.get("Site", ""),
        white=white,
        black=black,
        result=result,
        score=score,
        timestamp=timestamp,
        utc_date_days=utc_date_days,
        utc_time_ms=utc_time_ms,
        time_control=time_control,
        speed=speed,
        white_title=tags.get("WhiteTitle", ""),
        black_title=tags.get("BlackTitle", ""),
        termination=tags.get("Termination", ""),
    )


if __name__ == "__main__":
    test_url = lichess_db_url("racing-kings", "2016-09")
    total = 0
    valid = 0
    for game_tags in iter_pgn_headers(test_url):
        total += 1
        if parse_game_row(game_tags) is not None:
            valid += 1
    print(f"Total games: {total:,} | Valid games: {valid:,}")
