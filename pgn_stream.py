import calendar
import io
from typing import NamedTuple
from urllib.parse import urlsplit, urlunsplit

import aiohttp
import fsspec
import zstandard as zstd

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
}


class GameRow(NamedTuple):
    white: str
    black: str
    score: float
    timestamp: int
    time_control: str
    speed: str
    white_title: str
    black_title: str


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


def iter_pgn_headers(url: str, timeout: int = 60):
    """Streams a .pgn.zst URL via fsspec read-ahead and yields PGN header dicts."""
    client_kwargs = {
        "headers": {"User-Agent": "ddugovic/lila-glicko2"},
        "timeout": aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=timeout),
    }
    with fsspec.open(
        url,
        mode="rb",
        block_size=32 * 1024 * 1024,
        cache_type="readahead",
        client_kwargs=client_kwargs,
    ) as resp:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(resp, read_size=1 << 20) as zreader:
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


def parse_utc_epoch(utc_date: str, utc_time: str) -> tuple[int, str] | None:
    """Converts 'YYYY.MM.DD' + 'HH:MM:SS' into (unix_epoch_seconds, 'YYYY-MM-DD')."""
    if len(utc_date) != 10 or len(utc_time) != 8:
        return None
    try:
        year, month, day = int(utc_date[:4]), int(utc_date[5:7]), int(utc_date[8:10])
        hour, minute, second = int(utc_time[:2]), int(utc_time[3:5]), int(utc_time[6:8])
        ts = calendar.timegm((year, month, day, hour, minute, second))
        return ts, f"{year:04d}-{month:02d}-{day:02d}"
    except ValueError:
        return None


def parse_game_row(
    tags: dict[str, str],
    start_date: str | None = None,
    end_date: str | None = None,
) -> GameRow | None:
    """Validates and converts a rated PGN header dict into a typed GameRow."""
    score = RESULT_SCORES.get(tags.get("Result", ""))
    if score is None:
        return None

    white = tags.get("White")
    black = tags.get("Black")
    if not white or white == "?" or not black or black == "?" or white == black:
        return None

    parsed_dt = parse_utc_epoch(tags.get("UTCDate", ""), tags.get("UTCTime", ""))
    if parsed_dt is None:
        return None
    timestamp, iso_date = parsed_dt
    # Lichess DB outage on 2021-03-12 (OVH Strasbourg datacenter fire aftermath)
    # produced corrupted game results; TODO: narrow to exact outage UTC window.
    if iso_date == "2021-03-12":
        return None
    if start_date and iso_date < start_date:
        return None
    if end_date and iso_date > end_date:
        return None

    time_control = tags.get("TimeControl", "")
    speed = classify_speed(tags.get("Event", ""), time_control)
    if speed is None:
        return None

    return GameRow(
        white=white,
        black=black,
        score=score,
        timestamp=timestamp,
        time_control=time_control,
        speed=speed,
        white_title=tags.get("WhiteTitle", ""),
        black_title=tags.get("BlackTitle", ""),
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
