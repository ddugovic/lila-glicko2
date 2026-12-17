import calendar
import io
import urllib.request
from urllib.parse import urlsplit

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

WANTED_KEYS: frozenset[bytes] = frozenset(
    {
        b"Event",
        b"Site",
        b"White",
        b"Black",
        b"Result",
        b"UTCDate",
        b"UTCTime",
        b"TimeControl",
        b"WhiteElo",
        b"BlackElo",
        b"WhiteTitle",
        b"BlackTitle",
    }
)


def lichess_db_url(category: str, year_month: str) -> str:
    """Builds the official Lichess database URL for a category and YYYY-MM string."""
    db_cat = LICHESS_DB_CATEGORY[category]
    host = ".".join(["database", "lichess", "org"])
    return f"https://{host}/{db_cat}/lichess_db_{db_cat}_rated_{year_month}.pgn.zst"


def parse_game_id(site: str | None) -> str:
    """Extracts a Lichess game ID from its PGN Site URL."""
    if not site:
        raise ValueError("Missing PGN Site tag; cannot determine Lichess game ID.")

    parsed = urlsplit(site)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"lichess.org", "www.lichess.org"}:
        raise ValueError(f"Invalid Lichess game Site URL: {site!r}")

    path_parts = parsed.path.strip("/").split("/")
    if len(path_parts) != 1 or not path_parts[0] or not path_parts[0].isalnum():
        raise ValueError(f"Invalid Lichess game ID in Site URL: {site!r}")
    return path_parts[0]


def iter_pgn_headers(url: str, timeout: int = 60):
    """Streams a .pgn.zst URL and yields one dict of PGN header tags per game."""
    req = urllib.request.Request(url, headers={"User-Agent": "ddugovic/lila-glicko2"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(resp, read_size=1 << 20) as zreader:
            byte_stream = io.BufferedReader(zreader, buffer_size=1 << 20)
            tags: dict[str, str] = {}
            in_moves = False

            for raw_line in byte_stream:
                if raw_line.startswith(b"["):
                    if in_moves and tags:
                        yield tags
                        tags = {}
                        in_moves = False

                    space_idx = raw_line.find(b" ")
                    if space_idx != -1:
                        key_bytes = raw_line[1:space_idx]
                        if key_bytes in WANTED_KEYS:
                            first_q = raw_line.find(b'"', space_idx + 1)
                            last_q = raw_line.rfind(b'"')
                            if first_q != -1 and last_q > first_q:
                                tags[key_bytes.decode("ascii")] = raw_line[first_q + 1 : last_q].decode("utf-8", errors="replace")
                elif tags:
                    in_moves = True

            if tags:
                yield tags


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
        y = int(utc_date[0:4])
        m = int(utc_date[5:7])
        d = int(utc_date[8:10])
        hh = int(utc_time[0:2])
        mm = int(utc_time[3:5])
        ss = int(utc_time[6:8])
        ts = calendar.timegm((y, m, d, hh, mm, ss))
        iso_date = f"{y:04d}-{m:02d}-{d:02d}"
        return ts, iso_date
    except ValueError:
        return None


def parse_optional_int(val: str | None) -> int | None:
    if not val:
        return None
    try:
        return int(val)
    except ValueError:
        return None


def parse_game_row(
    tags: dict[str, str],
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[str, str, float, int, int | None, int | None, str, str, str, str] | None:
    """Validates and converts a rated PGN header dict into a typed row."""
    score = RESULT_SCORES.get(tags.get("Result", ""))
    if score is None:
        return None

    white = tags.get("White")
    black = tags.get("Black")
    if not white or white == "?" or not black or black == "?":
        return None

    parsed_dt = parse_utc_epoch(tags.get("UTCDate", ""), tags.get("UTCTime", ""))
    if parsed_dt is None:
        return None
    timestamp, iso_date = parsed_dt
    if start_date and iso_date < start_date:
        return None
    if end_date and iso_date > end_date:
        return None

    time_control = tags.get("TimeControl", "")
    speed = classify_speed(tags.get("Event", ""), time_control)
    if speed is None:
        return None

    return (
        white,
        black,
        score,
        timestamp,
        parse_optional_int(tags.get("WhiteElo")),
        parse_optional_int(tags.get("BlackElo")),
        time_control,
        speed,
        tags.get("WhiteTitle", ""),
        tags.get("BlackTitle", ""),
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
