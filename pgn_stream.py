import calendar
import io
import os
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


def lichess_db_url(category: str, year_month: str) -> str:
    """Builds the official Lichess database URL for a category and YYYY-MM string."""
    db_cat = LICHESS_DB_CATEGORY[category]
    host = ".".join(["database", "lichess", "org"])
    return f"https://{host}/{db_cat}/lichess_db_{db_cat}_rated_{year_month}.pgn.zst"


def parse_game_id(site: str | None) -> str:
    """Extracts a Lichess game ID from its PGN Site URL using fast prefix slicing."""
    if not site:
        raise ValueError("Missing PGN Site tag; cannot determine Lichess game ID.")

    if site.startswith("https://lichess.org"):
        game_id = site[20:]
    elif site.startswith("http://lichess.org"):
        game_id = site[19:]
    else:
        parsed = urlsplit(site)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"lichess.org", "www.lichess.org"}:
            raise ValueError(f"Invalid Lichess game Site URL: {site!r}")
        game_id = parsed.path.strip("/")

    if not game_id or "/" in game_id or not game_id.isalnum():
        raise ValueError(f"Invalid Lichess game ID in Site URL: {site!r}")
    return game_id


def iter_pgn_headers(source: str, timeout: int = 60):
    """Streams a local .pgn.zst file (or HTTP URL) and yields one dict of PGN header tags per game."""
    if os.path.exists(source):
        raw_stream = open(source, "rb")
    else:
        req = urllib.request.Request(source, headers={"User-Agent": "ddugovic/lila-glicko2"})
        raw_stream = urllib.request.urlopen(req, timeout=timeout)

    with raw_stream as resp:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(resp, read_size=1 << 20) as zreader:
            byte_stream = io.BufferedReader(zreader, buffer_size=1 << 20)
            tags: dict[str, str] = {}
            in_headers = False

            for raw_line in byte_stream:
                if raw_line.startswith(b"["):
                    in_headers = True
                    b1 = raw_line[1]
                    if b1 == 87:  # 'W'
                        if raw_line.startswith(b'[White "'):
                            tags["White"] = raw_line.rstrip(b"\r\n")[8:-1].decode("utf-8", errors="replace")
                        elif raw_line.startswith(b'[WhiteTitle "'):
                            tags["WhiteTitle"] = raw_line.rstrip(b"\r\n")[13:-1].decode("utf-8", errors="replace")
                    elif b1 == 66:  # 'B'
                        if raw_line.startswith(b'[Black "'):
                            tags["Black"] = raw_line.rstrip(b"\r\n")[8:-1].decode("utf-8", errors="replace")
                        elif raw_line.startswith(b'[BlackTitle "'):
                            tags["BlackTitle"] = raw_line.rstrip(b"\r\n")[13:-1].decode("utf-8", errors="replace")
                    elif b1 == 82:  # 'R'
                        if raw_line.startswith(b'[Result "'):
                            tags["Result"] = raw_line.rstrip(b"\r\n")[9:-1].decode("utf-8", errors="replace")
                    elif b1 == 83:  # 'S'
                        if raw_line.startswith(b'[Site "'):
                            tags["Site"] = raw_line.rstrip(b"\r\n")[7:-1].decode("utf-8", errors="replace")
                    elif b1 == 85:  # 'U'
                        if raw_line.startswith(b'[UTCDate "'):
                            tags["UTCDate"] = raw_line.rstrip(b"\r\n")[10:-1].decode("utf-8", errors="replace")
                        elif raw_line.startswith(b'[UTCTime "'):
                            tags["UTCTime"] = raw_line.rstrip(b"\r\n")[10:-1].decode("utf-8", errors="replace")
                    elif b1 == 84:  # 'T'
                        if raw_line.startswith(b'[TimeControl "'):
                            tags["TimeControl"] = raw_line.rstrip(b"\r\n")[14:-1].decode("utf-8", errors="replace")
                    elif b1 == 69:  # 'E'
                        if raw_line.startswith(b'[Event "'):
                            tags["Event"] = raw_line.rstrip(b"\r\n")[8:-1].decode("utf-8", errors="replace")
                elif in_headers:
                    if tags:
                        yield tags
                        tags = {}
                    in_headers = False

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


def parse_game_row(
    tags: dict[str, str],
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[str, str, float, int, str, str, str, str] | None:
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
