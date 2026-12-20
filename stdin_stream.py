import re
import sys
from typing import BinaryIO, Iterator

from pgn_stream import WANTED_KEYS

_HEADER_BLOCK_RE = re.compile(rb'(?:\[[A-Za-z]+ "[^"]*"\]\r?\n)+')
_TAG_RE = re.compile(rb'\[([A-Za-z]+) "([^"]*)"\]')


def _yield_blocks(blob: bytes) -> Iterator[dict[str, str]]:
    for block in _HEADER_BLOCK_RE.finditer(blob):
        tags: dict[str, str] = {}
        for m in _TAG_RE.finditer(block.group(0)):
            if key := WANTED_KEYS.get(m.group(1)):
                tags[key] = m.group(2).decode("utf-8", errors="replace")
        if tags:
            yield tags


def iter_pgn_headers_from_stream(stream: BinaryIO | None = None, chunk_size: int = 16 << 20) -> Iterator[dict[str, str]]:
    """Reads uncompressed PGN bytes from stdin (or a binary stream) in 16 MB aligned chunks."""
    src = stream or sys.stdin.buffer
    buf = b""
    while chunk := src.read(chunk_size):
        buf += chunk
        split_idx = buf.rfind(b"\n\n")
        if split_idx == -1:
            continue

        window = buf[: split_idx + 2]
        buf = buf[split_idx + 2 :]
        yield from _yield_blocks(window)

    if buf:
        yield from _yield_blocks(buf)
