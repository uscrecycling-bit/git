"""Local live-window sidecar I/O: zstd JSONL, 100 MB rotation, legacy .jsonl readers.

Observation only. Never drops record fields. A crash loses at most the last
unflushed append (persist interval is a few seconds). Readers accept old
uncompressed ``<day>.jsonl`` and new ``<day>.jsonl.zst`` / ``.partNNN`` files.
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

MAX_FILE_BYTES = 100 * 1024 * 1024
ZSTD_LEVEL = 3
_LOCK = threading.Lock()
_PART_RE = re.compile(
    r"^(?P<day>\d{4}-\d{2}-\d{2})(?:\.part(?P<n>\d+))?\.jsonl(?P<zst>\.zst)?$"
)
# No-zstandard fallback. Never the legacy ``<day>.jsonl``, which stays read-only.
_LIVE_RE = re.compile(
    r"^(?P<day>\d{4}-\d{2}-\d{2})\.live(?:\.part(?P<n>\d+))?\.jsonl$"
)


def zstd_available() -> bool:
    try:
        import zstandard  # noqa: F401
        return True
    except Exception:
        return False


def _day_of(day: str) -> str:
    return str(day)[:10]


def list_day_files(directory: str | Path, day: str) -> list[Path]:
    """Legacy jsonl first, then zstd, then rotated parts. Missing dir → []."""
    folder = Path(directory)
    day = _day_of(day)
    if not folder.is_dir():
        return []
    found: list[tuple[int, int, Path]] = []
    for path in folder.iterdir():
        if not path.is_file():
            continue
        m = _PART_RE.match(path.name)
        live = _LIVE_RE.match(path.name)
        if m and m.group("day") == day:
            part = int(m.group("n") or 0)
            kind = 2 if m.group("zst") else 0  # legacy jsonl, then live, then zstd
            found.append((part, kind, path))
        elif live and live.group("day") == day:
            part = int(live.group("n") or 0)
            found.append((part, 1, path))
    found.sort(key=lambda x: (x[0], x[1], x[2].name))
    return [p for _, _, p in found]


def day_has_files(directory: str | Path, day: str) -> bool:
    return bool(list_day_files(directory, day))


def _decode_jsonl_line(line: str) -> dict | None:
    line = line.strip()
    if not line:
        return None
    try:
        row = json.loads(line)
    except Exception:
        return None
    return row if isinstance(row, dict) else None


def _decode_jsonl_text(text: str) -> list[dict]:
    out: list[dict] = []
    for line in text.splitlines():
        row = _decode_jsonl_line(line)
        if row is not None:
            out.append(row)
    return out


def _iter_plain_records(path: Path):
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                row = _decode_jsonl_line(line)
                if row is not None:
                    yield row
    except Exception:
        return


def _iter_zst_records(path: Path):
    """Stream-decompress JSONL. Never holds the whole day file as one string."""
    try:
        import zstandard
    except Exception:
        return
    try:
        fh = path.open("rb")
    except Exception:
        return
    dctx = zstandard.ZstdDecompressor()
    buf = ""
    try:
        with fh:
            with dctx.stream_reader(fh, read_across_frames=True) as reader:
                while True:
                    try:
                        chunk = reader.read(1 << 16)
                    except Exception:
                        break
                    if not chunk:
                        break
                    buf += chunk.decode("utf-8", errors="ignore")
                    while True:
                        nl = buf.find("\n")
                        if nl < 0:
                            break
                        line, buf = buf[:nl], buf[nl + 1 :]
                        row = _decode_jsonl_line(line)
                        if row is not None:
                            yield row
    except Exception:
        pass
    if buf.strip():
        row = _decode_jsonl_line(buf)
        if row is not None:
            yield row


def _read_plain(path: Path) -> list[dict]:
    try:
        return _decode_jsonl_text(path.read_text(encoding="utf-8"))
    except Exception:
        return []


def _read_zst(path: Path) -> list[dict]:
    """Decompress concatenated frames. A truncated last frame is ignored."""
    try:
        import zstandard
    except Exception:
        return []
    try:
        blob = path.read_bytes()
    except Exception:
        return []
    if not blob:
        return []
    dctx = zstandard.ZstdDecompressor()
    raw = bytearray()
    try:
        with dctx.stream_reader(blob, read_across_frames=True) as reader:
            while True:
                chunk = reader.read(1 << 20)
                if not chunk:
                    break
                raw.extend(chunk)
    except Exception:
        # Incomplete trailing frame after a crash: keep whatever decoded cleanly.
        pass
    try:
        text = raw.decode("utf-8")
    except Exception:
        text = raw.decode("utf-8", errors="ignore")
    if text and not text.endswith("\n"):
        text = text.rsplit("\n", 1)[0]
        if text:
            text += "\n"
    return _decode_jsonl_text(text)


def load_path(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    if path.name.endswith(".jsonl.zst"):
        return _read_zst(path)
    return _read_plain(path)


def iter_path_records(path: str | Path):
    """Yield records from one sidecar file without loading the whole file."""
    path = Path(path)
    if not path.is_file():
        return
    if path.name.endswith(".jsonl.zst"):
        yield from _iter_zst_records(path)
        return
    yield from _iter_plain_records(path)


def load_day_records(directory: str | Path, day: str) -> list[dict]:
    rows: list[dict] = []
    for path in list_day_files(directory, day):
        rows.extend(load_path(path))
    return rows


def iter_day_records(directory: str | Path, day: str):
    """Yield a day's records file by file, line by line."""
    for path in list_day_files(directory, day):
        yield from iter_path_records(path)


def load_sidecar(path: str | Path) -> list[dict]:
    """Load a sidecar given either the legacy ``<day>.jsonl`` path or a directory file.

    If ``path`` is ``.../2026-12-28.jsonl``, also reads compressed siblings.
    """
    path = Path(path)
    name = path.name
    m = _PART_RE.match(name) or re.match(r"^(?P<day>\d{4}-\d{2}-\d{2})\.jsonl$", name)
    if m and path.parent.is_dir():
        day = m.group("day") if "day" in m.groupdict() else name[:10]
        files = list_day_files(path.parent, day)
        if files:
            rows: list[dict] = []
            for item in files:
                rows.extend(load_path(item))
            return rows
    return load_path(path)


def iter_sidecar(path: str | Path):
    """Stream a sidecar given the legacy ``<day>.jsonl`` path or a directory file."""
    path = Path(path)
    name = path.name
    m = _PART_RE.match(name) or re.match(r"^(?P<day>\d{4}-\d{2}-\d{2})\.jsonl$", name)
    if m and path.parent.is_dir():
        day = m.group("day") if "day" in m.groupdict() else name[:10]
        files = list_day_files(path.parent, day)
        if files:
            for item in files:
                yield from iter_path_records(item)
            return
    yield from iter_path_records(path)


def day_fingerprint(directory: str | Path, day: str) -> str:
    parts = []
    for path in list_day_files(directory, day):
        try:
            st = path.stat()
        except OSError:
            continue
        parts.append(f"{path.name}:{st.st_size}:{int(st.st_mtime)}")
    return "|".join(parts)


def _encode_lines(records: list[dict]) -> bytes:
    lines = [json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in records]
    if not lines:
        return b""
    return ("\n".join(lines) + "\n").encode("utf-8")


def _compress(payload: bytes) -> bytes:
    import zstandard

    return zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(payload)


def _write_target(directory: Path, day: str) -> Path:
    day = _day_of(day)
    if zstd_available():
        primary = directory / f"{day}.jsonl.zst"
        parts = [
            p for p in list_day_files(directory, day)
            if p.name.endswith(".jsonl.zst")
        ]
        current = parts[-1] if parts else primary
        if current.is_file() and current.stat().st_size >= MAX_FILE_BYTES:
            n = 1
            if ".part" in current.name:
                m = _PART_RE.match(current.name)
                n = int(m.group("n") or 0) + 1 if m else 1
            elif current.name == f"{day}.jsonl.zst":
                n = 1
            return directory / f"{day}.part{n:03d}.jsonl.zst"
        return current
    # Fallback sidecar is separate so a pre-existing ``<day>.jsonl`` is never appended.
    primary = directory / f"{day}.live.jsonl"
    parts = [p for p in list_day_files(directory, day) if _LIVE_RE.match(p.name)]
    current = parts[-1] if parts else primary
    if current.is_file() and current.stat().st_size >= MAX_FILE_BYTES:
        n = 1
        live = _LIVE_RE.match(current.name)
        if live and live.group("n"):
            n = int(live.group("n")) + 1
        return directory / f"{day}.live.part{n:03d}.jsonl"
    return current


def append_day_records(directory: str | Path, day: str, records: list[dict]) -> int:
    """Append records. New writes go to zstd when available. Never truncates."""
    if not records:
        return 0
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    payload = _encode_lines(records)
    if not payload:
        return 0
    with _LOCK:
        path = _write_target(folder, day)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.name.endswith(".jsonl.zst"):
            blob = _compress(payload)
            with path.open("ab") as fh:
                fh.write(blob)
                fh.flush()
                os.fsync(fh.fileno())
        else:
            # Plain fallback only. Refuse to open the legacy day file for write.
            if path.name == f"{_day_of(day)}.jsonl":
                raise RuntimeError("legacy jsonl is read-only")
            with path.open("a", encoding="utf-8") as fh:
                fh.write(payload.decode("utf-8"))
                fh.flush()
                os.fsync(fh.fileno())
    return len(records)


def write_day_records(directory: str | Path, day: str, records: list[dict]) -> int:
    """Rewrite today's compressed sidecar. Leaves a legacy ``.jsonl`` untouched."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    day = _day_of(day)
    payload = _encode_lines(records)
    with _LOCK:
        if zstd_available():
            # Remove previous compressed parts so a rewrite cannot leave stale shards.
            for old in list_day_files(folder, day):
                if old.name.endswith(".jsonl.zst"):
                    old.unlink()
            if not payload:
                return 0
            path = folder / f"{day}.jsonl.zst"
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_bytes(_compress(payload))
            os.replace(tmp, path)
            # Rotate immediately if a single rewrite already exceeds the cap.
            if path.stat().st_size > MAX_FILE_BYTES:
                _split_oversized(folder, day, records)
        else:
            # Rewrite only the live fallback. Legacy ``<day>.jsonl`` stays intact.
            for old in list_day_files(folder, day):
                if _LIVE_RE.match(old.name):
                    old.unlink()
            if not payload:
                return 0
            path = folder / f"{day}.live.jsonl"
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_bytes(payload)
            os.replace(tmp, path)
    return len(records)


def _split_oversized(folder: Path, day: str, records: list[dict]) -> None:
    """If a rewritten zstd file exceeds 100 MB, shard by row groups."""
    primary = folder / f"{day}.jsonl.zst"
    if primary.is_file():
        primary.unlink()
    chunk: list[dict] = []
    part = 0
    written = 0
    for rec in records:
        chunk.append(rec)
        blob = _compress(_encode_lines(chunk))
        if len(blob) >= MAX_FILE_BYTES and len(chunk) > 1:
            keep = chunk[:-1]
            name = f"{day}.jsonl.zst" if part == 0 else f"{day}.part{part:03d}.jsonl.zst"
            (folder / name).write_bytes(_compress(_encode_lines(keep)))
            part += 1
            chunk = [chunk[-1]]
            written += len(keep)
    if chunk:
        name = f"{day}.jsonl.zst" if part == 0 else f"{day}.part{part:03d}.jsonl.zst"
        (folder / name).write_bytes(_compress(_encode_lines(chunk)))
        written += len(chunk)
    _ = written


def quote_unchanged(prev: dict | None, cur: dict) -> bool:
    """True when bid/ask/size did not change. Timestamps alone do not keep a copy."""
    if not prev:
        return False
    keys = ("symbol", "bid", "ask", "bid_size", "ask_size")
    return all(prev.get(k) == cur.get(k) for k in keys)


def dedupe_consecutive_quotes(events: list[dict]) -> list[dict]:
    out: list[dict] = []
    last_by_symbol: dict[str, dict] = {}
    for ev in events:
        symbol = str(ev.get("symbol") or "")
        if quote_unchanged(last_by_symbol.get(symbol), ev):
            continue
        out.append(ev)
        last_by_symbol[symbol] = ev
    return out
