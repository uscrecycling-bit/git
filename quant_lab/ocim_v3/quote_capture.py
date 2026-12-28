"""Encrypted, append-only journal for raw option quote WebSocket events.

The journal is a short-lived Actions artifact input to the authorized private
archive. Each frame is independently compressed and encrypted so a process
restart can resume without rewriting earlier quote events.
"""
from __future__ import annotations

import gzip
import json
import os
import struct
import hashlib
import threading
from pathlib import Path
from typing import Callable

MAX_FRAME = 64 * 1024 * 1024


def _ns(value) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value == value else None
    try:
        import pandas as pd

        stamp = pd.Timestamp(value)
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize("UTC")
        return int(stamp.as_unit("ns").value)
    except Exception:
        return None


def raw_quote_event(message: dict, received_at_ns: int, occurrence: int) -> dict:
    """Keep all provider fields and add an auditable normalized L1 envelope."""
    symbol = str(message.get("S") or "")
    event_ns = _ns(message.get("t"))
    bid, ask = message.get("bp"), message.get("ap")
    bid_size, ask_size = message.get("bs"), message.get("as")
    reason = []
    missing_fields = []
    if not symbol:
        reason.append("symbol_missing")
    if event_ns is None:
        reason.append("event_timestamp_missing_or_invalid")
    if bid is None:
        reason.append("bid_missing")
    if ask is None:
        reason.append("ask_missing")
    if bid_size is None:
        missing_fields.append("bid_size_missing")
    if ask_size is None:
        missing_fields.append("ask_size_missing")
    if message.get("q", message.get("sequence")) is None:
        missing_fields.append("sequence_unavailable")
    if bid is not None and ask is not None:
        try:
            if float(bid) <= 0 or float(ask) <= 0:
                reason.append("nonpositive_quote")
            elif float(bid) > float(ask):
                reason.append("crossed")
            elif float(bid) == float(ask):
                reason.append("locked")
        except (TypeError, ValueError):
            reason.append("invalid_quote_value")
    identity = "|".join((symbol, str(event_ns), str(received_at_ns), str(occurrence)))
    return {
        "schema_version": "sqrc-option-raw-quote-v1",
        "event_id": hashlib.sha256(identity.encode()).hexdigest(),
        "source": "alpaca_opra_websocket",
        "feed": "opra",
        "quote_scope": "provider_level1",
        "symbol": symbol or None,
        "sequence": message.get("q", message.get("sequence")),
        "event_ts_ns": event_ns,
        "receive_ts_ns": int(received_at_ns),
        "bid_exchange": message.get("bx"),
        "bid_price": bid,
        "bid_size": bid_size,
        "ask_exchange": message.get("ax"),
        "ask_price": ask,
        "ask_size": ask_size,
        "conditions": message.get("c"),
        "validity": "INVALID" if reason else "VALID",
        "missing_reason": reason,
        "missing_fields": missing_fields,
        "raw": dict(message),
    }


def iter_frames(data: bytes, unseal: Callable[[bytes], bytes], *, tolerate_trailing: bool = False) -> tuple[list[dict], int]:
    """Decode complete frames; return the byte offset after the last good frame."""
    rows: list[dict] = []
    offset = 0
    while offset < len(data):
        frame_start = offset
        if len(data) - offset < 4:
            if tolerate_trailing:
                return rows, frame_start
            raise ValueError("truncated quote-journal frame header")
        size = struct.unpack(">I", data[offset : offset + 4])[0]
        offset += 4
        if size <= 0 or size > MAX_FRAME:
            raise ValueError("invalid quote-journal frame length")
        if len(data) - offset < size:
            if tolerate_trailing:
                return rows, frame_start
            raise ValueError("truncated quote-journal frame")
        plain = gzip.decompress(unseal(data[offset : offset + size]))
        decoded = json.loads(plain.decode("utf-8"))
        if not isinstance(decoded, list) or any(not isinstance(row, dict) for row in decoded):
            raise ValueError("quote-journal frame must contain a list of objects")
        rows.extend(decoded)
        offset += size
    return rows, offset


class EncryptedQuoteJournal:
    """Append-only framed quote journal, with recoverable partial final writes."""

    def __init__(self, path: str | Path, seal: Callable[[bytes], bytes], unseal: Callable[[bytes], bytes], batch_size: int = 128):
        self.path = Path(path)
        self.seal, self.unseal = seal, unseal
        self.batch_size = max(1, int(batch_size))
        self.pending: list[dict] = []
        self.lock = threading.RLock()
        self.flush_lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._repair_incomplete_tail()

    def _repair_incomplete_tail(self) -> None:
        if not self.path.exists():
            return
        data = self.path.read_bytes()
        _rows, valid_end = iter_frames(data, self.unseal, tolerate_trailing=True)
        if valid_end != len(data):
            with self.path.open("r+b") as stream:
                stream.truncate(valid_end)
                stream.flush()
                os.fsync(stream.fileno())

    def append(self, event: dict) -> None:
        # Keep the WebSocket reader path memory-only; the recorder's journal
        # flusher performs compression/encryption/fsync off the receive thread.
        with self.lock:
            self.pending.append(dict(event))

    def flush(self) -> int:
        with self.flush_lock:
            with self.lock:
                if not self.pending:
                    return 0
                batch, self.pending = self.pending, []
            frames: list[tuple[bytes, int]] = []
            offset = 0
            persisted = 0
            try:
                while offset < len(batch):
                    width = min(self.batch_size, len(batch) - offset)
                    while True:
                        chunk = batch[offset : offset + width]
                        payload = json.dumps(chunk, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
                        encrypted = self.seal(gzip.compress(payload, compresslevel=6, mtime=0))
                        if encrypted and len(encrypted) <= MAX_FRAME:
                            frames.append((struct.pack(">I", len(encrypted)) + encrypted, offset + width))
                            offset += width
                            break
                        if width <= 1:
                            raise ValueError("encrypted quote-journal frame is empty or too large")
                        width = max(1, width // 2)
                self._repair_incomplete_tail()
                with self.path.open("ab") as stream:
                    for frame, end_offset in frames:
                        written = stream.write(frame)
                        if written != len(frame):
                            raise OSError("short quote-journal frame write")
                        stream.flush()
                        os.fsync(stream.fileno())
                        persisted = end_offset
                return len(batch)
            except Exception:
                # A failed append may leave only the final frame truncated. Repair it
                # before requeueing; replay of a fully written frame is safe and its
                # stable event_id lets the private archive deduplicate downstream.
                try:
                    self._repair_incomplete_tail()
                except Exception:
                    pass
                with self.lock:
                    self.pending = batch[persisted:] + self.pending
                raise

    def read_all(self) -> list[dict]:
        self.flush()
        if not self.path.exists():
            return []
        rows, _ = iter_frames(self.path.read_bytes(), self.unseal)
        return rows
