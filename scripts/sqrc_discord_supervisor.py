"""Small OS-supervised launcher for the read-only Discord query bot."""
from __future__ import annotations

import argparse
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("SQRC_DISCORD_BOT_TOKEN", "SQRC_DISCORD_USER_IDS", "SQRC_DISCORD_CHANNEL_IDS")
OPTIONAL = ("SQRC_DISCORD_MESSAGE_CONTENT_ENABLED", "SQRC_DISCORD_REPORT_CHANNEL_ID", "SQRC_DISCORD_PUBLIC_REPLIES")
ALLOWED = frozenset(REQUIRED + OPTIONAL)


def configure_logger(log_file: Path | None = None, *, max_bytes: int = 5 * 1024 * 1024,
                    backup_count: int = 2) -> logging.Logger:
    """Stream service output and rotate an optional persistent log while running."""
    logger = logging.getLogger("sqrc_discord_supervisor")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s %(message)s")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        disk = RotatingFileHandler(log_file, maxBytes=max_bytes, backupCount=backup_count,
                                   encoding="utf-8", delay=False)
        disk.setFormatter(formatter)
        logger.addHandler(disk)
    return logger


def _relay_child_output(stream, logger: logging.Logger) -> None:
    """Drain child output continuously and route it through the bounded logger."""
    if stream is None:
        return
    try:
        for line in iter(stream.readline, ""):
            logger.info("sqrc_discord_child %s", line.rstrip())
    finally:
        stream.close()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def _read_env_file(path: Path) -> dict[str, str]:
    """Read a strict KEY=value file containing only the three Discord settings.

    Values are never included in errors or logs. No shell expansion, command
    execution, quoting, or interpolation is supported.
    """
    try:
        mode = path.stat().st_mode
    except OSError as exc:
        raise ValueError(f"cannot_read_environment_file:{path}") from exc
    if os.name != "nt" and mode & 0o077:
        raise ValueError(f"environment_file_permissions_too_open:{path}")
    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"invalid_environment_file:{path}") from exc
    for line_number, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"invalid_environment_line:{line_number}")
        name, value = line.split("=", 1)
        name = name.strip()
        if name not in ALLOWED:
            raise ValueError(f"unsupported_environment_name:{name}")
        if name in values:
            raise ValueError(f"duplicate_environment_name:{name}")
        value = value.strip()
        if not value or "\n" in value or "\r" in value:
            raise ValueError(f"empty_environment_value:{name}")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            raise ValueError(f"quoted_values_not_supported:{name}")
        if name == "SQRC_DISCORD_PUBLIC_REPLIES" and value.lower() not in {"true", "false", "1", "0", "yes", "no"}:
            raise ValueError("invalid_environment_value:SQRC_DISCORD_PUBLIC_REPLIES")
        if name == "SQRC_DISCORD_MESSAGE_CONTENT_ENABLED" and value.lower() not in {"true", "false", "1", "0", "yes", "no"}:
            raise ValueError("invalid_environment_value:SQRC_DISCORD_MESSAGE_CONTENT_ENABLED")
        if name == "SQRC_DISCORD_REPORT_CHANNEL_ID" and not value.isdigit():
            raise ValueError("invalid_environment_value:SQRC_DISCORD_REPORT_CHANNEL_ID")
        values[name] = value
    missing = [name for name in REQUIRED if not values.get(name)]
    if missing:
        raise ValueError("missing_required_environment_names:" + ",".join(missing))
    return values


def _clean_environment(health_path: Path, source: dict[str, str] | None = None) -> dict[str, str]:
    env = (os.environ if source is None else source).copy()
    for name in tuple(env):
        if name.startswith("APCA_") or name.startswith("SQRC_ALPACA_"):
            env.pop(name, None)
    env["SQRC_BOT_HEALTH_FILE"] = str(health_path)
    env.pop("SQRC_BOT_AUDIT_FILE", None)
    return env


def _read_status(root: Path) -> int:
    base = root / ".sqrc_bot_runtime"
    result = {}
    for name, filename in (("supervisor", "discord-supervisor.json"), ("gateway", "discord-gateway.json")):
        path = base / filename
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            row = {"state": "missing", "updated_at": None}
        result[name] = row
    print(json.dumps(result, ensure_ascii=False, indent=2))
    stamp = result["supervisor"].get("updated_at")
    gateway_stamp = result["gateway"].get("updated_at")
    if (result["supervisor"].get("state") != "running"
            or result["gateway"].get("state") != "connected" or not stamp or not gateway_stamp):
        return 1
    try:
        now = datetime.now(timezone.utc)
        age = (now - datetime.fromisoformat(stamp)).total_seconds()
        gateway_age = (now - datetime.fromisoformat(gateway_stamp)).total_seconds()
    except (TypeError, ValueError):
        return 1
    return 0 if 0 <= age <= 45 and 0 <= gateway_age <= 45 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the read-only SQRC Discord bot with process restart and health status.")
    parser.add_argument("action", nargs="?", choices=("run", "status"), default="run")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--env-file", type=Path, help="strict local KEY=value file; never printed")
    parser.add_argument("--restart-delay", type=int, default=10)
    parser.add_argument("--log-file", type=Path, help="optional rotating service log")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    runtime = root / ".sqrc_bot_runtime"
    supervisor_path = runtime / "discord-supervisor.json"
    gateway_path = runtime / "discord-gateway.json"
    if args.action == "status":
        return _read_status(root)
    if not 1 <= args.restart_delay <= 300:
        parser.error("--restart-delay must be between 1 and 300 seconds")
    source_env = os.environ.copy()
    if args.env_file:
        try:
            source_env.update(_read_env_file(args.env_file.resolve()))
        except ValueError as exc:
            print(f"sqrc_service_config_error={exc}", file=sys.stderr)
            return 2
    missing = [name for name in REQUIRED if not source_env.get(name, "").strip()]
    if missing:
        print("sqrc_service_config_error=missing_required_environment_names:" + ",".join(missing), file=sys.stderr)
        return 2

    stopping = threading.Event()
    def request_stop(_signum, _frame):
        stopping.set()
    signal.signal(signal.SIGINT, request_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, request_stop)

    logger = configure_logger(args.log_file)
    attempts = 0
    bot_script = root / "scripts" / "sqrc_quant_bot.py"
    child_env = _clean_environment(gateway_path, source_env)
    logger.info("sqrc_service_started=true mode=query_only")
    try:
        while not stopping.is_set():
            started = time.monotonic()
            child = subprocess.Popen(
                [sys.executable, str(bot_script), "discord", "--root", str(root)],
                cwd=root, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
            )
            relay = threading.Thread(target=_relay_child_output, args=(child.stdout, logger),
                                     name="sqrc-discord-log", daemon=True)
            relay.start()
            logger.info("sqrc_service_child_started=true restart_count=%s", attempts)
            while child.poll() is None and not stopping.wait(10):
                _write_json(supervisor_path, {"state": "running", "updated_at": _utc_now(),
                                              "restart_count": attempts, "child_pid": child.pid,
                                              "mode": "query_only"})
            if stopping.is_set() and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                break
            code = child.wait()
            relay.join(timeout=10)
            if stopping.is_set():
                break
            attempts += 1
            delay = min(300, args.restart_delay * (2 ** min(attempts - 1, 5)))
            _write_json(supervisor_path, {"state": "restarting", "updated_at": _utc_now(),
                                          "restart_count": attempts, "last_exit_code": code,
                                          "restart_in_seconds": delay, "mode": "query_only"})
            logger.info("sqrc_service_child_exited exit_code=%s restart_in_seconds=%s", code, delay)
            if time.monotonic() - started > 900:
                attempts = 0
            stopping.wait(delay)
    finally:
        _write_json(supervisor_path, {"state": "stopped", "updated_at": _utc_now(),
                                      "restart_count": attempts, "mode": "query_only"})
        logger.info("sqrc_service_stopped=true")
        for handler in list(logger.handlers):
            handler.flush()
            handler.close()
            logger.removeHandler(handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
