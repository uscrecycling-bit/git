from __future__ import annotations

import os
from pathlib import Path

import pytest

from scripts.sqrc_discord_supervisor import OPTIONAL, REQUIRED, _clean_environment, _read_env_file, configure_logger


def _write_config(path: Path, *, mode: int = 0o600) -> Path:
    path.write_text(
        "SQRC_DISCORD_BOT_TOKEN=token-value-not-for-logs\n"
        "SQRC_DISCORD_USER_IDS=111,222\n"
        "SQRC_DISCORD_CHANNEL_IDS=333\n",
        encoding="utf-8",
    )
    if os.name != "nt":
        path.chmod(mode)
    return path


def test_env_file_reads_only_required_values_without_expansion(tmp_path):
    path = _write_config(tmp_path / "discord.env")
    values = _read_env_file(path)
    assert tuple(values) == REQUIRED
    assert values["SQRC_DISCORD_USER_IDS"] == "111,222"
    assert values["SQRC_DISCORD_BOT_TOKEN"] == "token-value-not-for-logs"


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("SQRC_DISCORD_BOT_TOKEN=one\nSQRC_DISCORD_BOT_TOKEN=two\n", "duplicate_environment_name"),
        ("SQRC_DISCORD_BOT_TOKEN=one\nSHELL=echo secret\n", "unsupported_environment_name"),
        ("SQRC_DISCORD_BOT_TOKEN=one\n", "missing_required_environment_names"),
        ("SQRC_DISCORD_BOT_TOKEN='quoted'\n", "quoted_values_not_supported"),
    ],
)
def test_env_file_rejects_ambiguous_or_unapproved_entries_without_echoing_values(tmp_path, content, message):
    path = tmp_path / "discord.env"
    path.write_text(content, encoding="utf-8")
    if os.name != "nt":
        path.chmod(0o600)
    with pytest.raises(ValueError, match=message) as exc:
        _read_env_file(path)
    assert "secret" not in str(exc.value)


@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode bits do not represent Windows ACLs")
def test_env_file_rejects_group_or_world_readable_permissions(tmp_path):
    path = _write_config(tmp_path / "discord.env", mode=0o644)
    with pytest.raises(ValueError, match="permissions_too_open"):
        _read_env_file(path)


def test_clean_environment_removes_broker_credentials_and_audit_path(tmp_path):
    env = {
        "APCA_API_KEY_ID": "must-not-reach-child",
        "SQRC_ALPACA_FEED": "sip",
        "SQRC_BOT_AUDIT_FILE": "/private/audit.json",
        "SQRC_DISCORD_BOT_TOKEN": "token",
        "KEEP": "yes",
    }
    clean = _clean_environment(tmp_path / "health.json", env)
    assert "APCA_API_KEY_ID" not in clean
    assert "SQRC_ALPACA_FEED" not in clean
    assert "SQRC_BOT_AUDIT_FILE" not in clean
    assert clean["SQRC_DISCORD_BOT_TOKEN"] == "token"
    assert clean["KEEP"] == "yes"

def test_deployment_templates_are_restartable_and_query_only():
    root = Path(__file__).resolve().parents[1]
    service = (root / "deploy/systemd/sqrc-discord.service").read_text(encoding="utf-8")
    windows = (root / "deploy/windows/install-sqrc-discord-task.ps1").read_text(encoding="utf-8")
    runner = (root / "deploy/windows/run-sqrc-discord-task.ps1").read_text(encoding="utf-8")
    mac = (root / "deploy/macos/com.uscrecycling.sqrc-discord.plist").read_text(encoding="utf-8")
    assert "Restart=always" in service and "ProtectSystem=strict" in service
    assert "--env-file" in runner and "supervisor.log" in runner
    assert "-AtStartup" in windows and "-RestartCount 999" in windows
    assert "SQRC_DISCORD_BOT_TOKEN" in windows and "Write-Output $token" not in windows
    assert '"SQRC_DISCORD_MESSAGE_CONTENT_ENABLED=$messageContent"' in windows
    assert '"SQRC_DISCORD_REPORT_CHANNEL_ID=$archiveChannelId"' in windows
    assert "^(?!0+$)[0-9]{1,20}$" in windows
    assert "<key>KeepAlive</key>" in mac and "<key>RunAtLoad</key>" in mac
    assert "CHANGE_ME" in mac  # template requires explicit host paths


def test_macos_launch_agent_is_valid_plist():
    import plistlib

    root = Path(__file__).resolve().parents[1]
    with (root / "deploy/macos/com.uscrecycling.sqrc-discord.plist").open("rb") as stream:
        config = plistlib.load(stream)
    assert config["KeepAlive"] is True
    assert config["RunAtLoad"] is True
    assert "--env-file" in config["ProgramArguments"]



def test_optional_chat_and_report_settings_are_explicit_and_validated(tmp_path):
    path = _write_config(tmp_path / "discord.env")
    with path.open("a", encoding="utf-8") as stream:
        stream.write("SQRC_DISCORD_MESSAGE_CONTENT_ENABLED=true\n")
        stream.write("SQRC_DISCORD_REPORT_CHANNEL_ID=444\n")
        stream.write("SQRC_DISCORD_PUBLIC_REPLIES=true\n")
    values = _read_env_file(path)
    assert set(values).issuperset(REQUIRED)
    assert set(values).intersection(OPTIONAL) == set(OPTIONAL)
    assert values["SQRC_DISCORD_MESSAGE_CONTENT_ENABLED"] == "true"


def test_windows_installer_secures_directory_and_empty_file_before_secret_write():
    root = Path(__file__).resolve().parents[1]
    source = (root / "deploy/windows/install-sqrc-discord-task.ps1").read_text(encoding="utf-8")
    assert source.index("Set-SqrcRestrictedAcl $Directory $true") < source.index("Read-Host \"Discord bot token")
    assert source.index("Set-SqrcRestrictedAcl $EnvFile $false") < source.index("[IO.File]::WriteAllLines($EnvFile")
    assert "Refusing to overwrite an existing credential file" in source
    assert "ReparsePoint" in source


def test_service_runner_uses_rotating_logger_instead_of_shell_append():
    root = Path(__file__).resolve().parents[1]
    runner = (root / "deploy/windows/run-sqrc-discord-task.ps1").read_text(encoding="utf-8")
    assert "--log-file $LogFile" in runner
    assert "*>>" not in runner


def test_logger_rotates_while_writing(tmp_path):
    path = tmp_path / "runtime" / "supervisor.log"
    logger = configure_logger(path, max_bytes=180, backup_count=2)
    for index in range(20):
        logger.info("line=%s payload=%s", index, "x" * 60)
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)
    files = [item for item in path.parent.iterdir() if item.name.startswith("supervisor.log")]
    assert len(files) <= 3
    assert sum(item.stat().st_size for item in files) <= 3 * 180 + 256


def test_docs_define_single_gateway_owner_and_optional_chat_archive_flags():
    root = Path(__file__).resolve().parents[1]
    docs = (root / "docs/sqrc-ai-quant-bot-v1.md").read_text(encoding="utf-8")
    assert "Only one process may use a given Discord bot token at a time" in docs
    assert "SQRC_DISCORD_MESSAGE_CONTENT_ENABLED=true" in docs
    assert "SQRC_DISCORD_REPORT_CHANNEL_ID" in docs
