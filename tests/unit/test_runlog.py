# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Tests for secure run logging and log file permissions."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from tenstorrent.redaction import Redactor
from tenstorrent.tools.runlog import (
    DIR_MODE,
    FILE_MODE,
    RunLog,
    harden_logs_dir,
    open_run_log,
    open_secure_file,
)


def test_open_secure_file_sets_0700_dir_and_0600_file(tmp_path: Path):
    target = tmp_path / "logs_subdir" / "test.log"
    with open_secure_file(target, "w") as handle:
        handle.write("hello secure world\n")

    dir_stat = target.parent.stat()
    file_stat = target.stat()

    assert (dir_stat.st_mode & 0o777) == DIR_MODE, f"Expected dir mode 0700, got {oct(dir_stat.st_mode)}"
    assert (file_stat.st_mode & 0o777) == FILE_MODE, f"Expected file mode 0600, got {oct(file_stat.st_mode)}"
    assert target.read_text() == "hello secure world\n"


def test_open_secure_file_tightens_preexisting_loose_permissions(tmp_path: Path):
    loose_dir = tmp_path / "loose_dir"
    loose_dir.mkdir(mode=0o755)
    os.chmod(loose_dir, 0o755)

    loose_file = loose_dir / "loose.log"
    loose_file.write_text("old text")
    os.chmod(loose_file, 0o644)

    # Verify they were actually loose
    assert (loose_dir.stat().st_mode & 0o777) == 0o755
    assert (loose_file.stat().st_mode & 0o777) == 0o644

    with open_secure_file(loose_file, "w") as handle:
        handle.write("overwritten securely")

    assert (loose_dir.stat().st_mode & 0o777) == DIR_MODE
    assert (loose_file.stat().st_mode & 0o777) == FILE_MODE
    assert loose_file.read_text() == "overwritten securely"


def test_runlog_context_manager(tmp_path: Path):
    log_path = tmp_path / "test.log"
    with open_secure_file(log_path, "w") as handle:
        run_log = RunLog(path=log_path, _handle=handle)
        with run_log as log:
            log.write("inside context manager\n")
        # Handle should now be closed
        assert run_log._handle is None


def test_runlog_with_redactor(tmp_path: Path):
    log_path = tmp_path / "redacted.log"
    with open_secure_file(log_path, "w") as handle:
        redactor = Redactor()
        run_log = RunLog(path=log_path, _handle=handle, _redactor=redactor)
        run_log.write("Setting HF_TOKEN=hf_abcdef1234567890abcdef12 in environment\n")
        run_log.close()

    content = log_path.read_text()
    assert "hf_abcdef" not in content
    assert "<redacted>" in content


def test_open_run_log_creates_secure_permissions(tmp_path: Path):
    log_dir = tmp_path / "run_logs"
    log = open_run_log(log_dir, "my_tool", ["echo", "test"])
    assert log is not None
    try:
        log.write("some output\n")
    finally:
        log.close()

    assert (log_dir.stat().st_mode & 0o777) == DIR_MODE
    assert (log.path.stat().st_mode & 0o777) == FILE_MODE


def test_open_run_log_redacts_argv_secrets(tmp_path: Path):
    log_dir = tmp_path / "secret_logs"
    secret = "hf_secretToken1234567890abcdef12"
    log = open_run_log(
        log_dir,
        "serve",
        ["tt", "serve", "--token", secret, f"HF_AUTH={secret}"],
    )
    assert log is not None
    log.close()

    content = log.path.read_text()
    assert secret not in content
    assert "$ tt serve --token '<redacted>' 'HF_AUTH=<redacted>'" in content




def test_two_runs_in_the_same_second_each_keep_their_own_log(tmp_path: Path):
    """The name has one-second resolution, and runs do start together: a script that
    folds several inputs, or one terminal per chip. The second must not truncate the
    first."""
    log_dir = tmp_path / "logs"
    first = open_run_log(log_dir, "tt-bio", ["tt-bio", "predict", "one.yaml"])
    second = open_run_log(log_dir, "tt-bio", ["tt-bio", "predict", "two.yaml"])
    assert first is not None and second is not None

    first.write("the first run\n")
    second.write("the second run\n")
    first.close()
    second.close()

    assert first.path != second.path
    assert "the first run" in first.path.read_text()
    assert "the second run" in second.path.read_text()


def test_a_run_log_is_still_opened_when_every_name_of_the_second_is_taken(
    tmp_path: Path, monkeypatch
):
    """Past the names set aside for one second, a log is still opened rather than
    the run losing its output."""
    monkeypatch.setattr("tenstorrent.tools.runlog._SAME_SECOND", 2)
    log_dir = tmp_path / "logs"

    held = [open_run_log(log_dir, "tt-bio", ["tt-bio", "predict"]) for _ in range(3)]

    assert all(log is not None for log in held)
    assert len({log.path for log in held}) == 3
    assert str(os.getpid()) in held[-1].path.name
    for log in held:
        log.close()


def test_read_only_command_hardens_old_logs_without_creating_any(runner, isolated_dirs):
    from tenstorrent.cli import app

    logs = isolated_dirs / "data" / "logs"
    assert runner.invoke(app, ["config", "get", "output.pager"]).exit_code == 0
    assert not logs.exists()

    logs.mkdir(parents=True)
    logs.chmod(0o775)
    old = logs / "old.log"
    old.write_text("original")
    old.chmod(0o664)

    result = runner.invoke(app, ["config", "list"])
    assert result.exit_code == 0, result.output
    assert stat.S_IMODE(logs.stat().st_mode) == DIR_MODE
    assert stat.S_IMODE(old.stat().st_mode) == FILE_MODE
    assert old.read_text() == "original"
    assert list(logs.iterdir()) == [old]


def test_harden_logs_dir_only_opens_regular_logs_needing_repair(tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    logs.mkdir(mode=DIR_MODE)
    old = logs / "old.log"
    old.touch()
    old.chmod(0o644)
    clean = logs / "clean.log"
    clean.touch()
    clean.chmod(FILE_MODE)
    notes = logs / "notes.txt"
    notes.touch()
    notes.chmod(0o644)
    outside = tmp_path / "outside"
    outside.touch()
    outside.chmod(0o644)
    (logs / "link.log").symlink_to(outside)
    (logs / "nested.log").mkdir()
    os.mkfifo(logs / "pipe.log")

    # Even a nonblocking open of a FIFO can wake a waiting writer.
    opened = []
    real_open = os.open

    def record_open(path, *args, **kwargs):
        opened.append(Path(path).name)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", record_open)
    harden_logs_dir(logs)
    assert "pipe.log" not in opened
    assert "clean.log" not in opened
    assert stat.S_IMODE(old.stat().st_mode) == FILE_MODE
    assert stat.S_IMODE(notes.stat().st_mode) == 0o644
    assert stat.S_IMODE(outside.stat().st_mode) == 0o644


@pytest.mark.parametrize("mode", ["w", "wb", "x", "a+"])
def test_open_secure_file_refuses_symlink_and_preserves_target(tmp_path, mode):
    target = tmp_path / "outside"
    target.write_text("untouched")
    target.chmod(0o644)
    logs = tmp_path / "logs"
    logs.mkdir()
    link = logs / "serve.log"
    link.symlink_to(target)

    with pytest.raises(OSError):
        open_secure_file(link, mode)

    assert target.read_text() == "untouched"
    assert stat.S_IMODE(target.stat().st_mode) == 0o644


def test_run_log_claims_a_new_name_when_the_first_is_a_symlink(tmp_path, monkeypatch):
    monkeypatch.setattr("tenstorrent.tools.runlog.time.strftime", lambda fmt: "20261225-120000")
    target = tmp_path / "outside"
    target.write_text("untouched")
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "20261225-120000-serve.log").symlink_to(target)

    log = open_run_log(logs, "serve", ["tt", "serve"])
    assert log is not None
    with log:
        assert log.path.name == "20261225-120000-serve-2.log"
    assert target.read_text() == "untouched"


def test_symlinked_logs_directory_keeps_its_own_permissions(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    real.chmod(0o755)
    logs = tmp_path / "logs"
    logs.symlink_to(real, target_is_directory=True)
    existing = real / "old.log"
    existing.touch()
    existing.chmod(0o644)
    harden_logs_dir(logs)

    with open_secure_file(logs / "serve.log", "wb") as handle:
        handle.write(b"ready")
    assert stat.S_IMODE(real.stat().st_mode) == 0o755
    assert stat.S_IMODE(existing.stat().st_mode) == 0o644
    assert stat.S_IMODE((real / "serve.log").stat().st_mode) == FILE_MODE
    (real / "link.log").symlink_to(existing)
    with pytest.raises(OSError):
        open_secure_file(logs / "link.log")


def test_open_secure_file_preserves_append_and_exclusive_modes(tmp_path):
    path = tmp_path / "logs" / "run.log"
    with open_secure_file(path, "x") as handle:
        handle.write("first")
    with pytest.raises(FileExistsError):
        open_secure_file(path, "x+")
    with open_secure_file(path, "a+") as handle:
        handle.write(" second")
        handle.seek(0)
        assert handle.read() == "first second"
