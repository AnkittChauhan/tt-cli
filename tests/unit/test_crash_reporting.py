# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Unexpected failures and Ctrl-C become cards, never raw tracebacks.

CliRunner never reaches main(), so these test the renderers as units and the real
entry point through a subprocess.
"""

from __future__ import annotations

import secrets
import subprocess
import sys

import pytest

from tenstorrent.cli import _argv_verbose, _report_unexpected, _resume_command, app, main
from tenstorrent.config.paths import get_paths


def test_pretty_exceptions_are_disabled():
    """Typer's pretty traceback renders local variables — which here can include
    environment values and tokens. A traceback is not an error message."""
    assert app.pretty_exceptions_enable is False


def test_resume_command_reconstructs_the_invocation(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tt", "update", "--offline"])
    assert _resume_command() == "tt update --offline"
    # -v is dropped: it is about output, not about what to resume.
    monkeypatch.setattr(sys, "argv", ["tt", "update", "-v"])
    assert _resume_command() == "tt update"
    monkeypatch.setattr(sys, "argv", ["tt"])
    assert _resume_command() == "tt"


def test_argv_verbose_reads_the_flag_without_an_app_context(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tt", "update"])
    assert _argv_verbose() is False
    monkeypatch.setattr(sys, "argv", ["tt", "update", "-v"])
    assert _argv_verbose() is True
    monkeypatch.setattr(sys, "argv", ["tt", "--verbose", "update"])
    assert _argv_verbose() is True


def test_unexpected_error_renders_a_card_and_keeps_the_traceback_off_screen(
    monkeypatch, capsys
):
    monkeypatch.setattr(sys, "argv", ["tt", "device", "status"])
    try:
        raise ValueError("a wild exception")
    except ValueError as exc:
        _report_unexpected(exc)
    err = capsys.readouterr().err
    assert "tt hit an unexpected error" in err
    assert "ValueError" in err
    assert "a wild exception" in err
    # The consequence is stated, and the next actions are offered.
    assert "stopped here" in err
    assert "tt report issue" in err
    # But the traceback itself stays out of the terminal.
    assert "Traceback (most recent call last)" not in err


def test_verbose_brings_the_traceback_back(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["tt", "device", "status", "-v"])
    try:
        raise ValueError("a wild exception")
    except ValueError as exc:
        _report_unexpected(exc)
    assert "Traceback (most recent call last)" in capsys.readouterr().err


def test_the_traceback_is_written_to_a_log_the_card_points_at(monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "200")  # Keep the temporary log path on one line.
    monkeypatch.setattr(sys, "argv", ["tt", "device", "status"])
    try:
        raise ValueError("a wild exception")
    except ValueError as exc:
        _report_unexpected(exc)
    [log] = get_paths().logs_dir.glob("*-crash.log")
    assert log.name in capsys.readouterr().err
    assert log.stat().st_mode & 0o777 == 0o600
    assert log.parent.stat().st_mode & 0o777 == 0o700
    text = log.read_text()
    assert "Traceback (most recent call last)" in text
    assert "a wild exception" in text


def test_a_crash_in_the_real_entry_point_prints_a_card_not_a_traceback(tmp_path):
    """End to end through main(), which CliRunner never reaches."""
    program = (
        "import sys;"
        "import tenstorrent.cli as c;"
        "c.app = None;"  # any attribute error inside main()'s try block
        "c.main()"
    )
    result = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
    )
    combined = result.stdout + result.stderr
    assert result.returncode == 1
    assert "tt hit an unexpected error" in combined
    assert "Traceback (most recent call last)" not in combined


def test_a_deliberate_exit_code_survives_the_crash_handler(tmp_path):
    """Regression: `raise typer.Exit(ExitCode.TOOL_FAILED)` is how a command
    reports a partial failure. typer.Exit subclasses RuntimeError, so main()'s
    `except Exception` caught it and reported a crash with exit 1 — silently
    breaking the documented exit-code contract.

    CliRunner handles Exit itself, so this can only be seen through main().
    """
    program = (
        "import sys, typer;"
        "import tenstorrent.cli as c;"
        "c.app = lambda **kw: (_ for _ in ()).throw(typer.Exit(5));"
        "c.main()"
    )
    result = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
    )
    assert result.returncode == 5, result.stdout + result.stderr
    # And it is not misreported as a crash.
    assert "unexpected error" not in (result.stdout + result.stderr)


def test_exit_zero_still_means_success(tmp_path):
    program = (
        "import typer;"
        "import tenstorrent.cli as c;"
        "c.app = lambda **kw: (_ for _ in ()).throw(typer.Exit(0));"
        "c.main()"
    )
    result = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
    )
    assert result.returncode == 0


def test_unexpected_error_redacts_sensitive_argv(monkeypatch, capsys):
    secret = "hf_wildSecretToken1234567890abcdef12"
    monkeypatch.setattr(sys, "argv", ["tt", "serve", "--token", secret])
    try:
        raise ValueError("a wild exception")
    except ValueError as exc:
        _report_unexpected(exc)

    err = capsys.readouterr().err
    assert secret not in err
    assert "<redacted>" in err

    [log] = get_paths().logs_dir.glob("*-crash.log")
    text = log.read_text()
    assert secret not in text
    assert "$ tt serve --token '<redacted>'" in text


def test_resume_command_redacts_secrets(monkeypatch):
    secret = "hf_resumeSecret1234567890abcdef12"
    monkeypatch.setattr(sys, "argv", ["tt", "serve", "--token", secret])
    assert _resume_command() == "tt serve --token <redacted>"


@pytest.mark.parametrize("verbose", [False, True])
def test_crash_redacts_card_command_traceback_and_log_together(monkeypatch, capsys, verbose):
    # Opaque values are identifiable only by the flag, exception or environment.
    monkeypatch.setenv("COLUMNS", "200")
    token, key, jwt = (secrets.token_hex(16) for _ in range(3))
    monkeypatch.setenv("JWT_SECRET", jwt)
    argv = ["tt", "serve", "--token", token, "--tag", token, "--model", key]
    if verbose:
        argv.append("-v")
    monkeypatch.setattr(sys, "argv", argv)
    try:
        raise RuntimeError(f"failed near {token} and {jwt}, api_key={key}")
    except RuntimeError as exc:
        _report_unexpected(exc)

    screen = capsys.readouterr().err
    [log] = get_paths().logs_dir.glob("*-crash.log")
    saved = log.read_text()
    for text in (screen, saved):
        assert "failed near <redacted> and <redacted>, api_key=<redacted>" in text
        assert all(value not in text for value in (token, key, jwt))
    assert "tt serve --token <redacted> --tag <redacted> --model <redacted> -v" in screen
    assert "-v -v" not in screen
    assert "$ tt serve --token '<redacted>' --tag '<redacted>' --model '<redacted>'" in saved
    assert ("Traceback (most recent call last)" in screen) == verbose
    assert "Traceback (most recent call last)" in saved


def test_log_failure_preserves_the_redacted_card(monkeypatch, capsys):
    def unavailable(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("tenstorrent.tools.runlog.open_run_log", unavailable)
    monkeypatch.setattr(sys, "argv", ["tt", "serve"])
    token = "hf_" + secrets.token_hex(16)
    _report_unexpected(RuntimeError(f"failed near {token}"))

    screen = capsys.readouterr().err
    assert "failed near <redacted>" in screen
    assert token not in screen
    assert "tt serve -v" in screen
    assert "crash.log" not in screen


def test_resume_command_preserves_flag_matching_env_credential(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "token")
    monkeypatch.setattr(sys, "argv", ["tt", "login", "--token", "token"])
    assert _resume_command() == "tt login --token <redacted>"


def test_interrupt_card_scrubs_environment_and_repeated_values(monkeypatch, capsys):
    def interrupt(**kwargs):
        raise KeyboardInterrupt

    jwt, token = secrets.token_hex(16), secrets.token_hex(16)
    monkeypatch.setenv("JWT_SECRET", jwt)
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr("tenstorrent.cli.app", interrupt)
    monkeypatch.setattr(sys, "argv", ["tt", "serve", "--token", token, "--tag", token, "--note", jwt])
    with pytest.raises(SystemExit) as caught:
        main()

    assert caught.value.code == 130
    screen = capsys.readouterr().err
    assert "tt serve --token <redacted> --tag <redacted> --note <redacted>" in screen
    assert jwt not in screen and token not in screen


@pytest.mark.parametrize("method", ["from_env", "final"])
def test_failed_redaction_omits_raw_crash_and_resume_data(monkeypatch, capsys, method):
    def broken(*args):
        raise RuntimeError("redaction failed")

    monkeypatch.setattr(f"tenstorrent.redaction.Redactor.{method}", broken)
    token = secrets.token_hex(16)
    monkeypatch.setattr(sys, "argv", ["tt", "serve", "--token", token, "-v"])
    _report_unexpected(RuntimeError(f"failed near {token}"))

    screen = capsys.readouterr().err
    assert token not in screen
    assert "tt serve" not in screen
    assert "tt report issue" in screen
    assert "<unavailable: redaction failed>" in screen
    assert not list(get_paths().logs_dir.glob("*-crash.log"))
    assert _resume_command() == "<unavailable: redaction failed>"
