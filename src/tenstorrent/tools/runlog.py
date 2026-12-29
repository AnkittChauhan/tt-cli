# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Per-run log files for streamed subprocesses.

Raw tool output is evidence, not UI: we keep all of it on disk and show the user a
sentence we wrote. When something fails, the error carries the path — which is what
finally makes `emit_error`'s "Full output: …" line do something.

The first line of every log is the command itself. `Runner` has always promised
"re-run with --verbose for the full command line"; recording it unconditionally is
better than making the user reproduce the failure to find out what ran.
"""

from __future__ import annotations

import errno
import os
import shlex
import stat
import time
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

# Keep the log directory bounded: a long-lived install box would otherwise
# accumulate one file per streamed command forever.
KEEP_LOGS = 20

# Enforce secure POSIX permissions: logs directory is accessible only by the owner (0700),
# and log files are readable/writable only by the owner (0600).
DIR_MODE = 0o700
FILE_MODE = 0o600


def _slug(text: str) -> str:
    safe = [c if (c.isalnum() or c in "-_.") else "-" for c in text]
    return "".join(safe).strip("-") or "run"


@contextmanager
def _log_directory(path: Path, mode: int) -> Iterator[int | None]:
    """Pin a real logs directory for relative opens. Never chmod a symlink target."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as err:
        # A symlinked logs directory is supported for writes, but never migrated.
        if err.errno not in (errno.ELOOP, errno.ENOTDIR):
            raise
        yield None
        return
    try:
        info = os.fstat(fd)
        if info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) != mode:
            os.fchmod(fd, mode)
        yield fd
    finally:
        os.close(fd)


def harden_logs_dir(log_dir: Path) -> None:
    """Best-effort migration of existing logs, even on a read-only command."""
    uid = os.getuid()

    def needs_repair(info: os.stat_result) -> bool:
        return (
            stat.S_ISREG(info.st_mode)
            and info.st_uid == uid
            and stat.S_IMODE(info.st_mode) != FILE_MODE
        )

    with suppress(OSError), _log_directory(log_dir, DIR_MODE) as directory:
        if directory is None:
            return
        for name in os.listdir(directory):
            if not name.endswith(".log"):
                continue
            with suppress(OSError):
                # Skip FIFOs before opening. Check the opened file again in case it changed.
                if not needs_repair(os.stat(name, dir_fd=directory, follow_symlinks=False)):
                    continue
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
                try:
                    if needs_repair(os.fstat(fd)):
                        os.fchmod(fd, FILE_MODE)
                finally:
                    os.close(fd)


def open_secure_file(
    path: Path,
    mode: str = "w",
    *,
    encoding: str = "utf-8",
    errors: str = "replace",
    buffering: int = -1,
    dir_mode: int = DIR_MODE,
    file_mode: int = FILE_MODE,
) -> Any:
    """Use Python's mode handling and refuse symlinks at the log filename."""

    def opener(name: str, flags: int) -> int:
        if not flags & os.O_CREAT:
            raise ValueError("a log must be opened for writing, appending or creation")
        path.parent.mkdir(parents=True, exist_ok=True, mode=dir_mode)
        with _log_directory(path.parent, dir_mode) as directory:
            leaf = path.name if directory is not None else name
            fd = os.open(leaf, flags | os.O_NOFOLLOW, file_mode, dir_fd=directory)
            try:
                os.fchmod(fd, file_mode)
            except BaseException:
                os.close(fd)
                raise
            return fd

    if "b" in mode:
        return open(path, mode, buffering=buffering, opener=opener)
    return open(path, mode, buffering=buffering, encoding=encoding, errors=errors, opener=opener)


@dataclass
class RunLog:
    """An open log file. Never raises: losing a log must not fail the command."""

    path: Path
    _handle: Any = None
    _redactor: Any = None

    def write(self, text: str) -> None:
        if self._handle is None:
            return
        try:
            if self._redactor is not None:
                text = self._redactor.text(text)
            self._handle.write(text)
        except Exception:
            self._handle = None

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass

    def __enter__(self) -> "RunLog":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def prune(log_dir: Path, keep: int = KEEP_LOGS) -> None:
    """Drop the oldest logs, newest-first, so the directory can't grow forever."""
    try:
        logs = sorted(log_dir.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        for stale in logs[keep:]:
            stale.unlink(missing_ok=True)
    except Exception:
        pass


# How many runs of one tool in the same second get a name of their own. The name has
# one-second resolution and runs do start together -- a script that folds several
# inputs, one terminal per chip -- and the second must not truncate the first. Well
# past `KEEP_LOGS`, so the process id below is a last resort that practice does not
# reach.
_SAME_SECOND = 64


def _claim(log_dir: Path, stamp: str, slug: str) -> tuple[Path, Any]:
    """A log file nobody else is writing to, and the handle for it."""
    for nth in range(1, _SAME_SECOND + 1):
        path = log_dir / f"{stamp}-{slug}{'' if nth == 1 else f'-{nth}'}.log"
        try:
            return path, open_secure_file(path, "x", encoding="utf-8", errors="replace")
        except FileExistsError:
            continue
    path = log_dir / f"{stamp}-{slug}-{os.getpid()}.log"
    return path, open_secure_file(path, "w", encoding="utf-8", errors="replace")


def open_run_log(
    log_dir: Path | None,
    tool: str,
    argv: Sequence[str],
    *,
    keep: int = KEEP_LOGS,
    redactor: Any = None,
) -> RunLog | None:
    """Open a log for one streamed command, or return None if we can't.

    A missing log is never fatal — the command still runs, the user just doesn't
    get the "Full output" pointer.
    """
    from ..redaction import Redactor

    if log_dir is None:
        return None
    try:
        path, handle = _claim(log_dir, time.strftime("%Y%m%d-%H%M%S"), _slug(tool))
    except Exception:
        return None

    active_redactor = redactor or Redactor()
    clean_argv = active_redactor.argv([str(a) for a in argv])

    log = RunLog(path=path, _handle=handle, _redactor=active_redactor)
    log.write(f"$ {shlex.join(clean_argv)}\n")
    log.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    prune(log_dir, keep=keep)
    return log
