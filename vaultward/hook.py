"""Install and manage vaultward as a git hook."""

from __future__ import annotations

import stat
import subprocess
import sys
from pathlib import Path

MARKER = "# --- vaultward hook ---"


def _git_hooks_dir() -> Path:
    """Return the .git/hooks directory for the current repo."""
    result = subprocess.run(
        ["git", "rev-parse", "--git-dir"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError("Not inside a git repository.")
    return Path(result.stdout.strip()) / "hooks"


def _build_script(
    *,
    watch_dir: str | None = None,
    validate_dir: Path | None = None,
) -> str:
    """Build the shell script contents for the hook."""
    vaultward_bin = sys.executable.rsplit("/", 1)[0] + "/vaultward"

    parts = [
        "#!/usr/bin/env bash",
        MARKER,
        "",
    ]

    if watch_dir:
        # Only proceed if staged files touch the watched directory
        parts.extend([
            f'CHANGED=$(git diff --cached --name-only -- "{watch_dir}")',
            'if [ -z "$CHANGED" ]; then',
            "    exit 0",
            "fi",
            "",
        ])

    cmd = f'"{vaultward_bin}" validate --fix'
    if validate_dir:
        cmd += f' -d "{validate_dir}"'

    parts.append(cmd)

    return "\n".join(parts) + "\n"


def install_hook(
    *,
    hook_type: str = "pre-commit",
    watch_dir: str | None = None,
    validate_dir: Path | None = None,
) -> Path:
    """Install vaultward as a git hook. Returns the hook file path."""
    hooks_dir = _git_hooks_dir()
    hooks_dir.mkdir(parents=True, exist_ok=True)
    hook_path = hooks_dir / hook_type

    script = _build_script(watch_dir=watch_dir, validate_dir=validate_dir)

    if hook_path.exists():
        existing = hook_path.read_text()
        if MARKER in existing:
            # Replace existing vaultward block
            lines = existing.splitlines(keepends=True)
            start = next(i for i, l in enumerate(lines) if MARKER in l)
            hook_path.write_text("".join(lines[:start]) + script)
        else:
            # Append to existing hook
            hook_path.write_text(existing.rstrip("\n") + "\n\n" + script)
    else:
        hook_path.write_text(script)

    # Make executable
    hook_path.chmod(hook_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return hook_path


def uninstall_hook(*, hook_type: str = "pre-commit") -> None:
    """Remove vaultward from a git hook."""
    hooks_dir = _git_hooks_dir()
    hook_path = hooks_dir / hook_type

    if not hook_path.exists():
        raise RuntimeError(f"No {hook_type} hook found.")

    text = hook_path.read_text()
    if MARKER not in text:
        raise RuntimeError(f"No vaultward hook found in {hook_type}.")

    lines = text.splitlines(keepends=True)
    start = next(i for i, l in enumerate(lines) if MARKER in l)
    remaining = "".join(lines[:start]).rstrip("\n")

    if remaining and remaining.strip() != "#!/usr/bin/env bash":
        hook_path.write_text(remaining + "\n")
    else:
        hook_path.unlink()
