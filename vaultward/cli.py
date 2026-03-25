"""CLI entry point for the vaultward tool."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

import click

from vaultward.hook import install_hook, uninstall_hook
from vaultward.processor import process_paper
from vaultward.scraper import scrape_paper
from vaultward.validator import (
    create_glossary_stubs,
    find_paper_files,
    validate_all,
)


@click.group()
def main():
    """vaultward — scientific paper summarizer for ML/bio/med."""


@main.command()
@click.argument("link")
@click.option(
    "-o",
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory for the markdown file (default: current dir).",
)
@click.option(
    "--summarize",
    is_flag=True,
    default=False,
    help="Generate an LLM summary via claude or codex CLI.",
)
@click.option(
    "-p",
    "--prompt",
    "prompt_file",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    default=None,
    help="Prompt file for LLM summarization (default: prompts/core.md).",
)
def add(link: str, output: Path | None, summarize: bool, prompt_file: Path | None):
    """Add a source by URL."""
    try:
        process_paper(link, output_dir=output, do_summarize=summarize, prompt_file=prompt_file)
    except Exception as exc:
        click.secho(f"Error: {exc}", fg="red", err=True)
        sys.exit(1)


@main.command()
@click.argument("links", nargs=-1)
def abstracts(links: tuple[str, ...]):
    """Print `- [name](link), date: abstract` lines for a batch of URLs."""
    items = list(links)
    if not items:
        if sys.stdin.isatty():
            click.secho(
                "Provide one or more links as arguments or pipe them via stdin.",
                fg="red",
                err=True,
            )
            sys.exit(1)
        items = [line.strip() for line in sys.stdin if line.strip()]

    had_errors = False
    for link in items:
        try:
            metadata = scrape_paper(link)
            name = metadata.title or link
            date_str = metadata.date.strftime("%d %b %Y")
            abstract = metadata.abstract or "[no abstract available]"
        except Exception as exc:
            name = link
            date_str = "[unknown date]"
            abstract = f"[error: {exc}]"
            had_errors = True

        click.echo(
            f"- {_markdown_link(name, link)}, {date_str}: {_single_line(abstract)}"
        )

    if had_errors:
        sys.exit(1)


def _single_line(text: str) -> str:
    return " ".join(text.split())


def _markdown_link(label: str, url: str) -> str:
    safe_label = _single_line(label).replace("\\", "\\\\")
    safe_label = safe_label.replace("[", "\\[").replace("]", "\\]")
    return f"[{safe_label}](<{url}>)"


@main.command()
def setup():
    """Set up a summarization backend."""
    clis_found = [name for name in ("claude", "codex") if shutil.which(name)]

    if clis_found:
        names = " and ".join(clis_found)
        click.echo(f"Found {names} CLI.")
        use_cli = click.confirm(
            f"Use {names} for summarization (recommended)?", default=True,
        )
        if use_cli:
            click.secho("You're all set!", fg="green")
            return
    else:
        click.echo("No Claude Code or Codex CLI found.")

    # Local model setup
    click.echo("Setting up local models ...")
    _setup_local()


def _setup_local():
    """Install the [local] extra and download the appropriate model."""
    # Check if local deps are already installed
    has_local = False
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            import mlx_lm  # noqa: F401
            has_local = True
        except ImportError:
            pass
    if not has_local:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            has_local = True
        except ImportError:
            pass

    if not has_local:
        click.echo("Installing local dependencies ...")
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "vaultward[local]"],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            click.secho(f"Install failed:\n{result.stderr.strip()}", fg="red", err=True)
            raise SystemExit(1)
        click.echo("Dependencies installed.")

    # Download the model
    click.echo("Downloading model (first-time only) ...")
    from vaultward.model import (
        _ensure_mlx_model,
        _ensure_torch_model,
    )

    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            import mlx_lm  # noqa: F401
            _ensure_mlx_model()
            click.secho("MLX model ready!", fg="green")
            return
        except ImportError:
            pass

    _ensure_torch_model()
    click.secho("Torch model ready!", fg="green")


@main.command()
@click.option(
    "-d",
    "--dir",
    "directory",
    type=click.Path(path_type=Path, exists=True),
    default=None,
    help="Root directory to scan (default: current dir).",
)
def glossary(directory: Path | None):
    """Create stub glossary entries for all missing [[terms]]."""
    root = directory or Path.cwd()
    files = find_paper_files(root)
    if not files:
        click.echo("No paper files found.")
        return
    messages = create_glossary_stubs(root, files)
    if not messages:
        click.secho("All glossary entries present.", fg="green")
    else:
        for msg in messages:
            click.secho(msg, fg="yellow")
        click.secho(f"Created {len(messages)} stub(s).", fg="green")


@main.command()
@click.option(
    "--fix/--no-fix",
    default=False,
    help="Auto-fix age tag mismatches, create missing glossary stubs, and re-stage.",
)
@click.option(
    "-d",
    "--dir",
    "directory",
    type=click.Path(path_type=Path, exists=True),
    default=None,
    help="Root directory to scan (default: current dir).",
)
def validate(fix: bool, directory: Path | None):
    """Validate all paper markdown files."""
    root = directory or Path.cwd()
    ok, messages = validate_all(root, fix=fix)
    for msg in messages:
        if msg.startswith("FAIL"):
            click.secho(msg, fg="red", err=True)
        elif msg.startswith("FIX"):
            click.secho(msg, fg="yellow")
        else:
            click.echo(msg)
    if not ok:
        sys.exit(1)


@main.group()
def hook():
    """Manage git hook installation."""


@hook.command()
@click.option(
    "--on-changes-in",
    default=None,
    help="Only run when staged files match this path prefix (e.g. 'papers/').",
)
@click.option(
    "--hook-type",
    type=click.Choice(["pre-commit", "post-commit"]),
    default="pre-commit",
    help="Git hook type to install (default: pre-commit).",
)
@click.option(
    "-d",
    "--dir",
    "directory",
    type=click.Path(path_type=Path, exists=True),
    default=None,
    help="Directory to validate (default: current dir).",
)
def install(on_changes_in: str | None, hook_type: str, directory: Path | None):
    """Install vaultward as a git hook in the current repository."""
    try:
        path = install_hook(
            hook_type=hook_type,
            watch_dir=on_changes_in,
            validate_dir=directory,
        )
        click.secho(f"Installed {hook_type} hook at {path}", fg="green")
    except Exception as exc:
        click.secho(f"Error: {exc}", fg="red", err=True)
        sys.exit(1)


@hook.command()
@click.option(
    "--hook-type",
    type=click.Choice(["pre-commit", "post-commit"]),
    default="pre-commit",
    help="Git hook type to remove (default: pre-commit).",
)
def uninstall(hook_type: str):
    """Remove vaultward git hook from the current repository."""
    try:
        uninstall_hook(hook_type=hook_type)
        click.secho(f"Removed {hook_type} hook.", fg="green")
    except Exception as exc:
        click.secho(f"Error: {exc}", fg="red", err=True)
        sys.exit(1)
