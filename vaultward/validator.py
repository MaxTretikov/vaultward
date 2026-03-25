"""Validate paper markdown files for structure, age, and glossary correctness."""

from __future__ import annotations

import re
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

# Date line: "## 15 Oct 2023"
DATE_RE = re.compile(r"^##\s+(\d{1,2}\s+\w{3}\s+\d{4})\s*$")

# Link + tag line: "[Paper](url) #new" or "#old" or "#ancient"
TAG_RE = re.compile(r"^\[Paper\]\(.+\)\s+(#new|#old|#ancient)\s*$")

# Obsidian wiki-link: [[term]]
WIKILINK_RE = re.compile(r"\[\[([^\]]+)\]\]")


def find_paper_files(root: Path) -> list[Path]:
    """Find all .md files under root that have the paper date header."""
    results = []
    for p in sorted(root.rglob("*.md")):
        try:
            first_line = p.read_text().split("\n", 1)[0]
        except OSError:
            continue
        if DATE_RE.match(first_line):
            results.append(p)
    return results


def validate_file(path: Path) -> list[str]:
    """Validate a single paper markdown file.

    Returns a list of error messages (empty = valid).
    """
    errors: list[str] = []
    try:
        lines = path.read_text().splitlines()
    except OSError as exc:
        return [f"Cannot read file: {exc}"]

    if not lines:
        return ["File is empty"]

    # Line 1: ## D Mon YYYY
    date_match = DATE_RE.match(lines[0])
    if not date_match:
        errors.append(
            f"Missing or malformed date on line 1 "
            f"(expected '## D Mon YYYY', got '{lines[0]}')"
        )

    # Line 3: ### Authors
    if len(lines) < 3:
        errors.append("File too short — missing authors line")
    else:
        if not lines[2].startswith("### ") or len(lines[2].strip()) <= 4:
            errors.append(
                "Missing or empty authors on line 3 (expected '### Author1, Author2')"
            )

    # Line 5: [Paper](url) #tag
    if len(lines) < 5:
        errors.append("File too short — missing link/tag line")
    else:
        tag_match = TAG_RE.match(lines[4])
        if not tag_match:
            errors.append(
                f"Missing or malformed link/tag on line 5 "
                f"(expected '[Paper](url) #new|#old|#ancient', got '{lines[4]}')"
            )

    # Line 7+: Summary body (optional — not present without --summarize)

    return errors


def _correct_tag(paper_date: datetime) -> str:
    """Return the correct age tag based on paper date."""
    delta = datetime.now() - paper_date
    if delta < timedelta(days=180):
        return "#new"
    elif delta < timedelta(days=548):
        return "#old"
    else:
        return "#ancient"


def check_age(path: Path) -> str | None:
    """Check if the age tag still matches the paper date.

    Returns the correct tag if it differs, or None if already correct.
    """
    lines = path.read_text().splitlines()
    if len(lines) < 5:
        return None

    date_match = DATE_RE.match(lines[0])
    if not date_match:
        return None

    tag_match = TAG_RE.match(lines[4])
    if not tag_match:
        return None

    try:
        paper_date = datetime.strptime(date_match.group(1), "%d %b %Y")
    except ValueError:
        return None

    correct = _correct_tag(paper_date)
    current = tag_match.group(1)

    return correct if correct != current else None


def fix_age(path: Path, correct_tag: str) -> None:
    """Rewrite the tag line with the correct age tag."""
    text = path.read_text()
    lines = text.splitlines()
    if len(lines) < 5:
        return

    # Replace just the tag portion
    lines[4] = TAG_RE.sub(
        lambda m: lines[4][: m.start(1)] + correct_tag,
        lines[4],
    )
    path.write_text("\n".join(lines) + "\n")

    # Stage the fix if in a git repo
    try:
        subprocess.run(
            ["git", "add", str(path)],
            check=True,
            capture_output=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass


def validate_all(
    root: Path, *, fix: bool = False
) -> tuple[bool, list[str]]:
    """Validate every paper file under root.

    Checks structure, age tags, and glossary completeness.
    Returns (ok, messages).
    If fix=True, auto-fixes age tag mismatches and re-stages.
    """
    files = find_paper_files(root)
    messages: list[str] = []
    ok = True

    if not files:
        messages.append("No paper files found — nothing to validate.")
        return True, messages

    for path in files:
        # Structure validation
        errors = validate_file(path)
        if errors:
            ok = False
            for err in errors:
                messages.append(f"FAIL  {path.name}: {err}")

        # Age check
        correct_tag = check_age(path)
        if correct_tag:
            if fix:
                fix_age(path, correct_tag)
                messages.append(
                    f"FIX   {path.name}: tag changed to {correct_tag}"
                )
            else:
                ok = False
                messages.append(
                    f"FAIL  {path.name}: tag should be "
                    f"{correct_tag} based on paper date"
                )

    # Glossary completeness
    if fix:
        fix_messages = create_glossary_stubs(root, files)
        messages.extend(fix_messages)
    else:
        glos_ok, glos_messages = check_glossary(root, files)
        if not glos_ok:
            ok = False
        messages.extend(glos_messages)

    if ok:
        messages.append(f"OK    {len(files)} paper(s) validated.")

    return ok, messages


# ---------------------------------------------------------------------------
# Glossary checks
# ---------------------------------------------------------------------------

def find_glossary_terms(root: Path) -> set[str]:
    """Return the set of terms that have glossary entries (glossary/<term>.md)."""
    glossary_dir = root / "glossary"
    if not glossary_dir.is_dir():
        return set()
    return {p.stem for p in glossary_dir.glob("*.md")}


def find_wikilinks(path: Path) -> set[str]:
    """Extract all [[term]] references from a paper file."""
    try:
        text = path.read_text()
    except OSError:
        return set()
    return set(WIKILINK_RE.findall(text))


def missing_glossary_terms(
    root: Path, files: list[Path],
) -> dict[str, list[str]]:
    """Return a mapping of missing glossary terms to the files that reference them."""
    glossary_terms = find_glossary_terms(root)
    missing: dict[str, list[str]] = {}

    for path in files:
        for term in sorted(find_wikilinks(path)):
            if term not in glossary_terms:
                missing.setdefault(term, []).append(path.name)

    return missing


def check_glossary(
    root: Path, files: list[Path],
) -> tuple[bool, list[str]]:
    """Check that every [[term]] in paper files has a glossary entry.

    Returns (ok, messages).
    """
    missing = missing_glossary_terms(root, files)
    messages: list[str] = []
    ok = not missing

    for term in sorted(missing):
        sources = ", ".join(missing[term])
        messages.append(
            f"FAIL  missing glossary entry: [[{term}]]  (in {sources})"
        )

    return ok, messages


def create_glossary_stubs(
    root: Path, files: list[Path],
) -> list[str]:
    """Create stub glossary entries for every missing [[term]].

    Returns a list of messages describing what was created.
    """
    glossary_dir = root / "glossary"
    glossary_dir.mkdir(parents=True, exist_ok=True)

    missing = missing_glossary_terms(root, files)
    messages: list[str] = []

    for term in sorted(missing):
        stub_path = glossary_dir / f"{term}.md"
        stub_path.write_text(f"# {term}\n")
        messages.append(f"FIX   created glossary stub: {stub_path.name}")

        try:
            subprocess.run(
                ["git", "add", str(stub_path)],
                check=True, capture_output=True,
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass

    return messages
