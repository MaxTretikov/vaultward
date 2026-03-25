"""Orchestrates scraping, PDF-to-markdown conversion, summarization, and output."""

from __future__ import annotations

import re
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import httpx

from vaultward.scraper import HEADERS, PaperMetadata, scrape_paper


def process_paper(
    url: str,
    output_dir: Path | None = None,
    do_summarize: bool = False,
    prompt_file: str | Path | None = None,
) -> Path:
    """Full pipeline: scrape → (optionally) download PDF → summarize → write."""
    if output_dir is None:
        output_dir = Path.cwd()

    print(f"Fetching metadata from {url} ...")
    metadata = scrape_paper(url)

    print(f"  Title:   {metadata.title}")
    print(f"  Authors: {', '.join(metadata.authors)}")
    print(f"  Date:    {metadata.date.strftime('%Y-%m-%d')}")

    summary = ""
    if do_summarize:
        text = ""
        if metadata.pdf_url:
            print("Downloading PDF ...")
            try:
                text = _download_and_convert_pdf(metadata.pdf_url)
            except Exception as exc:
                print(f"  PDF download failed ({exc}), falling back to abstract.")

        if not text.strip():
            if metadata.abstract:
                print("Using abstract for summarization (PDF unavailable).")
                text = metadata.abstract
            else:
                print("  No PDF or abstract available — skipping summary.")

        if text.strip():
            from vaultward.model import summarize

            print("Generating summary ...")
            summary = summarize(text, prompt_file=prompt_file)

    filepath = _write_markdown(metadata, summary, url, output_dir)
    print(f"Saved to {filepath}")
    return filepath


_converter = None


def _get_converter():
    """Lazily build and cache the PdfConverter (includes model downloads on first run)."""
    global _converter
    if _converter is not None:
        return _converter

    import torch
    from marker.config.parser import ConfigParser
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict
    from tqdm import tqdm

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    steps = [
        ("Loading marker models", lambda: create_model_dict(device=device)),
        ("Building PDF converter", None),
    ]

    pbar = tqdm(total=len(steps), desc="Initializing PDF pipeline", unit="step")

    pbar.set_postfix_str(steps[0][0])
    artifact_dict = steps[0][1]()
    pbar.update(1)

    pbar.set_postfix_str(steps[1][0])
    config_parser = ConfigParser({"output_format": "markdown", "device": device})
    _converter = PdfConverter(
        artifact_dict=artifact_dict,
        config=config_parser.generate_config_dict(),
    )
    pbar.update(1)
    pbar.close()

    return _converter


def _download_and_convert_pdf(pdf_url: str) -> str:
    """Download a PDF and convert it to markdown with TeX equations."""
    resp = httpx.get(pdf_url, headers=HEADERS, timeout=60, follow_redirects=True)
    resp.raise_for_status()

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(resp.content)
        tmp_path = Path(tmp.name)

    try:
        converter = _get_converter()
        rendered = converter(str(tmp_path))
        md_text = rendered.markdown
    finally:
        tmp_path.unlink(missing_ok=True)

    return md_text


def _age_tag(paper_date: datetime) -> str:
    """Return #new, #old, or #ancient based on paper age."""
    delta = datetime.now() - paper_date
    if delta < timedelta(days=180):
        return "#new"
    elif delta < timedelta(days=548):  # ~18 months
        return "#old"
    else:
        return "#ancient"


def _write_markdown(
    metadata: PaperMetadata, summary: str, url: str, output_dir: Path
) -> Path:
    """Write the final markdown file."""
    safe_title = _sanitize_filename(metadata.title)
    filename = f"{safe_title}.md"
    filepath = output_dir / filename

    authors_str = ", ".join(metadata.authors) if metadata.authors else "Unknown"
    date_str = metadata.date.strftime("%-d %b %Y")
    tag = _age_tag(metadata.date)

    with open(filepath, "w") as f:
        f.write(f"## {date_str}\n\n")
        f.write(f"### {authors_str}\n\n")
        f.write(f"[Paper]({url}) {tag}\n\n")
        f.write(summary)
        f.write("\n")

    return filepath


def _sanitize_filename(text: str) -> str:
    """Remove characters unsafe for filenames, preserving readability."""
    # Strip characters illegal in filenames across OSes
    text = re.sub(r'[<>:"/\\|?*]', "", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # Truncate to reasonable length
    return text[:120]
