"""Scrape metadata and summary text from supported research and project URLs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import parse_qs, urlparse

import httpx
from bs4 import BeautifulSoup
from dateutil import parser as dateparser

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Sec-Fetch-Mode": "navigate",
}


@dataclass
class PaperMetadata:
    title: str
    authors: list[str]
    date: datetime
    pdf_url: str
    source: str  # "arxiv" | "biorxiv" | "nature" | "github" | "huggingface" | "openreview"
    abstract: str = ""  # fallback text when PDF is inaccessible


def scrape_paper(url: str) -> PaperMetadata:
    """Scrape paper metadata from a supported academic source."""
    parsed = urlparse(url)
    hostname = parsed.hostname or ""

    if "arxiv.org" in hostname:
        url = _normalize_arxiv_url(url)
        source = "arxiv"
    elif "biorxiv.org" in hostname:
        return _scrape_biorxiv_api(url)
    elif "nature.com" in hostname:
        source = "nature"
    elif "github.com" in hostname:
        return _scrape_github_repo(url)
    elif "huggingface.co" in hostname:
        return _scrape_huggingface_dataset(url)
    elif "openreview.net" in hostname:
        return _scrape_openreview(url)
    else:
        raise ValueError(
            f"Unsupported source: {hostname}. "
            "Provide an arXiv, biorXiv, Nature, GitHub, Hugging Face dataset, or OpenReview link."
        )

    return _scrape(url, source)


def _scrape_biorxiv_api(url: str) -> PaperMetadata:
    """Use the biorXiv API for metadata (no bot-protection on the API)."""
    m = re.search(r"/content/(10\.\d+/.+?)(?:v\d+)?/?$", url)
    if not m:
        raise ValueError(f"Cannot extract DOI from biorXiv URL: {url}")
    doi = m.group(1)

    # API endpoint — no special headers needed
    api_url = f"https://api.biorxiv.org/details/biorxiv/{doi}"
    resp = httpx.get(api_url, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    collection = data.get("collection", [])
    if not collection:
        raise RuntimeError(f"No results from biorXiv API for DOI {doi}")

    paper = collection[0]
    title = paper.get("title", "Unknown")
    authors = [
        _standardize_author(a) for a in paper.get("authors", "").split(";") if a.strip()
    ]
    date = _parse_date(paper.get("date", ""))
    abstract = paper.get("abstract", "")

    pdf_url = url.rstrip("/") + ".full.pdf"

    return PaperMetadata(
        title=title, authors=authors, date=date, pdf_url=pdf_url,
        source="biorxiv", abstract=abstract,
    )


def _normalize_arxiv_url(url: str) -> str:
    """Ensure arXiv URL points to the abstract page."""
    url = re.sub(r"arxiv\.org/pdf/", "arxiv.org/abs/", url)
    url = url.rstrip(".pdf")
    return url


def _fetch_soup(url: str) -> BeautifulSoup:
    """Fetch a URL and return parsed HTML."""
    resp = httpx.get(url, headers=HEADERS, timeout=30, follow_redirects=True)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "html.parser")


def _fetch_json(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, str] | None = None,
) -> dict:
    """Fetch JSON from a URL."""
    merged_headers = dict(HEADERS)
    if headers:
        merged_headers.update(headers)

    resp = httpx.get(
        url,
        headers=merged_headers,
        params=params,
        timeout=30,
        follow_redirects=True,
    )
    resp.raise_for_status()
    return resp.json()


def _fetch_text(url: str, *, headers: dict[str, str] | None = None) -> str:
    """Fetch raw text from a URL."""
    merged_headers = dict(HEADERS)
    if headers:
        merged_headers.update(headers)

    resp = httpx.get(
        url,
        headers=merged_headers,
        timeout=30,
        follow_redirects=True,
    )
    resp.raise_for_status()
    return resp.text


def _scrape(url: str, source: str) -> PaperMetadata:
    """Extract metadata via citation_ meta tags with source-specific fallbacks."""
    soup = _fetch_soup(url)

    title = _meta(soup, "citation_title")
    authors = [_standardize_author(a) for a in _meta_all(soup, "citation_author")]
    date_str = (
        _meta(soup, "citation_publication_date")
        or _meta(soup, "citation_date")
        or _meta(soup, "citation_online_date")
        or ""
    )
    pdf_url = _meta(soup, "citation_pdf_url") or ""
    abstract = _extract_abstract(soup, source)

    if source == "arxiv" and not pdf_url:
        pdf_url = url.replace("/abs/", "/pdf/")
    elif source == "nature" and not title:
        h1 = soup.find("h1", class_="c-article-title")
        title = h1.get_text(strip=True) if h1 else None

    title = title or _first_h1(soup) or "Unknown"
    date = _parse_date(date_str)

    return PaperMetadata(
        title=title,
        authors=authors,
        date=date,
        pdf_url=pdf_url,
        source=source,
        abstract=abstract,
    )


def _scrape_github_repo(url: str) -> PaperMetadata:
    """Use the GitHub API to extract repository metadata."""
    owner, repo = _github_repo_parts(url)
    data = _fetch_json(
        f"https://api.github.com/repos/{owner}/{repo}",
        headers={
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )

    title = data.get("full_name") or f"{owner}/{repo}"
    abstract = _clean_abstract(data.get("description"))

    if not abstract:
        abstract = _github_readme_summary(owner, repo)

    date = _parse_date(
        data.get("pushed_at") or data.get("updated_at") or data.get("created_at") or ""
    )

    return PaperMetadata(
        title=title,
        authors=[owner],
        date=date,
        pdf_url="",
        source="github",
        abstract=abstract,
    )


def _github_repo_parts(url: str) -> tuple[str, str]:
    parsed = urlparse(url)
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 2:
        raise ValueError(f"Cannot extract repository from GitHub URL: {url}")
    return parts[0], parts[1]


def _github_readme_summary(owner: str, repo: str) -> str:
    """Fetch the repository README and extract the first useful paragraph."""
    try:
        text = _fetch_text(
            f"https://api.github.com/repos/{owner}/{repo}/readme",
            headers={
                "Accept": "application/vnd.github.raw+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
    except httpx.HTTPError:
        return ""

    return _first_meaningful_paragraph(text)


def _scrape_huggingface_dataset(url: str) -> PaperMetadata:
    """Use the Hugging Face dataset API for metadata."""
    repo_id = _huggingface_dataset_id(url)
    data = _fetch_json(f"https://huggingface.co/api/datasets/{repo_id}")
    card_data = data.get("cardData") or {}

    title = (
        _clean_abstract(card_data.get("pretty_name"))
        or _clean_abstract(data.get("id"))
        or repo_id
    )
    abstract = (
        _clean_abstract(card_data.get("dataset_summary"))
        or _first_meaningful_paragraph(data.get("description", ""))
        or _clean_abstract(data.get("description"))
    )
    date = _parse_date(
        data.get("lastModified") or data.get("createdAt") or card_data.get("date") or ""
    )

    author = data.get("author")
    if not author and "/" in repo_id:
        author = repo_id.split("/", 1)[0]

    return PaperMetadata(
        title=title,
        authors=[author] if author else [],
        date=date,
        pdf_url="",
        source="huggingface",
        abstract=abstract,
    )


def _huggingface_dataset_id(url: str) -> str:
    parsed = urlparse(url)
    parts = [part for part in parsed.path.split("/") if part]

    if not parts or parts[0] != "datasets":
        raise ValueError(
            f"Expected a Hugging Face dataset URL under /datasets/, got: {url}"
        )

    reserved = {"viewer", "tree", "blob", "resolve", "files", "discussions"}
    repo_parts = [part for part in parts[1:3] if part not in reserved]
    if not repo_parts:
        raise ValueError(f"Cannot extract dataset id from Hugging Face URL: {url}")

    return "/".join(repo_parts)


def _scrape_openreview(url: str) -> PaperMetadata:
    """Use the OpenReview API to extract submission metadata."""
    note_id = _openreview_note_id(url)
    data = _fetch_json("https://api.openreview.net/notes", params={"id": note_id})
    notes = data.get("notes") or []
    if not notes:
        raise RuntimeError(f"No OpenReview note found for id {note_id}")

    note = notes[0]
    content = note.get("content") or {}

    title = _string_value(_content_value(content.get("title"))) or note_id
    abstract = _clean_abstract(_string_value(_content_value(content.get("abstract"))))
    authors = _string_list(_content_value(content.get("authors")))
    date = _parse_unix_ms(
        note.get("pdate") or note.get("cdate") or note.get("tcdate") or note.get("tmdate")
    )

    return PaperMetadata(
        title=title,
        authors=authors,
        date=date,
        pdf_url=f"https://openreview.net/pdf?id={note_id}",
        source="openreview",
        abstract=abstract,
    )


def _openreview_note_id(url: str) -> str:
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    for key in ("id", "noteId", "forum"):
        value = query.get(key)
        if value and value[0]:
            return value[0]

    raise ValueError(f"Cannot extract note id from OpenReview URL: {url}")


def _content_value(value) -> str | list[str] | None:
    if value is None:
        return None

    if isinstance(value, dict):
        if "value" in value:
            return value["value"]
        if "values" in value:
            return value["values"]
        return None

    return value


def _string_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def _string_value(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, list):
        return " ".join(str(item).strip() for item in value if str(item).strip()) or None
    text = str(value).strip()
    return text or None


def _meta(soup: BeautifulSoup, name: str) -> str | None:
    tag = soup.find("meta", attrs={"name": name})
    if tag and tag.get("content"):
        return tag["content"].strip()
    return None


def _meta_all(soup: BeautifulSoup, name: str) -> list[str]:
    tags = soup.find_all("meta", attrs={"name": name})
    return [t["content"].strip() for t in tags if t.get("content")]


def _meta_property(soup: BeautifulSoup, prop: str) -> str | None:
    tag = soup.find("meta", attrs={"property": prop})
    if tag and tag.get("content"):
        return tag["content"].strip()
    return None


def _first_h1(soup: BeautifulSoup) -> str | None:
    h1 = soup.find("h1")
    return h1.get_text(strip=True) if h1 else None


def _extract_abstract(soup: BeautifulSoup, source: str) -> str:
    """Extract a paper abstract, preferring source-specific content when available."""
    candidates: list[str | None] = [
        _meta(soup, "citation_abstract"),
        _meta(soup, "dc.description"),
        _meta_property(soup, "og:description"),
        _meta(soup, "description"),
        _meta(soup, "twitter:description"),
    ]

    if source == "arxiv":
        abstract_block = soup.find("blockquote", class_=re.compile(r"\babstract\b"))
        if abstract_block:
            candidates.insert(0, abstract_block.get_text(" ", strip=True))
    elif source == "nature":
        for selector in (
            "div#Abs1-content p",
            "section#Abs1 p",
            "div.c-article-section__content p",
        ):
            paragraph = soup.select_one(selector)
            if paragraph:
                candidates.insert(0, paragraph.get_text(" ", strip=True))
                break

    for candidate in candidates:
        cleaned = _clean_abstract(candidate)
        if cleaned:
            return cleaned

    return ""


def _clean_abstract(text: str | None) -> str:
    if not text:
        return ""

    text = re.sub(r"^\s*abstract\s*[:\-\u2014]?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def _first_meaningful_paragraph(text: str) -> str:
    """Extract the first non-trivial paragraph from markdown-like text."""
    lines = text.replace("\r\n", "\n").splitlines()
    chunks: list[str] = []
    current: list[str] = []
    in_code_block = False

    for raw_line in lines:
        line = raw_line.strip()

        if line.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue

        if not line:
            if current:
                chunks.append(" ".join(current))
                current = []
            continue

        if (
            line.startswith("#")
            or line.startswith("![")
            or re.fullmatch(r"\[!\[[^\]]*\]\([^)]+\)\]\([^)]+\)", line)
            or re.fullmatch(r"[-*_]{3,}", line)
        ):
            if current:
                chunks.append(" ".join(current))
                current = []
            continue

        current.append(line)

    if current:
        chunks.append(" ".join(current))

    for chunk in chunks:
        cleaned = _clean_abstract(chunk)
        if cleaned and not _is_boilerplate_chunk(cleaned):
            return cleaned

    return ""


def _is_boilerplate_chunk(text: str) -> bool:
    lowered = text.strip().lower().rstrip(":")
    return lowered.startswith("dataset card for ") or lowered in {
        "dataset summary",
        "dataset structure",
        "data instances",
        "data fields",
        "annotations",
        "additional information",
        "considerations for using the data",
        "citation information",
    }


def _standardize_author(name: str) -> str:
    """Standardize an author name to 'First Last' format.

    Handles:
      - 'Last, First'  → 'First Last'
      - 'LAST, FIRST'  → 'First Last'
      - 'First Last'   → 'First Last' (title-cased)
    """
    name = name.strip()
    if "," in name:
        parts = [p.strip() for p in name.split(",", 1)]
        name = f"{parts[1]} {parts[0]}"
    # Title-case each word, handling hyphens
    return " ".join(
        "-".join(w.capitalize() for w in word.split("-"))
        for word in name.split()
    )


def _parse_date(date_str: str) -> datetime:
    if not date_str:
        return datetime.now()
    try:
        return dateparser.parse(date_str)
    except (ValueError, TypeError):
        return datetime.now()


def _parse_unix_ms(timestamp_ms: int | str | None) -> datetime:
    if timestamp_ms in (None, ""):
        return datetime.now()
    try:
        return datetime.fromtimestamp(int(timestamp_ms) / 1000)
    except (OSError, OverflowError, TypeError, ValueError):
        return datetime.now()
