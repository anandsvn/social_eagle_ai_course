import hashlib
import html as html_lib
import io
import re
import ssl
import urllib.request
from pathlib import Path
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
from playwright.sync_api import Page, sync_playwright, TimeoutError as PlaywrightTimeoutError
from pypdf import PdfReader


BASE_URL = "https://www.tn.gov.in/"
LIST_URL = "https://www.tn.gov.in/scheme_list.php?dep_id=Mg=="

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "data" / "tn_govt_schemes.md"


def _clean_text(text: str) -> str:
    text = html_lib.unescape(text or "").replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _fetch_html(page: Page, url: str) -> str:
    try:
        page.goto(url, wait_until="networkidle", timeout=30000)
    except PlaywrightTimeoutError:
        page.goto(url, wait_until="domcontentloaded", timeout=30000)
        page.wait_for_timeout(1500)
    return page.content()


def extract_scheme_links(list_html: str) -> list[tuple[str, str]]:
    """Extract (title, absolute_url) pairs for all scheme_details.php links."""
    soup = BeautifulSoup(list_html, "html.parser")
    seen_urls: set[str] = set()
    schemes: list[tuple[str, str]] = []

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if "scheme_details.php" not in href:
            continue
        abs_url = urljoin(BASE_URL, href)
        title = _clean_text(a.get_text(" ", strip=True))
        if not title or abs_url in seen_urls:
            continue
        seen_urls.add(abs_url)
        schemes.append((title, abs_url))

    return schemes


def parse_scheme_detail(detail_html: str, fallback_title: str, url: str) -> dict[str, object]:
    """Parse structured fields and linked PDF URLs from a tn.gov.in scheme_details.php page."""
    soup = BeautifulSoup(detail_html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()

    fields: dict[str, str] = {}
    uploaded_links: list[str] = []
    pdf_urls: list[str] = []

    for table in soup.find_all("table"):
        for tr in table.find_all("tr"):
            cells = tr.find_all(["th", "td"])
            if len(cells) >= 2:
                raw_key = _clean_text(cells[0].get_text(" ", strip=True)).rstrip(":").strip()
                raw_val = _clean_text(cells[1].get_text("\n", strip=True))
                if raw_key and raw_val and raw_val != "-":
                    fields[raw_key] = raw_val
                if raw_key.lower().startswith("uploaded file"):
                    for a in cells[1].find_all("a", href=True):
                        file_url = urljoin(BASE_URL, a["href"].strip())
                        file_label = _clean_text(a.get_text(" ", strip=True)) or "Document"
                        uploaded_links.append(f"[{file_label}]({file_url})")
                        if file_url.lower().endswith(".pdf") and file_url not in pdf_urls:
                            pdf_urls.append(file_url)

    title = fields.get("Scheme Title/Name") or fallback_title
    department = fields.get("Concerned Department") or "Tamil Nadu Government Schemes"
    sponsored_by = fields.get("Sponsered By") or fields.get("Sponsored By") or ""

    return {
        "title": title,
        "department": department,
        "url": url,
        "district": fields.get("Concerned District", ""),
        "organisation": fields.get("Organisation Name", ""),
        "associated_scheme": fields.get("Associated Scheme", ""),
        "sponsored_by": sponsored_by,
        "funding_pattern": fields.get("Funding Pattern", ""),
        "beneficiaries": fields.get("Beneficiaries", ""),
        "benefit_types": fields.get("Types of Benefits", ""),
        "income": fields.get("Income", ""),
        "age_from": fields.get("Age From", ""),
        "age_to": fields.get("Age To", ""),
        "community": fields.get("Community", ""),
        "how_to_avail": fields.get("How To avail", "") or fields.get("How To Avail", ""),
        "introduced_on": fields.get("Introduced On", ""),
        "description": fields.get("Description", ""),
        "scheme_type": fields.get("Scheme Type", ""),
        "uploaded_files": ", ".join(uploaded_links),
        "pdf_urls": pdf_urls,
    }


def fetch_and_extract_pdfs(pdf_urls: list[str]) -> list[dict[str, object]]:
    """Download unique PDFs, deduplicate by content hash, and extract page text."""
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    seen_hashes: set[str] = set()
    extracted: list[dict[str, object]] = []

    for url in pdf_urls:
        filename = Path(urlparse(url).path).name or "document.pdf"
        print(f"Downloading PDF: {url}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            raw_bytes = urllib.request.urlopen(req, context=ctx, timeout=30).read()
            digest = hashlib.sha256(raw_bytes).hexdigest()
            if digest in seen_hashes:
                print(f"  Skipping duplicate content for {filename}")
                continue
            seen_hashes.add(digest)

            reader = PdfReader(io.BytesIO(raw_bytes))
            pages: list[tuple[int, str]] = []
            for page_idx, page in enumerate(reader.pages, start=1):
                page_txt = _clean_text(page.extract_text() or "")
                if len(page_txt) >= 40:
                    pages.append((page_idx, page_txt))

            print(f"  Extracted {len(pages)} non-empty pages from {filename}")
            extracted.append({"filename": filename, "url": url, "pages": pages})
        except Exception as exc:
            print(f"  Warning: failed to parse PDF {url}: {exc}")

    return extracted


def format_markdown(
    records: list[dict[str, object]],
    pdf_docs: list[dict[str, object]],
) -> str:
    """Format scraped scheme records and linked PDF pages into structured Markdown."""
    lines: list[str] = [
        "# Tamil Nadu Government Schemes Portal (dep_id=Mg==)",
        "",
        f"Source: {LIST_URL}",
        f"Total Schemes Indexed: {len(records)}",
        f"Linked Reference PDFs Indexed: {len(pdf_docs)}",
        "",
    ]

    by_dept: dict[str, list[dict[str, object]]] = {}
    for rec in records:
        dept = str(rec["department"] or "Tamil Nadu Government Schemes")
        by_dept.setdefault(dept, []).append(rec)

    scheme_counter = 1
    for dept, dept_records in by_dept.items():
        lines.append(f"## {dept}")
        lines.append("")
        for rec in dept_records:
            lines.append(f"### {scheme_counter}. {rec['title']}")
            lines.append("")
            lines.append(f"- **Source URL:** {rec['url']}")
            lines.append(f"- **Concerned Department:** {rec['department']}")
            if rec["district"]:
                lines.append(f"- **Concerned District:** {rec['district']}")
            if rec["organisation"]:
                lines.append(f"- **Organisation Name:** {rec['organisation']}")
            if rec["associated_scheme"]:
                lines.append(f"- **Associated Scheme:** {rec['associated_scheme']}")
            if rec["sponsored_by"]:
                lines.append(f"- **Sponsored By:** {rec['sponsored_by']}")
            if rec["funding_pattern"]:
                lines.append(f"- **Funding Pattern / Financial Assistance:** {rec['funding_pattern']}")
            if rec["beneficiaries"]:
                lines.append(f"- **Beneficiaries:** {rec['beneficiaries']}")
            if rec["benefit_types"]:
                lines.append(f"- **Types of Benefits:** {rec['benefit_types']}")

            eligibility_parts = []
            if rec["income"]:
                eligibility_parts.append(f"Income: {rec['income']}")
            if rec["age_from"] or rec["age_to"]:
                eligibility_parts.append(
                    f"Age: {rec['age_from'] or 'Any'} to {rec['age_to'] or 'Any'}"
                )
            if rec["community"]:
                eligibility_parts.append(f"Community: {rec['community']}")
            if eligibility_parts:
                lines.append(f"- **Eligibility Criteria:** {'; '.join(eligibility_parts)}")

            if rec["introduced_on"]:
                lines.append(f"- **Introduced On:** {rec['introduced_on']}")
            if rec["scheme_type"] and str(rec["scheme_type"]).lower() != "na":
                lines.append(f"- **Scheme Type:** {rec['scheme_type']}")
            if rec["uploaded_files"]:
                lines.append(f"- **Uploaded Documents:** {rec['uploaded_files']}")

            if rec["description"]:
                lines.append("")
                lines.append(f"**Description:**\n{rec['description']}")

            if rec["how_to_avail"]:
                lines.append("")
                lines.append(f"**How to Avail / Contact Officers:**\n{rec['how_to_avail']}")

            lines.append("")
            lines.append("---")
            lines.append("")
            scheme_counter += 1

    if pdf_docs:
        lines.append("## Reference PDF Documents")
        lines.append("")
        for pdf in pdf_docs:
            filename = pdf["filename"]
            url = pdf["url"]
            for page_num, page_txt in pdf["pages"]:  # type: ignore[attr-defined]
                lines.append(f"### {filename} (Page {page_num})")
                lines.append("")
                lines.append(f"- **Source PDF:** {url}")
                lines.append("")
                lines.append(page_txt)
                lines.append("")
                lines.append("---")
                lines.append("")

    return "\n".join(lines).strip() + "\n"


def scrape() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            ignore_https_errors=True,
            user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/128.0.0.0 Safari/537.36"
            ),
        )
        page = context.new_page()

        print(f"Fetching scheme list: {LIST_URL}")
        list_html = _fetch_html(page, LIST_URL)
        links = extract_scheme_links(list_html)
        print(f"Found {len(links)} scheme detail links.")

        records: list[dict[str, object]] = []
        unique_pdf_urls: list[str] = []
        for idx, (title, url) in enumerate(links, start=1):
            print(f"[{idx}/{len(links)}] Scraping: {title}")
            try:
                detail_html = _fetch_html(page, url)
                rec = parse_scheme_detail(detail_html, title, url)
                records.append(rec)
                for p_url in rec.get("pdf_urls", []):  # type: ignore[attr-defined]
                    if p_url not in unique_pdf_urls:
                        unique_pdf_urls.append(p_url)
            except Exception as exc:
                print(f"  Warning: failed to scrape {url}: {exc}")

        browser.close()

    pdf_docs = fetch_and_extract_pdfs(unique_pdf_urls)
    markdown = format_markdown(records, pdf_docs)
    OUTPUT_PATH.write_text(markdown, encoding="utf-8")
    print(f"\nSaved {len(records)} schemes + {len(pdf_docs)} PDFs ({len(markdown)} chars) to {OUTPUT_PATH}")


if __name__ == "__main__":
    scrape()
