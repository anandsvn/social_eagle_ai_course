import html as html_lib
import re
from pathlib import Path
from bs4 import BeautifulSoup
from markdownify import markdownify as md
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError


URLS = [
    "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html#cs",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_PATH = Path(PROJECT_ROOT, "data/tn_govt_data.md")

NAV_LABELS = {
    "home",
    "about us",
    "contact us",
    "top",
    "state level schemes",
    "central schemes",
}


def fetch_rendered_html(url: str) -> str:
    """Fetch fully rendered HTML using Playwright."""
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

        print(f"Fetching: {url}")
        try:
            page.goto(url, wait_until="networkidle", timeout=30000)
        except PlaywrightTimeoutError:
            print("  networkidle timed out, falling back to domcontentloaded...")
            page.goto(url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_timeout(3000)

        html = page.content()
        browser.close()
        return html


def _get_direct_rows(table) -> list:
    rows = []
    for child in table.children:
        name = getattr(child, "name", None)
        if name == "tr":
            rows.append(child)
        elif name in ("tbody", "thead", "tfoot"):
            for sub in child.children:
                if getattr(sub, "name", None) == "tr":
                    rows.append(sub)
    return rows


def _get_direct_cells(row) -> list:
    return [c for c in row.children if getattr(c, "name", None) in ("td", "th")]


def _convert_table_to_divs(table) -> None:
    """Convert only this table's own rows/cells into <div> blocks without touching nested tables."""
    for child in list(table.children):
        name = getattr(child, "name", None)
        if name in ("tbody", "thead", "tfoot"):
            for tr in list(child.children):
                if getattr(tr, "name", None) == "tr":
                    for cell in _get_direct_cells(tr):
                        cell.name = "div"
                        cell.attrs = {}
                    tr.name = "div"
                    tr.attrs = {}
            child.unwrap()
        elif name == "tr":
            for cell in _get_direct_cells(child):
                cell.name = "div"
                cell.attrs = {}
            child.name = "div"
            child.attrs = {}
    table.name = "div"
    table.attrs = {}


def _remove_nav_tables(soup: BeautifulSoup) -> None:
    """Remove leaf tables that only contain navigation/menu links (HOME, sidebar, Top)."""
    for table in list(soup.find_all("table")):
        if table.find("table") is not None:
            continue
        cells = [
            c for c in table.find_all(["td", "th"]) if c.get_text(" ", strip=True)
        ]
        if not cells:
            table.decompose()
            continue

        all_nav_links = True
        for cell in cells:
            txt = re.sub(r"\s+", " ", cell.get_text(" ", strip=True)).lower()
            has_link = cell.find("a", href=True) is not None
            if not (txt in NAV_LABELS and has_link):
                all_nav_links = False
                break

        if all_nav_links:
            table.decompose()


def _unwrap_layout_tables(soup: BeautifulSoup) -> None:
    """Unwrap nested layout tables and single-column wrapper tables so real data tables stay clean."""
    changed = True
    while changed:
        changed = False
        for table in list(soup.find_all("table")):
            text = table.get_text(" ", strip=True)
            if not text:
                table.decompose()
                changed = True
                continue

            has_nested_table = table.find("table") is not None
            rows = _get_direct_rows(table)
            max_non_empty_cols = 0
            for row in rows:
                non_empty_cells = [
                    c for c in _get_direct_cells(row) if c.get_text(" ", strip=True)
                ]
                max_non_empty_cols = max(max_non_empty_cols, len(non_empty_cells))

            if has_nested_table or max_non_empty_cols <= 1:
                _convert_table_to_divs(table)
                changed = True


def _clean_markdown_text(markdown_text: str) -> str:
    """Normalize spacing, remove residual boilerplate, and promote clean section headings."""
    text = html_lib.unescape(markdown_text).replace("\xa0", " ")

    # Join adjacent bold spans ONLY on the same line (never across newlines!)
    text = re.sub(r"(?<=\S)\*\*[ \t]*\*\*(?=\S)", " ", text)
    text = re.sub(r"\*{4,}", "**", text)

    cleaned_lines = []
    for raw_line in text.splitlines():
        line = re.sub(r"[ \t]+$", "", raw_line)
        stripped = line.strip()

        # Skip leftover copyright, Top links, or duplicate top "Schemes" banner
        if re.match(r"(?i)^copyright\s*©.*tnau", stripped):
            continue
        if re.match(r"(?i)^\[?top\]?(\(.*?\))?$", stripped):
            continue
        if re.match(r"^(?:#+\s*)?\*\*Schemes\*\*$", stripped):
            continue

        # Collapse extra spaces outside Markdown tables
        if not stripped.startswith("|"):
            line = re.sub(r"[ \t]{2,}", " ", stripped)

            # Remove stray leading '#' before bold section titles
            line = re.sub(r"^#+\s+(\*\*.+\*\*)$", r"\1", line)

            # Promote clean hierarchy: ## Scope -> ### State -> #### Scheme
            m_h2 = re.match(r"^\*\*(State Level Schemes|Central Schemes)\*\*$", line)
            m_h3 = re.match(r"^\*\*(Tamil Nadu|Kerala|Karnataka)\*\*$", line)
            m_h4_roman = re.match(r"^\*\*((?:I|II|III|IV)\.\s+.+?)\*\*$", line)
            m_h4_num = re.match(r"^\*\*(\d+\.\s*.+?)\*\*$", line)
            # Handle numbered scheme bold title glued directly to body text on same line
            m_h4_num_inline = re.match(r"^\*\*(\d+\.\s*.+?)\*\*\s*(.+)$", line)

            if m_h2:
                line = f"\n## {m_h2.group(1)}\n"
            elif m_h3:
                line = f"\n### {m_h3.group(1)}\n"
            elif m_h4_roman:
                line = f"\n#### {m_h4_roman.group(1)}\n"
            elif m_h4_num:
                title = re.sub(r"^(\d+)\.(?=\S)", r"\1. ", m_h4_num.group(1))
                line = f"\n#### {title}\n"
            elif m_h4_num_inline:
                title = re.sub(r"^(\d+)\.(?=\S)", r"\1. ", m_h4_num_inline.group(1))
                rest = m_h4_num_inline.group(2).strip()
                line = f"\n#### {title}\n\n{rest}"

        cleaned_lines.append(line)

    result = "\n".join(cleaned_lines)
    result = re.sub(r"\n{3,}", "\n\n", result).strip()
    return result


def html_to_clean_markdown(html: str, source_url: str) -> str:
    """Clean TNAU nested-table HTML with BeautifulSoup and convert to structured Markdown."""
    soup = BeautifulSoup(html, "html.parser")
    page_title = soup.title.get_text(strip=True) if soup.title else source_url

    # 1. Remove non-content elements
    for tag in soup(
        [
            "script", "style", "noscript", "nav", "footer", "header",
            "aside", "iframe", "svg", "form", "button", "img", "colgroup", "col",
        ]
    ):
        tag.decompose()

    # 2. Strip nav/sidebar tables BEFORE unwrapping '#' anchor links
    _remove_nav_tables(soup)

    # 3. Remove standalone Top links and unwrap empty/anchor links
    for a in list(soup.find_all("a")):
        txt = re.sub(r"\s+", " ", a.get_text(" ", strip=True)).lower()
        href = (a.get("href") or "").strip()
        if txt == "top" or href.lower() == "schemes.html":
            a.decompose()
        elif not href or href.startswith(("#", "javascript:")):
            a.unwrap()

    # 4. Remove redundant nested bold tags
    for tag in soup.find_all(["b", "strong"]):
        if tag.find_parent(["b", "strong"]):
            tag.unwrap()

    # 5. Unwrap outer layout tables while preserving real data tables
    _unwrap_layout_tables(soup)

    target = soup.body or soup
    markdown_text = md(
        str(target),
        heading_style="ATX",
        bullets="-",
        table_infer_header=True,
    )

    cleaned_md = _clean_markdown_text(markdown_text)
    return f"# {page_title}\n\nSource: {source_url}\n\n{cleaned_md}"


def scrape_to_markdown(urls: list[str], output_path: Path) -> None:
    sections = []
    for url in urls:
        html = fetch_rendered_html(url)
        cleaned_md = html_to_clean_markdown(html, url)
        sections.append(cleaned_md)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    full_document = "\n\n---\n\n".join(sections)
    output_path.write_text(full_document, encoding="utf-8")

    headings = [line for line in full_document.splitlines() if line.startswith("#")]
    print(f"\nSaved to: {output_path}")
    print(f"Total characters: {len(full_document):,}")
    print(f"Total lines: {len(full_document.splitlines()):,}")
    print(f"Headings detected ({len(headings)}):")
    for h in headings:
        print(f"  {h}")


if __name__ == "__main__":
    scrape_to_markdown(URLS, OUTPUT_PATH)
