from pathlib import Path
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError, sync_playwright

# Selector discovered by inspecting https://www.cricbuzz.com/ in Chrome DevTools:
# Each featured match card is an <a> with href containing "/live-cricket-scores/"
# and class "bg-cbWhite". Live/active match cards contain a status span with class "text-cbLive".
SCORE_CARD_SELECTOR = 'a[href*="/live-cricket-scores/"].bg-cbWhite:has(span.text-cbLive)'
FALLBACK_CARD_SELECTOR = 'a[href*="/live-cricket-scores/"].bg-cbWhite'

SCREENSHOT_PATH = Path(__file__).resolve().parent / "score.png"


def main(headless: bool = True) -> None:
    with sync_playwright() as p:
        # Using channel="chrome" with a standard desktop User-Agent so both
        # headed (headless=False) and headless (headless=True) modes load Cricbuzz cleanly.
        browser = p.chromium.launch(
            channel="chrome",
            headless=headless,
            args=["--disable-blink-features=AutomationControlled"],
        )
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1280, "height": 800},
            locale="en-US",
        )
        page = context.new_page()
        page.add_init_script(
            'Object.defineProperty(navigator, "webdriver", {get: () => undefined})'
        )

        try:
            page.goto("https://www.cricbuzz.com/", wait_until="domcontentloaded", timeout=30000)

            try:
                page.wait_for_selector(SCORE_CARD_SELECTOR, state="visible", timeout=15000)
                score_text = page.locator(SCORE_CARD_SELECTOR).first.inner_text()
            except PlaywrightTimeoutError:
                # No live match with .text-cbLive; check if any featured match card is present
                try:
                    page.wait_for_selector(FALLBACK_CARD_SELECTOR, state="visible", timeout=5000)
                    print("No live match is currently in progress. Latest match card:")
                    score_text = page.locator(FALLBACK_CARD_SELECTOR).first.inner_text()
                except PlaywrightTimeoutError:
                    print("No live match score found on Cricbuzz right now.")
                    page.screenshot(path=str(SCREENSHOT_PATH))
                    print(f"saved {SCREENSHOT_PATH.name}")
                    return

            # Clean up blank lines and print the score
            lines = [line.strip() for line in score_text.splitlines() if line.strip()]
            print("\n".join(lines))

            page.screenshot(path=str(SCREENSHOT_PATH))
            print(f"saved {SCREENSHOT_PATH.name}")
        finally:
            browser.close()


if __name__ == "__main__":
    # Switch to headless=False if you want to watch the browser open
    main(headless=True)
