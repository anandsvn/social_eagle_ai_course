"""
Daily Report PyAutoGUI Bot
==========================
Automates Google Chrome and Microsoft Excel on macOS using PyAutoGUI:
1. Opens Google Chrome and navigates to a public weather website (wttr.in).
2. Copies the current weather/temperature data from the page.
3. Opens Microsoft Excel and creates a new workbook with headers and a new row
   containing: runtime date & time, fetched data, and a short comment.
4. Saves the workbook as daily_report_YYYY-MM-DD.xlsx in this script's folder.
5. Captures and saves a screenshot of the final Excel sheet. .
"""

from datetime import datetime
from pathlib import Path
import subprocess
import time

import pyautogui

# Safety and pacing settings
pyautogui.FAILSAFE = True  # Move mouse to top-left corner to abort
pyautogui.PAUSE = 0.2

# Configuration
TARGET_URL = "https://wttr.in/?format=%l:+%t+%C"
OUTPUT_DIR = Path(__file__).resolve().parent


def mac_hotkey(*keys: str) -> None:
    """Press a macOS keyboard shortcut via System Events so modifiers never stick."""
    modifier_map = {
        "command": "command down",
        "shift": "shift down",
        "option": "option down",
        "alt": "option down",
        "control": "control down",
        "ctrl": "control down",
    }
    modifiers = [modifier_map[k.lower()] for k in keys[:-1]]
    action_key = keys[-1].lower()
    using_clause = ", ".join(modifiers)

    if action_key == "space":
        cmd = f'tell application "System Events" to key code 49 using {{{using_clause}}}'
    else:
        cmd = (
            f'tell application "System Events" to keystroke "{action_key}" '
            f"using {{{using_clause}}}"
        )
    subprocess.run(["osascript", "-e", cmd], check=True)
    time.sleep(0.15)


def get_clipboard_text() -> str:
    """Read text from the macOS clipboard (uses pyperclip if available, else pbpaste)."""
    try:
        import pyperclip  # type: ignore

        return pyperclip.paste()
    except ImportError:
        result = subprocess.run(
            ["pbpaste"], capture_output=True, text=True, check=True
        )
        return result.stdout


def set_clipboard_text(text: str) -> None:
    """Write text to the macOS clipboard (uses pyperclip if available, else pbcopy)."""
    try:
        import pyperclip  # type: ignore

        pyperclip.copy(text)
    except ImportError:
        subprocess.run(["pbcopy"], input=text, text=True, check=True)


def open_app(app_name: str, wait_seconds: float = 3.0) -> None:
    """Launch or focus a macOS application by name."""
    subprocess.run(["open", "-a", app_name], check=True)
    time.sleep(wait_seconds)


def open_numbers_via_spotlight(wait_seconds: float = 4.5) -> None:
    """Open Apple Numbers using macOS Spotlight (Command + Space)."""
    mac_hotkey("command", "space")
    time.sleep(0.8)
    pyautogui.write("numbers", interval=0.05)
    time.sleep(1.0)
    pyautogui.press("enter")
    time.sleep(wait_seconds)


def fetch_data_from_chrome(url: str) -> str:
    """Open Chrome, visit the public URL, and copy the displayed information."""
    open_app("Google Chrome", wait_seconds=2.5)

    # Open a new tab and focus the address bar
    mac_hotkey("command", "t")
    time.sleep(0.8)
    mac_hotkey("command", "l")
    time.sleep(0.4)

    # Paste URL via clipboard (avoids macOS Shift-stuck issues on ':' or '/')
    set_clipboard_text(url)
    mac_hotkey("command", "v")
    time.sleep(0.3)
    pyautogui.press("enter")
    time.sleep(4.0)  # Wait for page to load

    # Move mouse into the browser viewport, click, select all, and copy
    screen_w, screen_h = pyautogui.size()
    pyautogui.moveTo(screen_w // 2, screen_h // 2, duration=0.4)
    pyautogui.click()
    time.sleep(0.3)

    mac_hotkey("command", "a")
    time.sleep(0.3)
    mac_hotkey("command", "c")
    time.sleep(0.4)

    raw_text = get_clipboard_text().strip()
    # Collapse multi-line text into a single clean line if needed
    cleaned = " ".join(raw_text.splitlines()).strip()
    if not cleaned:
        raise RuntimeError("Failed to copy data from Chrome; clipboard was empty.")
    return cleaned


def build_comment(fetched_data: str) -> str:
    """Generate a short comment based on the fetched weather text."""
    lower = fetched_data.lower()
    if any(word in lower for word in ("rain", "storm", "drizzle", "shower")):
        return "Carry an umbrella today"
    if any(word in lower for word in ("sun", "clear", "fair")):
        return "Good for outdoor activities"
    return "Weather checked automatically via Chrome"


def paste_cell(text: str) -> None:
    """Paste text into the currently selected Excel cell via clipboard."""
    set_clipboard_text(text)
    mac_hotkey("command", "v")
    time.sleep(0.3)


def create_and_save_numbers_report(
    timestamp_str: str,
    fetched_data: str,
    comment: str,
    excel_path: Path,
    screenshot_path: Path,
) -> None:
    """Open Apple Numbers, populate the report row, export as .xlsx, and take a screenshot."""
    # Remove any pre-existing file for today so the Save dialog won't prompt to replace
    if excel_path.exists():
        excel_path.unlink()

    open_numbers_via_spotlight(wait_seconds=4.5)

    # Command + N opens Numbers' Template Chooser; Enter selects the Blank template
    mac_hotkey("command", "n")
    time.sleep(1.5)
    pyautogui.press("enter")
    time.sleep(2.0)

    # A1: Header 1
    paste_cell("Date & Time")
    pyautogui.press("down")

    # A2: Runtime timestamp
    paste_cell(timestamp_str)
    pyautogui.press("right")

    # B2: Fetched data
    paste_cell(fetched_data)
    pyautogui.press("up")

    # B1: Header 2
    paste_cell("Fetched Data")
    pyautogui.press("right")

    # C1: Header 3
    paste_cell("Comment")
    pyautogui.press("down")

    # C2: Short comment
    paste_cell(comment)
    pyautogui.press("enter")
    time.sleep(0.5)

    # Export from Numbers to .xlsx via File -> Export To -> Excel…
    export_script = (
        'tell application "System Events" to tell process "Numbers" to '
        'click (first menu item of menu 1 of menu item "Export To" of '
        'menu 1 of menu bar item "File" of menu bar 1 whose name starts with "Excel")'
    )
    subprocess.run(["osascript", "-e", export_script], check=True)
    time.sleep(1.5)

    # Confirm "Next..." in the Export Your Spreadsheet dialog
    pyautogui.press("enter")
    time.sleep(1.5)

    # In macOS Save dialog, use Cmd+Shift+G ("Go to Folder") to target OUTPUT_DIR
    mac_hotkey("command", "shift", "g")
    time.sleep(0.8)
    set_clipboard_text(str(excel_path.parent))
    mac_hotkey("command", "v")
    time.sleep(0.3)
    pyautogui.press("enter")
    time.sleep(0.8)

    # Type the filename and confirm Export
    set_clipboard_text(excel_path.name)
    mac_hotkey("command", "a")
    time.sleep(0.2)
    mac_hotkey("command", "v")
    time.sleep(0.3)
    pyautogui.press("enter")
    time.sleep(2.0)

    # Capture screenshot of the final Numbers sheet
    screenshot = pyautogui.screenshot()
    screenshot.save(str(screenshot_path))


def main() -> None:
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    timestamp_str = now.strftime("%Y-%m-%d %H:%M:%S")

    excel_path = OUTPUT_DIR / f"daily_report_{date_str}.xlsx"
    screenshot_path = OUTPUT_DIR / f"daily_report_{date_str}_screenshot.png"

    print("Starting Daily Report Bot in 3 seconds...")
    print("Move your mouse to the top-left corner at any time to abort (FAILSAFE).")
    time.sleep(3.0)

    fetched_data = fetch_data_from_chrome(TARGET_URL)
    print(f"Fetched data: {fetched_data}")

    comment = build_comment(fetched_data)
    create_and_save_numbers_report(
        timestamp_str=timestamp_str,
        fetched_data=fetched_data,
        comment=comment,
        excel_path=excel_path,
        screenshot_path=screenshot_path,
    )

    print(f"Saved Excel report: {excel_path}")
    print(f"Saved screenshot:   {screenshot_path}")


if __name__ == "__main__":
    main()
