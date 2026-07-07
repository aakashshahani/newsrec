"""Screenshot the running Streamlit dashboard with headless Chromium.

Assumes the app is already running (see the command in the README). Waits for the
recommendations to render, then saves assets/dashboard.png.
"""
import sys
import time

import _bootstrap  # noqa: F401

from playwright.sync_api import sync_playwright

from newsrec.config import get_config

URL = "http://127.0.0.1:8502"


def main() -> None:
    out = get_config().paths.root / "assets" / "dashboard.png"
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1120},
                                device_scale_factor=2)
        page.goto(URL, wait_until="domcontentloaded", timeout=60000)

        # the service loads on first render; wait for the recommendations table
        page.wait_for_selector("text=Recommended", timeout=90000)
        page.wait_for_selector("text=latency", timeout=90000)
        time.sleep(3)  # let the grid paint fully

        page.screenshot(path=str(out), full_page=False)
        browser.close()
    print(f"saved -> {out}")


if __name__ == "__main__":
    sys.exit(main())
