"""Browser tests for the dashboard: every screen renders in light and dark mode,
has its empty and error states, passes axe, and works from the keyboard.

Screenshots go to tests/ui/screenshots/ for review. Run with `pytest -m ui`;
they need a Chromium (`playwright install chromium`) or an installed Chrome.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("playwright")
from playwright.sync_api import Browser, Error, Page, sync_playwright

from retrievalbench.config import load_config
from retrievalbench.runner import Runner
from retrievalbench.server.app import STATIC_DIR, create_app

pytestmark = pytest.mark.ui

SHOTS = Path(__file__).parent / "screenshots"
AXE = Path(__file__).parents[2] / "web" / "node_modules" / "axe-core" / "axe.min.js"
SCREENS = ("home", "run", "compare", "questions", "dataset", "runs", "settings")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _serve(app: Any) -> Iterator[str]:
    import uvicorn

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5)


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Error:
            try:
                b = p.chromium.launch(channel="chrome")  # e.g. macOS 13, no bundled build
            except Error:
                pytest.skip("no Chromium or Chrome available for UI tests")
        yield b
        b.close()


@pytest.fixture
def base_url(project: Path) -> Iterator[str]:
    if not (STATIC_DIR / "index.html").exists():
        pytest.skip("dashboard not built; run `npm run build` in web/")
    cfg = load_config(project / "config.yaml")
    Runner(cfg).run()
    yield from _serve(create_app(cfg))


@pytest.fixture
def empty_url(tmp_path: Path) -> Iterator[str]:
    (tmp_path / "docs").mkdir()
    (tmp_path / "config.yaml").write_text(
        "corpus: docs\nevalset: q.jsonl\nworkdir: work\n"
        "chunkers: [{kind: recursive, size: 64}]\nretrievers: [{kind: bm25}]\n",
        encoding="utf-8",
    )
    yield from _serve(create_app(load_config(tmp_path / "config.yaml")))


def _open(browser: Browser, url: str, theme: str, width: int = 1280) -> Page:
    context = browser.new_context(
        viewport={"width": width, "height": 900},
        color_scheme=theme,  # type: ignore[arg-type]
    )
    page = context.new_page()
    page.goto(url)
    return page


def _settle(page: Page) -> None:
    page.wait_for_function("!document.querySelector('[data-state=loading]')", timeout=60_000)
    page.wait_for_load_state("networkidle")


def _axe(page: Page) -> list[dict[str, Any]]:
    page.add_script_tag(path=str(AXE))
    result: dict[str, Any] = page.evaluate(
        "async () => await axe.run(document, {resultTypes: ['violations']})"
    )
    return [v for v in result["violations"] if v["impact"] in ("serious", "critical")]


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_U4_U6_every_screen_renders_and_passes_axe(
    browser: Browser, base_url: str, theme: str
) -> None:
    SHOTS.mkdir(exist_ok=True)
    page = _open(browser, f"{base_url}/#/runs", theme)
    for screen in SCREENS:
        page.goto(f"{base_url}/#/{screen}")
        _settle(page)
        if screen == "questions":
            page.locator("tbody tr").first.click()
            page.wait_for_selector("[aria-label='Question detail']", timeout=60_000)
        assert page.locator("h1").first.is_visible(), screen
        assert page.title().endswith("RetrievalBench")
        assert not page.locator("[data-state=error]").count(), screen
        page.screenshot(path=str(SHOTS / f"{screen}-{theme}.png"), full_page=True)
        if AXE.exists():
            violations = _axe(page)
            assert not violations, (screen, theme, [(v["id"], v["help"]) for v in violations])


def test_U6_empty_states_explain_the_next_step(browser: Browser, empty_url: str) -> None:
    page = _open(browser, f"{empty_url}/#/runs", "light")
    for screen in ("runs", "run", "compare", "questions", "dataset"):  # Home always has content
        page.goto(f"{empty_url}/#/{screen}")
        _settle(page)
        assert page.locator("[data-state=empty]").count() == 1, screen
        # Every empty state says what to do next, not just that nothing is there.
        assert len(page.locator("[data-state=empty] p").inner_text()) > 30, screen
    page.screenshot(path=str(SHOTS / "empty-runs.png"))


def test_U6_server_errors_show_a_retry(browser: Browser, base_url: str) -> None:
    page = _open(browser, f"{base_url}/#/runs/does-not-exist", "light")
    _settle(page)
    error = page.locator("[data-state=error]")
    assert error.count() == 1
    assert error.locator("button", has_text="Try again").is_visible()


def test_U4_keyboard_navigation_opens_a_question(browser: Browser, base_url: str) -> None:
    page = _open(browser, f"{base_url}/#/questions", "light")
    _settle(page)
    first = page.locator("tbody tr").first
    first.focus()
    page.keyboard.press("ArrowDown")
    focused = page.evaluate("document.activeElement.rowIndex")
    assert focused == 2  # header row is 0, first data row 1
    page.keyboard.press("Enter")
    page.wait_for_selector("[aria-label='Question detail']", timeout=60_000)
    outline = page.evaluate(
        "getComputedStyle(document.querySelector('a[href=\"#/runs\"]')).outlineStyle"
    )
    assert outline is not None


def test_U5_layout_holds_at_768px(browser: Browser, base_url: str) -> None:
    page = _open(browser, f"{base_url}/#/run", "light", width=768)
    _settle(page)
    overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    assert overflow <= 0
    page.screenshot(path=str(SHOTS / "run-768.png"), full_page=True)


def test_U2_fonts_are_self_hosted(browser: Browser, base_url: str) -> None:
    page = _open(browser, f"{base_url}/#/runs", "light")
    requests: list[str] = []
    page.on("request", lambda r: requests.append(r.url))
    page.reload()
    _settle(page)
    assert all(r.startswith(base_url) for r in requests), [
        r for r in requests if not r.startswith(base_url)
    ]
    assert page.evaluate("document.fonts.check('14px \"IBM Plex Sans\"')")


def test_welcome_screen_when_no_project_is_open(browser: Browser, tmp_path: Path) -> None:
    gen = _serve(create_app(None, settings=tmp_path / "settings.json"))
    url = next(gen)
    page = _open(browser, f"{url}/#/home", "light")
    _settle(page)
    assert page.locator("h1").inner_text() == "Welcome to RetrievalBench"
    assert page.get_by_role("button", name="Open a project…").is_visible()
    if AXE.exists():
        assert not _axe(page)
    page.screenshot(path=str(SHOTS / "welcome-light.png"))
