"""RetrievalBench as a desktop app: the dashboard in its own window.

The window is the operating system's web view (WebKit on macOS, Edge WebView2 on
Windows) showing the same local dashboard the CLI serves. The server listens on a
random free port on 127.0.0.1 and stops when the window closes.
"""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path
from typing import Any

APP_TITLE = "RetrievalBench"
WINDOW_SIZE = (1360, 880)
MIN_SIZE = (1024, 700)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Bridge:
    """Functions the page can call through window.pywebview.api."""

    def __init__(self) -> None:
        self.window: Any = None

    def pick_folder(self) -> str | None:
        import webview

        result = self.window.create_file_dialog(webview.FileDialog.FOLDER)
        return str(result[0]) if result else None

    def pick_config(self) -> str | None:
        import webview

        result = self.window.create_file_dialog(
            webview.FileDialog.OPEN, file_types=("RetrievalBench config (*.yaml;*.yml)",)
        )
        return str(result[0]) if result else None


def main(project: Path | None = None) -> None:
    import uvicorn
    import webview

    from retrievalbench.config import ConfigError
    from retrievalbench.log import configure
    from retrievalbench.server import projects
    from retrievalbench.server.app import create_app

    configure("WARNING")
    config = config_path = None
    candidate = project or projects.last_project()
    if candidate is not None:
        try:
            config, config_path = projects.open_project(candidate)
        except (ConfigError, OSError):
            config = config_path = None  # Home will ask for a project instead

    port = _free_port()
    app = create_app(config, config_path=config_path)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)

    bridge = Bridge()
    start = "#/run" if config else "#/home"
    bridge.window = webview.create_window(
        APP_TITLE,
        f"http://127.0.0.1:{port}/{start}",
        width=WINDOW_SIZE[0],
        height=WINDOW_SIZE[1],
        min_size=MIN_SIZE,
        js_api=bridge,
        text_select=True,
    )
    webview.start()
    server.should_exit = True


if __name__ == "__main__":
    main()
