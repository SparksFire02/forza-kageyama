"""Forza Design Studio by カゲヤマ — Standalone Native Windows Desktop App.

Runs the embedded FH6 backend server in a background thread and hosts the
Photoshop-style UI inside a native Windows Edge WebView2 desktop window
(zero browser chrome, zero console window, persistent local storage).
"""
from __future__ import annotations

import ctypes
import os
import socket
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

# In PyInstaller --windowed builds on Windows, sys.stdout/stderr may be None.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

import webview

import fh6_paint_studio as studio


def _find_free_port(preferred: int = 8765) -> int:
    for port in [preferred, *range(preferred + 1, preferred + 40)]:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("0.0.0.0", port))
                return port
        except OSError:
            continue
    return 0


def _apply_dark_titlebar_and_icon(window_title: str) -> None:
    """Apply Windows 11 immersive dark titlebar to our native WebView2 window."""
    if sys.platform != "win32":
        return
    try:
        user32 = ctypes.windll.user32
        dwmapi = ctypes.windll.dwmapi
        hwnd = user32.FindWindowW(None, window_title)
        if not hwnd:
            return
        # DWMWA_USE_IMMERSIVE_DARK_MODE = 20 (Win11 / Win10 20H1+)
        val = ctypes.c_int(1)
        dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(val), ctypes.sizeof(val))
    except Exception:
        pass


def main() -> None:
    local_only = "--local-only" in sys.argv
    preferred_port = 8765
    for arg in sys.argv[1:]:
        if arg.startswith("--port="):
            preferred_port = int(arg.split("=", 1)[1])

    # Load verified FH6 shape library before opening window
    studio.CATALOG_CACHE = studio.build_catalog()

    port = _find_free_port(preferred_port)
    bind_host = "127.0.0.1" if local_only else "0.0.0.0"
    server = ThreadingHTTPServer((bind_host, port), studio.StudioHandler)
    actual_port = server.server_address[1]

    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    url = f"http://127.0.0.1:{actual_port}/"
    app_title = "Forza Design Studio by カゲヤマ"

    appdata = Path(os.environ.get("APPDATA") or Path.home()) / "ForzaLiveryLab" / "WebView2"
    appdata.mkdir(parents=True, exist_ok=True)

    window = webview.create_window(
        title=app_title,
        url=url,
        width=1440,
        height=900,
        min_size=(1024, 680),
        resizable=True,
        maximized=True,
        background_color="#1e1e1e",
        text_select=False,
    )

    def _on_shown() -> None:
        _apply_dark_titlebar_and_icon(app_title)

    window.events.shown += _on_shown

    try:
        webview.start(
            gui="edgechromium",
            debug="--debug" in sys.argv,
            private_mode=False,
            storage_path=str(appdata),
        )
    finally:
        try:
            server.shutdown()
            server.server_close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
