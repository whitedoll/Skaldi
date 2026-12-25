"""GUI 를 브라우저 대신 독립 창으로 띄운다(pywebview).

화면은 지금처럼 gradio 서버가 그리고, 창은 그 주소(127.0.0.1)를 보여 주기만 한다.
  윈도우: Edge WebView2 (윈도우 11 과 최신 윈도우 10 에 기본으로 있다)
  리눅스: Qt WebEngine (PySide6 를 uv sync 가 함께 설치한다)
창을 띄울 수 없으면 problem() 이 이유를 돌려주고, gui.py 는 브라우저로 연다.
"""
from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
from typing import Any, Callable

# Qt 는 이 라이브러리가 없으면 예외 없이 프로세스째 죽으므로 미리 확인한다. (파일 이름, 우분투 패키지)
_LINUX_LIBS = [("libnss3.so", "libnss3"), ("libxkbfile.so.1", "libxkbfile1"), ("libEGL.so.1", "libegl1"),
               ("libGL.so.1", "libgl1"), ("libasound.so.2", "libasound2t64")]
_X11_LIBS = [("libxcb-cursor.so.0", "libxcb-cursor0"), ("libxkbcommon-x11.so.0", "libxkbcommon-x11-0"),
             ("libxcb-icccm.so.4", "libxcb-icccm4"), ("libxcb-keysyms.so.1", "libxcb-keysyms1"),
             ("libxcb-shape.so.0", "libxcb-shape0")]

_window: Any = None


def _has_lib(name: str) -> bool:
    try:
        ctypes.CDLL(name)
        return True
    except OSError:
        return False


def problem() -> str:
    """창을 띄울 수 없는 이유. 띄울 수 있으면 빈 문자열."""
    if sys.platform.startswith("linux"):
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return "화면(DISPLAY)이 없습니다"
        libs = _LINUX_LIBS + ([] if os.environ.get("WAYLAND_DISPLAY") else _X11_LIBS)
        missing = [pkg for lib, pkg in libs if not _has_lib(lib)]
        if missing:
            return ("시스템 패키지가 없습니다 → sudo apt install " + " ".join(missing)
                    + (" (우분투 22.04 는 libasound2t64 대신 libasound2)" if "libasound2t64" in missing else ""))
    try:
        import webview  # noqa: F401

        if sys.platform == "win32":
            from webview.platforms import winforms

            if not winforms.is_chromium:        # 옛 IE 엔진으로는 gradio 화면이 뜨지 않는다
                return "Edge WebView2 런타임이 없습니다"
        elif sys.platform.startswith("linux"):
            from webview.platforms import qt  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return f"pywebview 를 불러오지 못했습니다: {e}"
    return ""


def run(url: str, title: str, busy: Callable[[], str]) -> None:
    """창을 띄우고 닫힐 때까지 기다린다(메인 스레드에서 부른다).

    busy() 가 빈 문자열이 아니면(실행 중·예약 대기) 닫기 전에 그 글로 한 번 묻는다."""
    global _window
    import webview

    logging.getLogger("pywebview").setLevel(logging.ERROR)
    if sys.platform.startswith("linux"):
        # GPU 합성은 드라이버에 따라 화면이 하얗게 비고(dma_buf 오류) VRAM 도 쓴다. 화면이 가벼워 CPU 로 충분하다.
        os.environ.setdefault("QT_QUICK_BACKEND", "software")
        os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--disable-gpu")
    webview.settings["ALLOW_DOWNLOADS"] = True           # 결과 이미지의 내려받기 단추
    win = webview.create_window(title, url, width=1360, height=940, min_size=(900, 600), text_select=True)
    state = {"ok": False, "asking": False}

    def ask(message: str) -> None:
        try:
            if win.create_confirmation_dialog(title, message):
                state["ok"] = True
                win.destroy()
        finally:
            state["asking"] = False

    def on_closing() -> bool:
        # 이 함수는 창 스레드에서 돌아 여기서 바로 물으면 Qt 가 멈춘다. 닫기를 취소하고 다른 스레드에서 묻는다.
        message = "" if state["ok"] else busy()
        if not message:
            return True
        if not state["asking"]:
            state["asking"] = True
            threading.Thread(target=ask, args=(message,), daemon=True).start()
        return False

    win.events.closing += on_closing
    _window = win
    try:
        webview.start(gui="qt" if sys.platform.startswith("linux") else None)
    finally:
        _window = None


def has_dialogs() -> bool:
    """파일 대화상자를 창(Qt)으로 열지. 윈도우는 tkinter 도 윈도우 기본 대화상자를 여므로 그대로 쓴다."""
    return _window is not None and sys.platform != "win32"


def ask_paths(kind: str) -> list[str]:
    """파일(kind='file', 한 번에 여러 개) 또는 폴더(kind='dir', 취소할 때까지 하나씩)를 고른다."""
    import webview

    if kind == "dir":
        got = []
        while one := _window.create_file_dialog(webview.FileDialog.FOLDER, directory=got[-1] if got else ""):
            got += one
    else:
        exts = "*.zip;*.cbz;*.webp;*.jpg;*.jpeg;*.png"
        got = _window.create_file_dialog(webview.FileDialog.OPEN, allow_multiple=True, file_types=(
            f"만화 압축 이미지 ({exts})", "모든 파일 (*.*)"))
    return [p for p in (got or []) if p]
