"""터미널 없이 두 번 눌러 Skaldi 창을 여는 바로가기를 만든다.

  uv run python scripts/make_shortcut.py

  윈도우: 바탕 화면에 Skaldi.lnk
  리눅스: 앱 목록에 Skaldi (~/.local/share/applications/skaldi.desktop)
프로젝트 폴더를 옮기면 다시 만들어야 한다. 바로가기로 연 창의 출력은 윈도우에서는 logs/gui.log 에 남는다.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUI = ROOT / "gui.py"

_PS = r'''
$dir = [Environment]::GetFolderPath("Desktop")
$path = Join-Path $dir "Skaldi.lnk"
$s = (New-Object -ComObject WScript.Shell).CreateShortcut($path)
$s.TargetPath = $env:SK_EXE
$s.Arguments = '"' + $env:SK_GUI + '"'
$s.WorkingDirectory = $env:SK_ROOT
$s.Description = "Skaldi"
$s.Save()
'''


def windows() -> str:
    exe = Path(sys.base_prefix) / "pythonw.exe"      # .venv 의 것은 콘솔 창이 뜬다(launch.pyw 설명 참고)
    subprocess.run(["powershell", "-NoProfile", "-Command", _PS], check=True,
                   env={**os.environ, "SK_EXE": str(exe), "SK_GUI": str(ROOT / "scripts" / "launch.pyw"), "SK_ROOT": str(ROOT)})
    return "바탕 화면의 Skaldi"


def linux() -> str:
    def quote(p: str) -> str:
        # Exec 안의 따옴표 문자열 규칙: \ " ` $ 는 \ 로, % 는 %% 로 적는다. 값 전체에서 \ 는 한 번 더 겹친다
        for c in '\\"`$':
            p = p.replace(c, "\\" + c)
        return '"' + p.replace("%", "%%").replace("\\", "\\\\") + '"'

    path = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "applications/skaldi.desktop"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[Desktop Entry]\nType=Application\nName=Skaldi\nComment=일본어 만화 → 한국어 식자\n"
                    f"Exec={quote(sys.executable)} {quote(str(GUI))}\nPath={ROOT}\n"
                    "Terminal=false\nCategories=Graphics;\n", encoding="utf-8")
    return f"앱 목록의 Skaldi ({path})"


def main() -> int:
    if sys.platform == "win32":
        made = windows()
    elif sys.platform.startswith("linux"):
        made = linux()
    else:
        print("윈도우와 리눅스만 지원합니다.")
        return 1
    print(f"바로가기를 만들었습니다: {made}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
