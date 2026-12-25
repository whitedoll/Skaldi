"""콘솔 창 없이 GUI 를 띄운다. 윈도우 바로가기(make_shortcut.py)가 부른다.

uv 가 만든 .venv/Scripts/pythonw.exe 는 콘솔용 실행 파일이라 검은 창이 함께 뜬다. 그래서 바로가기는 uv 의 원본
pythonw.exe 로 이 파일을 열고, 여기서 .venv 의 python 을 콘솔 없이 띄운다. 출력은 logs/gui.log 에 남긴다.
"""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

log = ROOT / "logs" / "gui.log"
log.parent.mkdir(parents=True, exist_ok=True)
with open(log, "w", encoding="utf-8") as f:
    subprocess.Popen([str(ROOT / ".venv" / "Scripts" / "python.exe"), "-u", "gui.py"], cwd=str(ROOT),
                     stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                     env={**os.environ, "PYTHONIOENCODING": "utf-8"}, creationflags=subprocess.CREATE_NO_WINDOW)
