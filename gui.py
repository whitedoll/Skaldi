"""검수·실행 GUI (gradio).

  uv run python gui.py            # 독립 창으로 연다
  uv run python gui.py --browser  # 예전처럼 브라우저로 연다 (http://127.0.0.1:7860)
  uv run python gui.py --port 7870

탭 1 실행: 폴더·zip 을 여러 개 골라 파이프라인으로 처리
           (skaldi CLI 를 자식 프로세스로 한 번만 띄우고, 로그와 진행 막대를 실시간 표시)
           '예약'은 같은 설정을 정한 시각(밤 등)에 순서대로 돌린다. Claude 한도에 걸리면 풀릴 때까지 기다렸다 이어서 한다
탭 2 내보내기: 렌더 결과만 zip·폴더로 뽑기
탭 3 검수: 페이지별 원본/결과 보기, 번역문·분류·그리기 여부를 표에서 고친 뒤 저장하고 다시 그리기
탭 4 단어집: 원문 낱말마다 번역을 고정하기(glossary.yaml 의 terms)
탭 5 설정: config.yaml 을 고쳐 저장하기
"""
from __future__ import annotations

import argparse
import atexit
import html
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
from PIL import Image

from skaldi.config import ROOT, check_text, load_config
from skaldi.export import export_result, list_works, renderers_in
from skaldi.page import Page
from skaldi.pipeline import MANUAL_NOTE, Pipeline
from skaldi.providers import CLAUDE_MODELS, installed, list_models
from skaldi import schedule, window
from skaldi.terms import Term, _words, check_terms, parse_terms, save_terms
from skaldi.runner import SPEC_KEYS, estimate_spec, kill_all, run_job

CFG = load_config()
DEFAULT_OUT = CFG.abs(CFG.paths.output)
OUT = DEFAULT_OUT          # 현재 저장 폴더. 실행 탭에서 바꾸면 검수 탭도 이 폴더를 본다


def set_out(path: str) -> Path:
    """저장 폴더를 바꾼다. 비우면 config 의 paths.output 으로 되돌린다."""
    global OUT
    OUT = Path(path.strip().strip(chr(34))).expanduser() if path.strip() else DEFAULT_OUT
    return OUT
COLS = ["id", "order", "category", "render", "text_ja", "text_ko", "needs_review", "style", "notes"]
CATEGORIES = ["dialogue", "narration", "label", "sfx", "filler", "unknown"]
UPLOADS = CFG.abs(Path("input"))
IMAGE_SUFFIXES = {".webp", ".jpg", ".jpeg", ".png", ".bmp"}


ARCHIVE_SUFFIXES = {".zip", ".cbz"}


# ---------------------------------------------------------------- 경로 선택
# tkinter 대화상자는 메인 스레드에서만 열 수 있는데 gradio 콜백은 작업 스레드에서 돈다.
# 그래서 대화상자 전용 프로세스를 하나 띄워 두고(상주), 요청을 한 줄씩 주고받는다.
# 클릭마다 새로 띄우면 매번 0.4초가 기동에 쓰이고, 그 사이 눌린 클릭이 밀려 안 열린 것처럼 보인다.
# 응답은 탭으로 이어 붙인 여러 경로다 (윈도 경로에는 탭이 들어갈 수 없다).
_PICKER = r'''
import sys, tkinter as tk
from tkinter import filedialog

# 경로에 일본어가 섞이면 기본 출력 인코딩(cp949)으로는 쓸 수 없어 프로세스가 죽는다.
# 그러면 부모는 빈 줄을 받고 "선택이 안 된" 것처럼 보이므로, UTF-8 바이트로 직접 쓴다.
def emit(text):
    sys.stdout.buffer.write(text.encode("utf-8") + b"\n")
    sys.stdout.buffer.flush()

FILETYPES = [("만화 압축·이미지", "*.zip *.cbz *.webp *.jpg *.jpeg *.png"),
             ("압축 파일", "*.zip *.cbz"), ("이미지", "*.webp *.jpg *.jpeg *.png"), ("모든 파일", "*.*")]
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)

def refocus():
    # 앞선 대화상자의 잔여 이벤트를 처리하고 포커스를 되찾는다.
    # (특히 폴더 대화상자 다음에 이걸 안 하면 다음 창이 뒤에 숨거나 안 열린다)
    root.update()
    root.deiconify(); root.lift(); root.focus_force(); root.withdraw()

emit("ready")

for raw in sys.stdin.buffer:
    kind = raw.decode("utf-8", "replace").strip()
    if not kind:
        continue
    if kind == "quit":
        break
    refocus()
    picked = []
    try:
        if kind == "dir":
            # 폴더 대화상자는 여러 개를 한 번에 고를 수 없으므로, 취소를 누를 때까지 반복해서 연다.
            while True:
                title = "폴더 추가 선택 (취소하면 마침)" if picked else "페이지 이미지 폴더 선택"
                p = filedialog.askdirectory(parent=root, title=title)
                if not p:
                    break
                picked.append(p)
                refocus()
        else:
            picked = list(filedialog.askopenfilenames(
                parent=root, title="zip/cbz 또는 이미지 선택 (여러 개 가능)", filetypes=FILETYPES))
    except Exception:
        picked = []
    root.update()
    emit("\t".join(picked))
'''

_picker_proc: subprocess.Popen | None = None
_picker_lock = threading.Lock()


def _picker() -> subprocess.Popen:
    """상주 대화상자 프로세스. 없거나 죽었으면 새로 띄운다."""
    global _picker_proc
    if _picker_proc is None or _picker_proc.poll() is not None:
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        _picker_proc = subprocess.Popen(
            [sys.executable, "-c", _PICKER], cwd=str(ROOT), env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        _picker_proc.stdout.readline()          # "ready"
    return _picker_proc


def warm_picker() -> None:
    """앱 시작 때 미리 띄워 첫 클릭도 즉시 열리게 한다."""
    try:
        _picker()
    except Exception:  # noqa: BLE001
        pass


@atexit.register
def _close_picker() -> None:
    proc = _picker_proc
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.stdin.write("quit\n")
        proc.stdin.flush()
        proc.wait(timeout=3)
    except Exception:  # noqa: BLE001
        proc.kill()


def _ask(kind: str) -> list[str]:
    """상주 프로세스에 요청 한 번. 프로세스가 죽어 있었으면 한 번 다시 띄워 재시도한다."""
    if window.has_dialogs():
        return window.ask_paths(kind)
    for attempt in (1, 2):
        proc = _picker()
        try:
            proc.stdin.write(kind + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
        except (OSError, ValueError):
            line = ""
        if line:
            return [p for p in line.rstrip("\r\n").split("\t") if p]
        if attempt == 1:                        # 죽은 프로세스였다면 새로 띄워 한 번 더
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
            globals()["_picker_proc"] = None
    return []


def split_paths(text: str) -> list[str]:
    """입력창(한 줄에 하나)을 경로 목록으로. 붙여 넣을 때 따라오는 따옴표는 떼어 낸다."""
    return [ln.strip().strip('"') for ln in (text or "").splitlines() if ln.strip()]


def add_paths(current: str, new: list[str]) -> str:
    """이미 목록에 있는 경로는 건너뛰고 뒤에 덧붙인다."""
    paths = split_paths(current)
    have = {os.path.normcase(p) for p in paths}      # 윈도우만 대소문자를 가리지 않는다
    for p in new:
        if os.path.normcase(p) not in have:
            paths.append(p)
            have.add(os.path.normcase(p))
    return "\n".join(paths)


def pick_paths(kind: str, current: str) -> str:
    """네이티브 대화상자로 파일(kind='file') 또는 폴더(kind='dir')를 고른다. 여러 개 선택 가능.
    고른 결과는 현재 목록 뒤에 덧붙는다. 취소하면 목록은 그대로."""
    if not _picker_lock.acquire(blocking=False):
        gr.Info("대화상자가 이미 열려 있습니다. 그 창에서 고르거나 닫아 주세요.")
        return current
    try:
        picked = _ask(kind)
    except Exception as e:  # noqa: BLE001
        gr.Warning(f"파일 대화상자를 열지 못했습니다: {e}")
        return current
    finally:
        _picker_lock.release()
    if not picked:
        return current
    # 이미지 낱장을 골랐으면 그것이 든 폴더를 대상으로 삼는다 (파이프라인 입력 단위가 폴더·압축이므로)
    resolved: list[str] = []
    folded = False
    for raw in picked:
        p = Path(raw)
        if p.suffix.lower() in IMAGE_SUFFIXES:
            resolved.append(str(p.parent))
            folded = True
        else:
            resolved.append(str(p))
    if folded:
        gr.Info("이미지는 그것이 든 폴더를 입력으로 잡았습니다.")
    updated = add_paths(current, resolved)
    gr.Info(f"{len(split_paths(updated))}개 입력이 목록에 있습니다.")
    return updated


def pick_out(current: str) -> str:
    """저장 폴더 하나를 고른다. 취소하면 지금 값 유지. (pick_paths 는 목록에 덧붙이므로 따로 둔다)"""
    if not _picker_lock.acquire(blocking=False):
        gr.Info("대화상자가 이미 열려 있습니다.")
        return current
    try:
        picked = _ask("dir")
    except Exception as e:  # noqa: BLE001
        gr.Warning(f"파일 대화상자를 열지 못했습니다: {e}")
        return current
    finally:
        _picker_lock.release()
    return picked[0] if picked else current


def accept_upload(files, current: str) -> str:
    """브라우저 업로드(원격 접속용). zip/cbz 는 각각 input/ 으로 복사하고, 이미지 여러 장은 input/<시각>/ 에 모은다."""
    if not files:
        return current
    paths = [Path(f if isinstance(f, str) else f.name) for f in files]
    UPLOADS.mkdir(parents=True, exist_ok=True)
    added: list[str] = []
    archives = [p for p in paths if p.suffix.lower() in ARCHIVE_SUFFIXES]
    for a in archives:
        dest = UPLOADS / a.name
        shutil.copy2(a, dest)
        added.append(str(dest))
    images = [p for p in paths if p.suffix.lower() in IMAGE_SUFFIXES]
    if images:
        folder = UPLOADS / datetime.now().strftime("upload_%Y%m%d_%H%M%S")
        folder.mkdir(parents=True, exist_ok=True)
        for p in images:
            shutil.copy2(p, folder / p.name)
        added.append(str(folder))
    if added:
        gr.Info(f"압축 {len(archives)}개 · 이미지 {len(images)}장을 올렸습니다.")
    return add_paths(current, added)


# ---------------------------------------------------------------- 진행 막대
def fmt_time(sec: float) -> str:
    sec = int(max(0, sec))
    if sec < 60:
        return f"{sec}초"
    if sec < 3600:
        return f"{sec // 60}분 {sec % 60}초"
    return f"{sec // 3600}시간 {sec % 3600 // 60}분"


# gradio 의 HTML 컴포넌트는 .prose(max-width:65ch) 안에 들어가서 자식 div 폭이 65ch 로 잘린다.
# 막대가 화면 폭을 다 쓰도록 이 요소들에는 max-width 를 풀어 준다.
FULL = "max-width:none;width:100%"


def _bar(label: str, frac: float, right: str, color: str) -> str:
    pct = max(0.0, min(1.0, frac)) * 100
    return (
        f'<div style="{FULL};margin:6px 0 10px">'
        f'<div style="{FULL};display:flex;justify-content:space-between;font-size:13px;margin-bottom:4px;opacity:.9">'
        f'<span>{label}</span><span style="opacity:.75">{right}</span></div>'
        f'<div style="{FULL};height:14px;border-radius:7px;background:rgba(128,128,128,.22);overflow:hidden">'
        # CSS transition 은 쓰지 않는다. 브라우저가 탭을 백그라운드로 돌리면 전환이 멈춘 채로 남아
        # 막대 길이가 실제 값과 어긋난다. 갱신이 잦으므로 애니메이션 없이도 충분히 부드럽다.
        f'<div style="max-width:none;height:100%;width:{pct:.1f}%;background:{color};'
        'border-radius:7px"></div></div></div>'
    )


def progress_html(st: dict) -> str:
    """실행 상태 dict 로 전체·현재 진행 막대 두 개를 그린다."""
    jobs = max(1, st.get("jobs_total", 1))
    pages = st.get("pages_total", 0)
    page_frac = (st.get("page_index", 0) / pages) if pages else 0.0
    overall = min(1.0, (st.get("job_index", 0) + page_frac) / jobs)
    if st.get("finished"):
        overall = 1.0

    elapsed = time.time() - st["t0"]
    right = f"경과 {fmt_time(elapsed)}"
    if 0.02 < overall < 1.0:
        right += f" · 남은 시간 약 {fmt_time(elapsed / overall - elapsed)}"

    done_jobs = jobs if st.get("finished") else min(jobs, st.get("job_index", 0))
    head = f"<b>전체 진행</b> &nbsp;{done_jobs}/{jobs} 작업 · {overall * 100:.0f}%"
    out = [_bar(head, overall, right, "linear-gradient(90deg,#f97316,#fbbf24)")]

    if st.get("waiting_until") and not st.get("finished"):
        left = st["waiting_until"] - time.time()
        when = time.strftime("%m-%d %H:%M", time.localtime(st["waiting_until"]))
        out.append(_bar(f"<b>⏳ AI 한도 대기</b> &nbsp;{when} 에 남은 AI 작업을 이어서 합니다",
                        0.0, f"{fmt_time(left)} 남음", "#a855f7"))
        return "".join(out)

    if st.get("finished"):
        note = st.get("note", "완료")
        out.append(f'<div style="max-width:none;font-size:13px;opacity:.85">{html.escape(note)}</div>')
        return "".join(out)

    job = st.get("job_name") or "준비 중"
    if pages:
        idx = st.get("page_index", 0)
        sub = f'<b>{html.escape(job)}</b> &nbsp;{idx + 1}/{pages} 장 · {(idx + 1) / pages * 100:.0f}%'
        right2 = html.escape(st.get("stage", ""))
        per = st.get("per_page")               # 장당 평균(초). 한 장이라도 끝나야 생긴다
        if per:
            right2 += f" · 장당 {fmt_time(per)}"
            left_pages = pages - idx - 1
            if left_pages > 0:
                right2 += f" · 이 작업 {fmt_time(per * left_pages)} 남음"
        out.append(_bar(sub, (idx + 1) / pages, right2, "linear-gradient(90deg,#3b82f6,#22d3ee)"))
        # 지금 처리 중인 파일 이름을 한 줄로 크게 (여러 장을 돌릴 때 어디까지 갔는지 바로 보이게)
        name = st.get("page_name", "")
        if name:
            out.append('<div style="max-width:none;font-size:13px;margin-top:-4px;opacity:.9">'
                       f'처리 중: <b>{html.escape(name)}</b></div>')
    else:
        out.append(f'<div style="max-width:none;font-size:13px;opacity:.85"><b>{html.escape(job)}</b> · '
                   f'{html.escape(st.get("stage", "모델 로드 중..."))}</div>')
    return "".join(out)


def idle_html(msg: str = "실행을 누르면 여기에 진행 상황이 표시됩니다.") -> str:
    return f'<div style="max-width:none;font-size:13px;opacity:.7;padding:6px 0">{html.escape(msg)}</div>'


# ---------------------------------------------------------------- 실행 탭
SEND_CHOICES = [("글자만 (의심되는 곳만 글자 조각)", "text"), ("페이지 그림도", "page"),
                ("자동 (Claude 는 페이지 그림, 다른 CLI 는 글자만)", "auto")]


def config_toggles(config_name: str) -> tuple[bool, str, bool, bool, int, bool, str, bool, str, bool]:
    """설정 파일의 (AI 대사검수, 검수 모델, 표지 다시 그리기, 효과음·신음 번역, 식자 횟수, 손글씨 로컬, 검수에 보내는 것, 한 권 대사 다듬기만, 번역 모델, 말이 안 되는 소리 원본 두기). 체크박스 처음 값으로 쓴다."""
    try:
        c = load_config(ROOT / (config_name or "config.yaml"))
    except Exception:  # noqa: BLE001  (깨진 설정 파일이라도 화면은 뜨게)
        return False, "sonnet", False, False, 1, True, "text", False, "local", True
    return (c.review.enabled, c.review.model or "sonnet", c.cover.enabled, c.review.extras,
            max(1, c.review.letter_rounds), c.review.letter_backend == "local", c.review.send, c.review.polish_only,
            c.llm.external_model or "local", c.translate.keep_nonsense)


def local_choice() -> tuple[str, str]:
    """'번역 모델' 목록의 로컬 항목."""
    c = CFG.llm
    name = f"Gemini API · {c.gemini_model}" if c.backend == "gemini" else f"내 PC · {c.translate_model.rsplit('/', 1)[-1]}"
    return name, "local"


def model_choices():
    """'검수 모델'·'번역 모델' 목록을 깔린 CLI 에 물어 채운다(약 5초). 화면이 뜬 뒤 따로 부른다."""
    found = list_models(CFG)
    usable = found if "claude" in installed(CFG) else [m for m in found if m[1] not in CLAUDE_MODELS]
    return gr.update(choices=found), gr.update(choices=[local_choice(), *usable])


def letter_model_name() -> str:
    """손글씨를 그리는 로컬 모델 이름(화면 표시용, 배포처 앞부분은 뗀다)."""
    return CFG.review.letter_local_model.rsplit("/", 1)[-1]


def letter_info() -> str:
    return (f"내 GPU 의 {letter_model_name()} 이(가) 그린다(쪽당 약 8초, Claude 사용량 없음). 실패하거나 "
            "큰 글씨가 있는 장만 Claude 가 그리고, 검수를 껐거나 글자만 보내면 모두 로컬로 그린다. 끄면 모두 Claude 가 "
            "그린다(페이지 그림을 보내는 검수를 켰을 때만)")


# ---------------------------------------------------------------- 단어집 탭
TERM_COLS = ["사용", "원문 (쉼표로 여러 개)", "번역", "고칠 표기", "무시할 원문", "메모"]
TERMS_BACKUP = ROOT / "logs" / "glossary.yaml.bak"


def _terms_path() -> Path:
    return CFG.abs(CFG.paths.glossary)


def _term_rows(terms: list[Term]) -> list[list]:
    return [[t.on, ", ".join(t.ja), t.ko, ", ".join(t.wrong), ", ".join(t.skip), t.memo] for t in terms]


def _file_rows() -> list[list]:
    import yaml

    path = _terms_path()
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    return _term_rows(parse_terms((data or {}).get("terms")))


def read_terms():
    """(표, 불러온 표, 안내)"""
    try:
        rows = _file_rows()
    except Exception as e:  # noqa: BLE001  손으로 고치다 틀린 파일이어도 화면은 떠야 한다
        return gr.skip(), None, f"glossary.yaml 을 읽지 못했습니다: {e}"
    return rows, rows, f"낱말 {len(rows)}개를 읽었습니다"


def _table_rows(rows) -> list[list]:
    """화면 표를 [[사용, 원문, …]] 로. 빈 칸은 빈 글로 바꾸고 다 빈 줄은 뺀다."""
    out = []
    for row in rows or []:
        cells = ["" if c is None or c != c else str(c).strip() for c in [*row, *[""] * len(TERM_COLS)][:len(TERM_COLS)]]
        if any(cells[1:]):
            out.append([cells[0].lower() not in ("false", "0", "no"), *cells[1:]])
    return out


def add_term(rows, ja: str, ko: str):
    """(표, 원문 칸, 번역 칸, 안내). 새 낱말을 표 맨 위에 넣는다."""
    if not _words(ja) or not ko.strip():
        return gr.skip(), ja, ko, "원문과 번역을 모두 적으세요"
    return ([[True, ", ".join(_words(ja)), ko.strip(), "", "", ""], *_table_rows(rows)], "", "",
            "표에 넣었습니다. 저장을 눌러야 적용됩니다")


def save_term_table(rows, loaded):
    """표를 검사해 glossary.yaml 에 저장한다. 돌려주는 값: 표, 불러온 표, 안내."""
    rows = _table_rows(rows)
    half = [r[1] or r[2] for r in rows if not (_words(r[1]) and r[2])]
    if half:
        return gr.skip(), gr.skip(), "저장하지 않았습니다. 원문과 번역을 모두 적어야 합니다: " + ", ".join(half)
    terms = [Term(_words(ja), ko, _words(wrong), _words(skip), memo, on) for on, ja, ko, wrong, skip, memo in rows]
    errors = check_terms(terms)
    if errors:
        return gr.skip(), gr.skip(), "저장하지 않았습니다.\n" + "\n".join(errors)
    try:
        if _file_rows() != loaded:
            return gr.skip(), gr.skip(), ("저장하지 않았습니다. 그사이 다른 곳에서 glossary.yaml 이 바뀌었습니다. "
                                          "'파일에서 다시 읽기'를 누른 뒤 다시 고치세요.")
        save_terms(_terms_path(), terms, TERMS_BACKUP)
    except Exception as e:  # noqa: BLE001
        return gr.skip(), gr.skip(), f"저장하지 못했습니다: {e}"
    rows = _term_rows(terms)
    return rows, rows, f"낱말 {len(rows)}개를 저장했습니다. 다음 실행부터 적용됩니다(지금 도는 작업은 그대로)."


# ---------------------------------------------------------------- 설정 탭
CONFIG_PATH = ROOT / "config.yaml"
CONFIG_BACKUP = ROOT / "logs" / "config.yaml.bak"


def read_config():
    """(편집창, 불러온 원문, 안내)"""
    text = CONFIG_PATH.read_text(encoding="utf-8")
    return text, text, "파일에서 읽었습니다"


def save_config(text: str, loaded: str):
    """편집한 글을 검사해 config.yaml 에 저장하고, 실행 탭의 체크박스를 새 값으로 맞춘다.
    돌려주는 값: 불러온 원문, 안내, 저장 폴더, 손글씨 체크박스 설명, 이어서 config_toggles 의 값들."""
    global CFG, DEFAULT_OUT, OUT
    keep = [gr.skip()] * (2 + len(config_toggles("config.yaml")))
    error, unknown = check_text(text)
    if error:
        return gr.skip(), f"저장하지 않았습니다. {error}", *keep
    raw = CONFIG_PATH.read_bytes()
    now = raw.decode("utf-8").replace("\r\n", "\n")
    if now != loaded:
        return (gr.skip(), "저장하지 않았습니다. 그사이 다른 곳에서 config.yaml 이 바뀌었습니다. 고친 내용을 복사해 두고 "
                "'파일에서 다시 읽기'를 누른 뒤 다시 고치세요.", *keep)
    text = text.replace("\r\n", "\n").rstrip("\n") + "\n"
    CONFIG_BACKUP.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_BACKUP.write_bytes(raw)
    tmp = CONFIG_PATH.with_name("config.yaml.tmp")
    tmp.write_bytes((text.replace("\n", "\r\n") if b"\r\n" in raw else text).encode("utf-8"))
    tmp.replace(CONFIG_PATH)

    CFG = load_config()
    old, DEFAULT_OUT = DEFAULT_OUT, CFG.abs(CFG.paths.output)
    moved = old != DEFAULT_OUT and OUT == old
    if moved:
        OUT = DEFAULT_OUT
    note = "저장했습니다. 다음 실행부터 적용됩니다(지금 도는 작업은 그대로). 실행 탭의 체크박스도 이 파일의 값으로 맞췄습니다."
    if unknown:
        note += "\n주의: 모르는 항목이라 무시됩니다(오타인지 확인하세요): " + ", ".join(unknown)
    return (text, note, str(DEFAULT_OUT) if moved else gr.skip(), gr.update(info=letter_info()),
            *config_toggles("config.yaml"))


def run_pipeline(*values):
    """skaldi CLI 를 자식 프로세스로 실행하고 로그·진행도를 실시간으로 흘려보낸다(runner.run_job).

    입력이 여러 개여도 프로세스는 하나만 띄운다(모델을 한 번만 로드하기 위해). 값 순서는 runner.SPEC_KEYS.
    예약 실행이 도는 중이면 GPU 를 나눠 쓰지 않도록 시작하지 않는다."""
    spec = dict(zip(SPEC_KEYS, values))
    if not schedule.RUN_LOCK.acquire(blocking=False):
        yield idle_html("예약 작업(또는 다른 실행)이 도는 중이라 시작하지 않았습니다. 아래 예약 목록을 보세요."), ""
        return
    try:
        set_out(spec.get("out_root") or "")      # 검수 탭이 같은 폴더를 보도록
        for st, log in run_job(spec):
            yield progress_html(st), log
    finally:
        schedule.RUN_LOCK.release()


# ---------------------------------------------------------------- 예약
def _spec_from(values) -> dict:
    return dict(zip(SPEC_KEYS, values))


def estimate_text(*values) -> str:
    try:
        return estimate_spec(_spec_from(values))["text"]
    except Exception as e:  # noqa: BLE001
        return f"어림 실패: {e}"


def add_schedule(when: str, until: str, *values):
    """지금 화면의 입력·설정을 그대로 예약 목록에 넣는다."""
    spec = _spec_from(values)
    targets = split_paths(spec.get("paths_text", ""))
    missing = [p for p in targets if not Path(p).exists()]
    if not targets:
        return "입력 경로가 없습니다. zip/폴더를 골라 주세요.", schedule.rows()
    if missing:
        return "경로가 없습니다: " + ", ".join(missing), schedule.rows()
    try:
        at, end = schedule.parse_window(when, until)
    except ValueError as e:
        return str(e), schedule.rows()
    try:
        est = estimate_spec(spec)
        short = (f"${est['usd']:.2f} · {est['pct']:.0f}%p" if est["usd"] else "Claude 안 씀")
        detail = est["text"]
    except Exception:  # noqa: BLE001
        short, detail = "", ""
    job = schedule.add(spec, at, short, until=end, start=when)
    span = (f"{at:%m-%d %H:%M}~{end:%H:%M} 시간대(끝 시각 전에 시작한 건은 넘겨도 끝까지 돌고, 시작 못 하면 다음 날로 미룸)"
            if end else f"{at:%m-%d %H:%M} 에 시작")
    return (f"예약했습니다 [{job['id']}] {span} · {len(targets)}개 입력\n{detail}\n"
            "GUI 를 켜 둔 채로 두세요(예약이 남아 있는 동안 PC 가 절전으로 들어가지 않게 막습니다)."), schedule.rows()


def cancel_schedule(job_id: str):
    job_id = (job_id or "").strip()
    if not job_id:
        return "취소할 예약 id 를 적으세요(표의 첫 칸)", schedule.rows()
    return schedule.cancel(job_id), schedule.rows()


def clear_schedule():
    schedule.clear_finished()
    return "끝난 예약을 목록에서 지웠습니다", schedule.rows()


def poll_schedule():
    """타이머: 예약 목록과, 지금 도는 예약의 진행 막대·로그."""
    lv = schedule.live()
    if lv.get("st"):
        return schedule.rows(), progress_html(lv["st"]), lv.get("log", "")
    return schedule.rows(), idle_html("도는 예약이 없습니다."), ""


# ---------------------------------------------------------------- 내보내기
def refresh_works():
    """저장 폴더 안의 작업 목록을 다시 읽는다."""
    works = list_works(OUT)
    return gr.update(choices=works, value=works[0] if works else None)


def work_renderers(work: str):
    rs = renderers_in(OUT / work) if work else []
    return gr.update(choices=rs, value=rs[0] if rs else None)


def do_export(work: str, renderer: str, as_zip: str, dest_dir: str) -> str:
    """고른 작업의 렌더 결과만 zip 또는 폴더로 내보낸다."""
    if not work or not renderer:
        return "작업과 렌더러를 고르세요. (목록이 비어 있으면 '작업 목록 새로고침')"
    src = OUT / work
    root = Path(dest_dir.strip().strip(chr(34))) if dest_dir.strip() else OUT
    zipped = as_zip.startswith("zip")
    dest = root / (work + (".zip" if zipped else "_결과"))
    try:
        made = export_result(src, renderer, dest, as_zip=zipped)
    except Exception as e:  # noqa: BLE001
        return f"내보내기 실패: {e}"
    if zipped:
        return f"저장했습니다: {made}  ({made.stat().st_size / 1e6:.1f}MB)"
    return f"저장했습니다: {made}  ({len(list(made.rglob('*')))}개 파일)"


# ---------------------------------------------------------------- 검수 탭
def list_pages() -> list[str]:
    """output/json/*.json 과 output/<zip>/json/*.json 을 모두 나열 (output 기준 상대 경로)."""
    items: list[str] = []
    if not OUT.exists():
        return items
    for jp in sorted(OUT.glob("json/*.json")) + sorted(OUT.glob("*/json/*.json")):
        items.append(str(jp.relative_to(OUT)).replace("\\", "/"))
    return items


def _paths(rel: str) -> tuple[Path, Path, Path]:
    """(json 경로, 출력 폴더, 원본 이미지 경로)"""
    jp = OUT / rel
    out_dir = jp.parent.parent
    page = Page.load(jp)
    src = Path(page.source)
    if not src.is_absolute():
        src = ROOT / src
    return jp, out_dir, src


def load_page(rel: str, renderer: str):
    if not rel:
        return None, None, [], ""
    jp, out_dir, src = _paths(rel)
    page = Page.load(jp)
    rendered = out_dir / renderer / src.name
    rows = [[r.id, r.order, r.category, r.render, r.text_ja, r.text_ko, r.needs_review, r.style, r.notes]
            for r in page.ordered()]
    warn = "\n".join(page.warnings)
    orig = Image.open(src).convert("RGB") if src.exists() else None
    out = Image.open(rendered).convert("RGB") if rendered.exists() else None
    return orig, out, rows, warn


def save_and_render(rel: str, renderer: str, rows):
    if not rel:
        return None, "페이지를 선택하세요"
    jp, out_dir, src = _paths(rel)
    page = Page.load(jp)
    by_id = {r.id: r for r in page.regions}
    # gradio Dataframe 은 list[list] 또는 DataFrame 으로 온다
    try:
        rows = rows.values.tolist()  # pandas
    except AttributeError:
        pass
    for row in rows:
        try:
            rid = int(row[0])
        except (TypeError, ValueError):
            continue
        r = by_id.get(rid)
        if r is None:
            continue
        cat = str(row[2]).strip()
        if cat in CATEGORIES:
            r.category = cat  # type: ignore[assignment]
        before = r.render
        r.render = str(row[3]).strip().lower() in ("true", "1", "yes", "y", "✓")
        if r.category == "label" and r.render != before:
            r.notes = MANUAL_NOTE           # 라벨 규칙(표지 제외 등)이 다음 실행에서 되돌리지 않게
        r.text_ko = str(row[5]) if row[5] is not None else ""
        r.needs_review = str(row[6]).strip().lower() in ("true", "1", "yes", "y")
        st = str(row[7]).strip()
        if st in ("gothic", "mincho", "hand"):
            r.style = st
        # 그리기 여부에 맞춰 지우기 방식도 맞춘다
        if not r.render:
            r.erase = "none"
        elif r.erase == "none":
            r.erase = "white" if r.kind == "bubble_text" else "lama"
    page.save(jp)
    pipe = Pipeline(CFG, out_dir=out_dir)
    try:
        outs = pipe.render(src, page, [renderer], force=True)
    finally:
        pipe.close()
    page.save(jp)
    rendered = outs.get(renderer)
    img = Image.open(rendered).convert("RGB") if rendered and Path(rendered).exists() else None
    return img, "저장하고 다시 그렸습니다: " + (str(rendered) if rendered else "(실패)") + (
        ("\n" + "\n".join(page.warnings)) if page.warnings else "")


def build() -> gr.Blocks:
    with gr.Blocks(title="Skaldi") as demo:
        gr.Markdown("## Skaldi — 일본어 만화 → 한국어 식자")
        with gr.Tab("실행"):
            with gr.Row():
                path = gr.Textbox(label="입력 목록 (한 줄에 하나: 폴더 또는 zip/cbz)", scale=6, lines=4, max_lines=12,
                                  placeholder="G:\\manga_transimage\\samples\nG:\\manga\\book1.zip\nG:\\manga\\book2.zip")
                with gr.Column(scale=1, min_width=160):
                    file_btn = gr.Button("📦 zip/파일 선택")
                    dir_btn = gr.Button("📁 폴더 선택")
                    clear_btn = gr.Button("🗑 목록 비우기")
            gr.Markdown("<sub>파일 대화상자에서는 Ctrl·Shift 로 여러 개를 한 번에 고를 수 있고, "
                        "폴더는 취소를 누를 때까지 반복해서 물어봅니다. 목록 순서대로 처리합니다.</sub>")
            with gr.Row():
                out_box = gr.Textbox(label="저장 폴더", scale=6, value=str(DEFAULT_OUT), lines=1, max_lines=1,
                                     info="입력마다 이 폴더 안에 <이름>_ko 로 저장된다. 비우면 config 의 paths.output")
                out_btn = gr.Button("📂 저장 폴더 선택", scale=1)
            with gr.Accordion("브라우저에서 올리기 (다른 기기에서 접속할 때)", open=False):
                up = gr.File(label="zip/cbz 여러 개 또는 이미지 여러 장", file_count="multiple",
                             file_types=[".zip", ".cbz", ".webp", ".jpg", ".jpeg", ".png"])
            with gr.Row():
                cfg_name = gr.State("config.yaml")      # 설정 파일은 하나만 쓴다. 고치는 곳은 '설정' 탭
                renderer = gr.Dropdown(["pillow", "both", "pillow,anytext"], value="pillow", label="렌더러")
                force = gr.Checkbox(label="JSON이 있어도 다시 분석 (--force)")
                rerender = gr.Checkbox(label="JSON만으로 다시 그리기 (--rerender)",
                                       info="디버그를 켜고 돌려 둔 작업 폴더(<이름>_ko/json)가 있어야 한다")
            with gr.Row():
                debug_cb = gr.Checkbox(label="디버그: 작업 폴더·그림 남기기",
                                       info="<이름>_ko/ 에 src·json·clean 을 남기고 debug/ 에 글자 상자·말풍선 상자를 겹쳐 그린다. "
                                            "끄면 결과(zip 또는 이미지 폴더)만 남는다. 검수·내보내기 탭은 남긴 작업만 다룬다")
                zip_cb = gr.Checkbox(label="결과를 zip 으로", value=True,
                                     info="zip/cbz 입력은 원래부터 zip 으로 나온다. 폴더 입력도 zip 으로 만든다")
                front_cb = gr.Checkbox(label="표지·속표지 건너뛰기", value=True,
                                       info="로컬 모델이 앞 8장을 보고 만화가 시작하는 장을 찾는다. 그 앞은 원본을 그대로 둔다. "
                                            "끄면 앞장도 번역한다")
                wordless_cb = gr.Checkbox(label="대사 없는 뒷장 건너뛰기", value=True,
                                          info="책 절반 이후(wordless.after)에서 그림만·효과음만 있는 장은 "
                                               "번역·AI 대사검수 없이 원본을 둔다. 끄면 그런 장도 평소처럼 처리한다")
            _rv, _rm, _cv, _sx, _lr, _ll, _sd, _po, _tm, _kn = config_toggles("config.yaml")
            translate_dd = gr.Dropdown([local_choice()] + ([] if _tm == "local" else [_tm]), value=_tm,
                                       label="번역 모델 (내 PC · Claude · Codex · Antigravity)", allow_custom_value=True,
                                       info="이 PC 에 깔린 CLI 를 찾아 약 5초 뒤 목록에 넣는다(로그인 필요). 외부 모델을 고르면 Ollama 와 gemma4 가 "
                                            "없어도 되고, 대사 글이 그 회사로 전송되며 구독 사용량을 쓴다. 늘 쓰려면 설정 탭의 llm.external_model 에 적는다")
            with gr.Row():
                review_cb = gr.Checkbox(label="AI 대사검수 (번역·깔끔함)", value=_rv,
                                        info="그린 뒤 고른 검수 모델로 장마다 오역·판독 오류를 고치고 (페이지 그림을 보낼 때) 덜 지운 자국을 경고로 남긴다. "
                                             "끝에는 한 권 대사를 이어 읽고 말투·호칭·이름 표기를 맞춘다. "
                                             "페이지 그림까지 보내면 장당 약 30초·$0.08(sonnet, API 정가 기준)이고, 글자만 보내면 덜 든다. 로그에 장마다·합계 토큰과 금액이 찍힌다")
                polish_cb = gr.Checkbox(label="한 권 대사 다듬기만 (검수 없이)", value=_po,
                                        info="AI 대사검수를 끈 채로, 번역이 끝나면 한 권의 원문·번역 글을 옆의 검수 모델에 한 번 보내 "
                                             "말투·호칭·이름·흐름을 다듬는다(sonnet 으로 대사 835개에 약 $0.19). 그림은 보내지 않는다. "
                                             "AI 대사검수를 켜면 늘 하므로 이 값은 쓰이지 않는다")
                review_dd = gr.Dropdown([(f"Claude · {m}", m) for m in CLAUDE_MODELS]
                                        + ([] if _rm in CLAUDE_MODELS else [_rm]), value=_rm,
                                        label="검수 모델 (Claude · Codex · Antigravity)", allow_custom_value=True,
                                        info="Codex·Antigravity 모델은 화면이 뜨고 약 5초 뒤 목록에 들어온다(CLI 설치·로그인 필요). "
                                             "고른 회사로 대사가 전송된다. Claude 는 sonnet 이 싸고 빠르고 opus 는 약 2배 비용")
                send_dd = gr.Dropdown(SEND_CHOICES, value=_sd, label="검수에 보내는 것",
                                      info="글자만: 오역·말투·호칭·문맥만 고치고, 판독이 의심되는 곳은 그 글자 부분만 잘라 보낸다. "
                                           "글자 색·덜 지운 자국 확인은 하지 않는다. 표지는 이 값과 상관없이 글자 부분만 보낸다")
            with gr.Row():
                sfx_cb = gr.Checkbox(label="효과음·신음 손글씨 변환", value=_sx,
                                     info="원본으로 남긴 효과음·신음을 번역해 붓펜 손글씨로 다시 그린다. 검수를 꺼도 되고, 그때는 옆의 "
                                          "'손글씨를 로컬 모델로'를 켜야 한다(Claude 사용량 없음. 신음·외침만 그리고 もにゅ 같은 동작 소리는 "
                                          "원본을 둔다). 페이지 그림을 보내는 검수를 켜면 검수가 "
                                          "그릴 글자를 고르고 놓친 글자도 찾는다(그런 장은 약 $0.15 더 든다)")
                nonsense_cb = gr.Checkbox(label="말이 안 되는 소리는 원본 두기", value=_kn,
                                          info="한국어에 맞는 말이 없는 소리는 '응고갸' 처럼 적지 않고 원본 글자를 둔다. 끄면 소리 나는 대로 적는다. "
                                               "낼름·질퍽처럼 바꿀 말이 있는 소리는 이 값과 상관없이 바꾼다(sounds.yaml)")
                letter_dd = gr.Dropdown([1, 2, 3], value=_lr, label="손글씨 식자 횟수",
                                        info="그린 뒤 보여 주고 고치는 횟수. 1 이 기본, 2 부터 장마다 사용량이 약 2배")
                letter_local_cb = gr.Checkbox(label="손글씨를 로컬 모델로", value=_ll,
                                              info=letter_info())
            with gr.Row():
                cover_cb = gr.Checkbox(label="표지 제목 AI로 다시 그리기", value=_cv,
                                       info="글자 자리만 남긴 그림을 보낸다(표지 그림은 안 보냄). 첫 장의 일본어 제목 로고를 지우고 AI가 SVG 로 그린 한글 로고를 얹는다. "
                                            "모델은 설정의 cover.model 이고, sonnet 으로 약 $0.12(API 정가 기준)")
                resume_cb = gr.Checkbox(label="남은 AI 작업 이어서 하기", value=False,
                                        info="한도 때문에 못 한 검수·손글씨·표지만 다시 한다(5시간 한도가 풀린 뒤). "
                                             "같은 입력을 고르고 켜서 실행")
            with gr.Row():
                wait_cb = gr.Checkbox(label="한도에 걸리면 풀릴 때까지 기다렸다 이어서", value=True,
                                      info="Claude 5시간·주간 한도가 차면 로컬 단계(탐지·번역·그리기)는 끝까지 해 두고, "
                                           "못 한 검수·손글씨·표지만 한도가 풀리는 시각에 자동으로 이어서 한다")
                est_btn = gr.Button("📊 예상 사용량", scale=0, min_width=140)
            est_box = gr.Textbox(label="예상 Claude 사용량", lines=2, max_lines=4, interactive=False,
                                 placeholder="'예상 사용량'을 누르면 지난 작업 실측(logs/claude_usage.jsonl)으로 어림합니다")
            with gr.Row(equal_height=True):
                run_btn = gr.Button("▶ 지금 실행", variant="primary", scale=3)
                when_box = gr.Textbox(label="예약 시작", value=schedule.DEFAULT_START, scale=1, min_width=130,
                                      lines=1, max_lines=1, info="00:00 · +90(분 뒤) · 12-07 02:30")
                until_box = gr.Textbox(label="예약 끝", value=schedule.DEFAULT_END, scale=1, min_width=130,
                                       lines=1, max_lines=1, info="이 뒤엔 새 건을 시작 안 함(비우면 끝 없음)")
                sched_btn = gr.Button("⏰ 예약", variant="secondary", scale=1, min_width=120)
            prog = gr.HTML(idle_html(), label="진행도")
            log = gr.Textbox(label="로그", lines=20, max_lines=40)
            with gr.Accordion("예약 목록 (등록한 순서·시각대로 하나씩 돈다. 끝 시각 전에 시작한 건은 넘겨도 끝까지 돈다)", open=True):
                sched_msg = gr.Textbox(label="예약 상태", lines=2, max_lines=5, interactive=False)
                sched_tbl = gr.Dataframe(headers=["id", "시각", "상태", "입력", "예상 사용량", "메모"],
                                         value=schedule.rows(), interactive=False, wrap=True)
                with gr.Row():
                    cancel_id = gr.Textbox(label="취소할 예약 id", scale=2, lines=1, max_lines=1)
                    cancel_btn = gr.Button("예약 취소·중지", scale=1)
                    clear_sched_btn = gr.Button("끝난 예약 지우기", scale=1)
                sched_prog = gr.HTML(idle_html("도는 예약이 없습니다."), label="예약 진행도")
                sched_log = gr.Textbox(label="예약 로그(지금 도는 것)", lines=10, max_lines=30)

            # queue=False: 파이프라인이 도는 중에도 대화상자가 큐에 밀리지 않고 바로 열린다
            file_btn.click(lambda cur: pick_paths("file", cur), path, path, queue=False)
            dir_btn.click(lambda cur: pick_paths("dir", cur), path, path, queue=False)
            clear_btn.click(lambda: "", None, path, queue=False)
            up.upload(accept_upload, [up, path], path)
            out_btn.click(lambda cur: pick_out(cur), out_box, out_box, queue=False)
            toggles = [review_cb, review_dd, cover_cb, sfx_cb, letter_dd,
                       letter_local_cb, send_dd, polish_cb, translate_dd, nonsense_cb]          # config_toggles 와 같은 순서
            spec_inputs = [path, out_box, cfg_name, renderer, force, rerender, debug_cb, zip_cb, front_cb,
                           review_cb, review_dd, cover_cb, sfx_cb, letter_dd, resume_cb,
                           wait_cb, wordless_cb, letter_local_cb, send_dd, polish_cb, translate_dd, nonsense_cb]        # 순서는 runner.SPEC_KEYS 와 같다
            run_btn.click(run_pipeline, spec_inputs, [prog, log])
            est_btn.click(estimate_text, spec_inputs, est_box, queue=False)
            sched_btn.click(add_schedule, [when_box, until_box, *spec_inputs], [sched_msg, sched_tbl], queue=False)
            cancel_btn.click(cancel_schedule, cancel_id, [sched_msg, sched_tbl], queue=False)
            clear_sched_btn.click(clear_schedule, None, [sched_msg, sched_tbl], queue=False)
            gr.Timer(5).tick(poll_schedule, None, [sched_tbl, sched_prog, sched_log], queue=False)

        with gr.Tab("내보내기"):
            gr.Markdown("디버그를 켜고 돌린 작업 폴더에는 중간 산출물(json·clean·src)이 함께 있다. "
                        "여기서는 **렌더 결과만** 원래 이름으로 뽑아낸다. "
                        "zip 입력으로 만든 작업은 원본 압축의 항목 이름·순서를 그대로 쓴다. "
                        "(디버그를 끄고 돌린 실행은 이미 결과만 남아 있어 여기 나오지 않는다)")
            with gr.Row():
                work_dd = gr.Dropdown(list_works(DEFAULT_OUT), label="작업", scale=4)
                exp_rend = gr.Dropdown([], label="렌더러", scale=1)
                works_btn = gr.Button("작업 목록 새로고침", scale=1)
            with gr.Row():
                as_zip = gr.Radio(["zip 하나로", "폴더로"], value="zip 하나로", label="형식", scale=2)
                exp_dir = gr.Textbox(label="내보낼 위치", scale=4, lines=1, max_lines=1,
                                     placeholder="비우면 저장 폴더 안에 만든다")
                exp_btn = gr.Button("내보내기", variant="primary", scale=1)
            exp_msg = gr.Textbox(label="결과", lines=2)

            works_btn.click(refresh_works, None, work_dd)
            work_dd.change(work_renderers, work_dd, exp_rend)
            exp_btn.click(do_export, [work_dd, exp_rend, as_zip, exp_dir], exp_msg)

        with gr.Tab("검수"):
            with gr.Row():
                page_dd = gr.Dropdown(choices=list_pages(), label="페이지 (저장 폴더 기준)", scale=4)
                refresh = gr.Button("목록 새로고침", scale=1)
                rend_dd = gr.Dropdown(["pillow", "anytext"], value="pillow", label="렌더러", scale=1)
            out_note = gr.Markdown(f"<sub>보는 중: {DEFAULT_OUT}</sub>")
            with gr.Row():
                orig_img = gr.Image(label="원본", type="pil", height=700)
                out_img = gr.Image(label="결과", type="pil", height=700)
            table = gr.Dataframe(headers=COLS, datatype=["number", "number", "str", "bool", "str", "str", "bool", "str", "str"],
                                 interactive=True, wrap=True, label="영역 (text_ko·category·render·style 수정 가능)")
            warn = gr.Textbox(label="경고", lines=3)
            save_btn = gr.Button("저장 후 다시 그리기", variant="primary")
            status = gr.Textbox(label="상태", lines=3)

            refresh.click(lambda: (gr.update(choices=list_pages()), f"보는 중: {OUT}"), None, [page_dd, out_note])
            page_dd.change(load_page, [page_dd, rend_dd], [orig_img, out_img, table, warn])
            rend_dd.change(load_page, [page_dd, rend_dd], [orig_img, out_img, table, warn])
            save_btn.click(save_and_render, [page_dd, rend_dd, table], [out_img, status])

        with gr.Tab("단어집"):
            gr.Markdown("원문에 이 낱말이 나오면 늘 정한 번역으로 옮긴다. 모든 작품에 적용되고, 고친 뒤 **저장**하면 다음 실행부터 쓴다.\n"
                        "- **원문**: 적은 글자 그대로 찾는다. 히라가나·가타카나 표기는 쉼표로 함께 적는다(ちんこ, チンコ).\n"
                        "- **고칠 표기**: 번역에 이 말이 나오면 정한 번역으로 바꾼다(아르바이트 → 알바). 비워도 된다.\n"
                        "- **무시할 원문**: 원문 낱말이 다른 말의 일부일 때 건너뛴다(チンコ 가 든 パチンコ).\n"
                        "- 잠시 끄려면 **사용**을 풀고, 지우려면 그 줄의 칸을 모두 비운다.")
            with gr.Row():
                term_ja = gr.Textbox(label="원문", placeholder="ちんこ, チンコ", scale=3)
                term_ko = gr.Textbox(label="번역", scale=2)
                term_add = gr.Button("표에 추가", scale=1)
            term_tbl = gr.Dataframe(headers=TERM_COLS, datatype=["bool", "str", "str", "str", "str", "str"], type="array",
                                    interactive=True, wrap=True, label="단어집",
                                    column_widths=["8%", "26%", "14%", "24%", "16%", "12%"])
            with gr.Row():
                term_save = gr.Button("저장", variant="primary", scale=1)
                term_reload = gr.Button("파일에서 다시 읽기", scale=1)
            term_msg = gr.Textbox(label="상태", lines=2, max_lines=6, interactive=False)
            term_loaded = gr.State(None)
            gr.on([term_add.click, term_ja.submit, term_ko.submit], add_term, [term_tbl, term_ja, term_ko],
                  [term_tbl, term_ja, term_ko, term_msg], queue=False)
            term_reload.click(read_terms, None, [term_tbl, term_loaded, term_msg], queue=False)
            term_save.click(save_term_table, [term_tbl, term_loaded], [term_tbl, term_loaded, term_msg], queue=False)

        with gr.Tab("설정"):
            gr.Markdown("`config.yaml` 의 내용이다. 고치고 **저장**하면 다음 실행부터 적용된다. `#` 뒤는 설명이고, "
                        "잘못 적은 값은 저장하지 않고 어디가 틀렸는지 알려 준다. 저장 직전 내용은 `logs/config.yaml.bak` 에 남는다. "
                        "실행 탭에서 바꾼 체크박스는 이 파일보다 우선한다.")
            with gr.Row():
                cfg_save = gr.Button("저장", variant="primary", scale=1)
                cfg_reload = gr.Button("파일에서 다시 읽기", scale=1)
            cfg_msg = gr.Textbox(label="상태", lines=2, max_lines=6, interactive=False)
            cfg_code = gr.Code(language="yaml", label="config.yaml", lines=30, max_lines=36, interactive=True)
            cfg_loaded = gr.State("")
            cfg_reload.click(read_config, None, [cfg_code, cfg_loaded, cfg_msg], queue=False)
            cfg_save.click(save_config, [cfg_code, cfg_loaded],
                           [cfg_loaded, cfg_msg, out_box, letter_local_cb, *toggles], queue=False)

        demo.load(read_terms, None, [term_tbl, term_loaded, term_msg], queue=False)
        demo.load(read_config, None, [cfg_code, cfg_loaded, cfg_msg], queue=False)
        demo.load(model_choices, None, [review_dd, translate_dd], show_progress="hidden")
    return demo


def free_port(start: int, tries: int = 20) -> int:
    """start 부터 실제로 바인딩되는 포트를 찾는다 (7860 은 다른 앱이 쓰는 경우가 많다).
    연결 시도만으로 판정하면 방금 닫힌 포트(TIME_WAIT)를 비어 있다고 잘못 보고 launch 가 실패한다."""
    import socket

    for port in range(start, start + tries):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return start


def busy_text() -> str:
    """창을 닫기 전에 물을 말. 도는 작업도 기다리는 예약도 없으면 빈 문자열."""
    if schedule.RUN_LOCK.locked():
        return "번역이 도는 중입니다. 닫으면 작업이 중단됩니다. 닫을까요?"
    n = schedule.pending_count()
    return f"기다리는 예약이 {n}건 있습니다. 창을 닫아 두면 예약이 돌지 않습니다. 닫을까요?" if n else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--browser", action="store_true", help="독립 창 대신 브라우저로 연다")
    ap.add_argument("--share", action="store_true", help="외부 접속 주소를 만든다(브라우저로 연다)")
    args = ap.parse_args()
    use_window = not (args.browser or args.share)
    if use_window:
        why = window.problem()
        if why:
            print(f"창을 띄울 수 없어 브라우저로 엽니다: {why}")
            use_window = False
    port = free_port(args.port)
    if port != args.port:
        print(f"포트 {args.port} 이(가) 사용 중이라 {port} 로 엽니다.")
    if not use_window or sys.platform == "win32":
        warm_picker()      # 첫 클릭도 바로 열리도록 대화상자 프로세스를 미리 띄운다
    schedule.init()        # 예약 목록을 읽고 작업 스레드를 띄운다(지난번에 넣어 둔 예약도 이어서 기다린다)
    if schedule.pending_count():
        print(f"기다리는 예약 {schedule.pending_count()}건이 있습니다.")
    demo = build()
    if not use_window:
        demo.launch(server_name="127.0.0.1", server_port=port, share=args.share, inbrowser=True)
        return
    _, url, _ = demo.launch(server_name="127.0.0.1", server_port=port, inbrowser=False, prevent_thread_lock=True)
    try:
        window.run(url, "Skaldi", busy_text)
    finally:
        # 창을 닫으면 프로그램이 끝난다. 돌던 번역(자식 프로세스)을 남기지 않고, 돌던 예약은 다음에 '중단됨'으로 보인다.
        schedule.freeze()
        kill_all()
        _close_picker()
        sys.stdout.flush()
        os._exit(0)        # 한도를 기다리는 작업 스레드가 있으면 보통 종료로는 끝나지 않는다


if __name__ == "__main__":
    main()
