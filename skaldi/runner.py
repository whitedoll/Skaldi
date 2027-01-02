"""GUI 실행 한 건(입력 여러 개)을 skaldi CLI 자식 프로세스로 돌리고, Claude 한도에 걸리면 풀릴 때까지 기다렸다 이어서 한다.

즉시 실행(GUI '실행')과 예약 실행(schedule.py)이 함께 쓴다. run_job() 은 진행 상태 dict 와 로그 문자열을 계속
내보내는 제너레이터다(GUI 가 그때마다 진행 막대를 다시 그린다).

한도 대기(spec['wait_limit'])
  1) CLI 에 --claude-wait 를 넘긴다. 작업 전 한도 어림이 모자라도 작업을 막지 않고 로컬 단계(탐지·번역·그리기)는
     다 해 두며, 모자라는 Claude 단계(검수·손글씨·표지)만 작업 폴더 claude_pending.json 에 미뤄 둔다.
  2) CLI 가 '@@PROG {"ev":"limit", "resets":…}' 를 찍은 입력만 모아, 한도가 풀리는 시각(resetsAt + 여유 2분)까지
     기다린 뒤 같은 입력에 --claude-resume 을 붙여 다시 부른다. 풀리는 시각을 모르면 30분 뒤 다시 본다.
  3) 남은 것이 없거나 MAX_ATTEMPTS 번을 넘거나 취소하면 끝낸다.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator

from .config import ROOT
from .progress import parse as parse_progress

MAX_ATTEMPTS = 12           # 한도 대기 후 이어서 하기 최대 횟수
RESET_MARGIN = 120          # 풀리는 시각 뒤 여유(초). 막 풀린 직후에는 아직 막혀 있을 때가 있다
UNKNOWN_WAIT = 30 * 60      # 풀리는 시각을 모를 때 다시 볼 간격(초)
MIN_WAIT = 60               # 아무리 짧아도 이만큼은 기다린다(초)
MAX_WAIT = 8 * 24 * 3600    # 이보다 오래 기다려야 하면(주간 한도가 한참 남음) 포기한다

# 실행 한 건을 이루는 값들(GUI 실행 탭의 입력·체크박스와 같은 순서)
SPEC_KEYS = ["paths_text", "out_root", "config_name", "renderer", "force", "rerender", "debug", "as_zip",
             "skip_front", "review", "review_model", "cover",
             "sfx", "letter_rounds", "claude_resume", "wait_limit", "skip_wordless",
             "letter_local", "review_send", "polish_only", "translate_model", "keep_nonsense"]
# skip_wordless·letter_local 은 맨 뒤에 붙였다. 예전에 저장한 예약(값이 없음)은 기본값 True 로 돈다. review_send·polish_only·translate_model·keep_nonsense 는 없으면 설정 파일 값


def split_paths(text: str) -> list[str]:
    """여러 줄 텍스트 → 경로 목록 (빈 줄·따옴표 제거, 중복 제거, 순서 유지)."""
    seen: dict[str, None] = {}
    for line in (text or "").splitlines():
        p = line.strip().strip('"').strip()
        if p:
            seen.setdefault(p, None)
    return list(seen)


def build_cmd(spec: dict[str, Any], targets: list[str], resume: bool = False) -> tuple[list[str], str]:
    """(실행할 명령, 로그에 찍을 한 줄). resume 이면 남은 Claude 단계만 이어서 하는 명령."""
    cmd = [sys.executable, "-m", "skaldi", *targets, "--render", spec.get("renderer") or "pillow"]
    config_name = spec.get("config_name") or "config.yaml"
    if config_name != "config.yaml":
        cmd += ["--config", str(ROOT / config_name)]
    out_root = (spec.get("out_root") or "").strip().strip(chr(34))
    if out_root:
        cmd += ["--out-root", out_root]
    flags: list[str] = []
    if spec.get("force") and not resume:
        flags.append("--force")
    if spec.get("rerender") and not resume:
        flags.append("--rerender")
    if spec.get("debug"):
        flags.append("--debug")
    if spec.get("as_zip"):
        flags.append("--zip")           # 폴더 입력도 zip 으로 (zip/cbz 입력은 원래부터 zip 으로 나온다)
    if not spec.get("skip_front", True):
        flags.append("--no-skip-front")
    if not spec.get("skip_wordless", True):
        flags.append("--no-skip-wordless")
    review = bool(spec.get("review"))
    # 체크박스는 설정 파일 값으로 채워 두었다가 사용자가 바꾼 상태를 그대로 넘긴다(설정 파일보다 우선)
    flags += ["--review" if review else "--no-review",
              "--cover" if spec.get("cover") else "--no-cover",
              "--sfx" if spec.get("sfx") else "--no-sfx",
              "--letter-rounds", str(int(spec.get("letter_rounds") or 1)),
              "--letter-local" if spec.get("letter_local", True) else "--no-letter-local"]
    if spec.get("translate_model"):
        flags += ["--translate-model", spec["translate_model"]]
    if resume or spec.get("claude_resume"):
        flags.append("--claude-resume")
    if spec.get("wait_limit"):
        flags.append("--claude-wait")
    if spec.get("keep_nonsense") is not None:
        flags.append("--keep-nonsense" if spec["keep_nonsense"] else "--no-keep-nonsense")
    if spec.get("polish_only") is not None:
        flags.append("--polish-only" if spec["polish_only"] else "--no-polish-only")
    if (review or spec.get("polish_only")) and spec.get("review_model"):
        flags += ["--review-model", spec["review_model"]]
    if spec.get("review_send"):             # 표지도 이 값을 따르므로 검수를 꺼도 넘긴다
        flags += ["--review-send", spec["review_send"]]
    cmd += flags
    log = ("$ skaldi " + " ".join(f'"{t}"' for t in targets) + f" --render {spec.get('renderer') or 'pillow'}"
           + (f" --config {config_name}" if config_name != "config.yaml" else "")
           + (f' --out-root "{out_root}"' if out_root else "") + " " + " ".join(flags) + "\n")
    return cmd, log


_procs: set[subprocess.Popen] = set()       # 지금 도는 skaldi 자식 프로세스


def kill_all() -> None:
    """도는 자식 프로세스를 그것이 띄운 CLI 까지 모두 끝낸다(프로그램을 닫을 때)."""
    import psutil

    for proc in list(_procs):
        try:
            tree = psutil.Process(proc.pid)
            victims = [*tree.children(recursive=True), tree]
        except psutil.NoSuchProcess:
            continue
        for p in victims:
            try:
                p.kill()
            except psutil.Error:
                pass


def _run_once(cmd: list[str], targets: list[str], st: dict[str, Any], log: list[str],
              cancel: threading.Event | None) -> Iterator[None]:
    """자식 프로세스 하나를 돌리며 st·log 를 고친다(바뀔 때마다 한 번씩 yield). 끝나면 st['returncode'],
    한도에 걸린 입력은 st['limited'] = {입력 경로: resets(epoch 초 또는 None)}."""
    st["limited"] = {}
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8", "SKALDI_PROGRESS": "1",
                                 "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"},
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    st["proc"] = proc
    _procs.add(proc)
    if cancel is not None:                      # 줄이 한참 안 나와도 취소가 바로 먹히도록 따로 지켜본다
        def watch() -> None:
            while proc.poll() is None:
                if cancel.wait(1.0):
                    proc.kill()
                    return
        threading.Thread(target=watch, daemon=True).start()
    assert proc.stdout is not None
    cur = 0
    for line in proc.stdout:
        ev = parse_progress(line.rstrip("\r\n"))
        if ev is not None:                      # 진행 이벤트는 로그에 남기지 않는다
            kind = ev.get("ev")
            if kind == "plan":
                st["jobs_total"] = ev.get("total", st["jobs_total"])
            elif kind == "job":
                cur = ev.get("index", 0)
                st.update(job_index=cur, job_name=ev.get("name", ""),
                          pages_total=0, page_index=0, page_name="", stage="준비 중...")
                st.pop("pages_t0", None)
                st.pop("per_page", None)
            elif kind == "pages":
                st.update(pages_total=ev.get("total", 0), page_index=0)
            elif kind == "page":
                now = time.time()
                first = st.setdefault("pages_t0", now)      # 이 작업의 첫 장 시작 시각
                idx = ev.get("index", 0)
                if idx > 0:
                    st["per_page"] = (now - first) / idx     # 끝난 장 수로 나눈 평균
                st.update(page_index=idx, pages_total=ev.get("total", st.get("pages_total", 0)),
                          page_name=ev.get("name", ""))
            elif kind == "stage":
                st["stage"] = ev.get("name", "")
            elif kind == "limit" and 0 <= cur < len(targets):
                st["limited"][targets[cur]] = ev.get("resets")
                st["limit_reason"] = ev.get("reason", "")
            elif kind == "done":
                st.update(page_index=st.get("pages_total", 0), stage="마무리")
            yield
            continue
        if "warn" in line.lower() or "symlink" in line.lower():
            continue
        log.append(line)
        yield
    proc.wait()
    _procs.discard(proc)
    st.pop("proc", None)
    st["returncode"] = proc.returncode


def run_job(spec: dict[str, Any], cancel: threading.Event | None = None
            ) -> Iterator[tuple[dict[str, Any], str]]:
    """실행 한 건. (진행 상태, 지금까지의 로그) 를 계속 내보낸다. 마지막 상태에는 finished·note 가 있다."""
    targets = split_paths(spec.get("paths_text", ""))
    st: dict[str, Any] = {"t0": time.time(), "jobs_total": max(1, len(targets)), "job_index": 0,
                          "job_name": Path(targets[0]).name if targets else "", "stage": "모델 로드 중..."}
    log: list[str] = []
    if not targets:
        st.update(finished=True, note="입력 경로가 없습니다", returncode=2)
        yield st, "입력 경로가 없습니다."
        return
    missing = [p for p in targets if not Path(p).exists()]
    if missing:
        st.update(finished=True, note="경로가 없습니다: " + ", ".join(missing), returncode=2)
        yield st, "경로가 없습니다:\n" + "\n".join(missing)
        return

    todo, resume, attempt = targets, False, 0
    while True:
        cmd, line = build_cmd(spec, todo, resume=resume)
        log.append(line)
        st.update(jobs_total=len(todo), job_index=0, job_name=Path(todo[0]).name, stage="모델 로드 중...",
                  pages_total=0, page_index=0, attempt=attempt)
        st.pop("waiting_until", None)
        yield st, "".join(log)
        for _ in _run_once(cmd, todo, st, log, cancel):
            yield st, "".join(log)
        rc = st.get("returncode", 1)
        log.append(f"\n[종료 코드 {rc}]\n")
        if cancel is not None and cancel.is_set():
            st.update(finished=True, note="취소했습니다")
            yield st, "".join(log)
            return
        limited: dict[str, Any] = st.get("limited") or {}
        if not spec.get("wait_limit") or not limited:
            break
        attempt += 1
        if attempt > MAX_ATTEMPTS:
            log.append(f"! 한도 대기 후 이어서 하기를 {MAX_ATTEMPTS}번 했지만 남은 AI 작업이 있습니다. "
                       "나중에 '남은 AI 작업 이어서 하기'로 마저 하세요.\n")
            break
        from .review import _epoch

        known = [t for t in (_epoch(v) for v in limited.values()) if t]
        until = (max(known) + RESET_MARGIN) if known else time.time() + UNKNOWN_WAIT
        until = max(until, time.time() + MIN_WAIT)
        if until - time.time() > MAX_WAIT:
            log.append(f"! 한도가 {time.strftime('%m-%d %H:%M', time.localtime(until))} 에야 풀려 기다리지 않습니다. "
                       "그 뒤 '남은 AI 작업 이어서 하기'로 마저 하세요.\n")
            break
        when = time.strftime("%m-%d %H:%M", time.localtime(until))
        log.append(f"\n⏳ Claude 한도({st.get('limit_reason') or '사용 한도'}) — {len(limited)}개 입력의 남은 AI 작업을 "
                   f"{when} 에 이어서 합니다" + ("" if known else " (풀리는 시각을 몰라 30분 뒤 다시 확인)") + "\n")
        st.update(waiting_until=until, stage="한도 대기")
        while time.time() < until:
            step = min(5.0, max(0.1, until - time.time()))
            if cancel is not None and cancel.wait(step):
                st.update(finished=True, note="한도를 기다리다 취소했습니다")
                yield st, "".join(log)
                return
            if cancel is None:
                time.sleep(step)
            yield st, "".join(log)
        todo, resume = [t for t in targets if t in limited], True

    st["finished"] = True
    st.pop("waiting_until", None)
    rc = st.get("returncode", 1)
    left = st.get("limited") or {}
    if rc != 0:
        st["note"] = f"실패 (종료 코드 {rc})"
    elif left:
        st["note"] = f"끝났지만 Claude 작업이 {len(left)}개 입력에 남았습니다 (나중에 이어서 하기)"
    else:
        st["note"] = (f"{len(targets)}개 작업 완료 · 총 {_fmt(time.time() - st['t0'])}"
                      + (f" · 한도 대기 후 이어서 {attempt}번" if attempt else ""))
    yield st, "".join(log)


def _fmt(sec: float) -> str:
    sec = int(max(0, sec))
    if sec < 3600:
        return f"{sec // 60}분 {sec % 60}초"
    return f"{sec // 3600}시간 {sec % 3600 // 60}분"


# ---------------------------------------------------------------- 사용량 어림
IMAGE_SUFFIXES = {".webp", ".jpg", ".jpeg", ".png", ".bmp"}


def count_pages(target: str) -> int:
    """입력 하나(폴더·zip)의 이미지 장 수."""
    p = Path(target)
    if p.is_dir():
        return sum(1 for q in p.iterdir() if q.suffix.lower() in IMAGE_SUFFIXES)
    if p.suffix.lower() in (".zip", ".cbz") and p.is_file():
        import zipfile

        try:
            with zipfile.ZipFile(p) as zf:
                return sum(1 for n in zf.namelist() if Path(n).suffix.lower() in IMAGE_SUFFIXES)
        except zipfile.BadZipFile:
            return 0
    return 0


def _with_translator(spec: dict[str, Any], out: dict[str, Any]) -> dict[str, Any]:
    """외부 모델이 번역하면 그 몫은 어림에 없다고 덧붙인다."""
    from .config import load_config

    try:
        model = spec.get("translate_model") or load_config().llm.external_model
    except Exception:  # noqa: BLE001
        model = ""
    if model and model != "local":
        out["text"] = out["text"].replace("Claude 단계 꺼짐 — 구독 사용량 없음", "검수·표지 꺼짐")
        out["text"] += f"\n번역도 {model} 이(가) 합니다(장당 1~2번 호출). 이 사용량은 위 어림에 들어 있지 않습니다"
    return out


def estimate_spec(spec: dict[str, Any]) -> dict[str, Any]:
    return _with_translator(spec, _estimate_spec(spec))


def _estimate_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """실행 한 건의 Claude 예상 사용량. {pages, usd, pct, windows, basis, text}.

    pct 는 5시간 사용률 몇 %p 를 쓸지, windows 는 review.max_usage_pct 를 넘지 않게 나누면 5시간 창이 몇 개 드는지."""
    from .config import load_config
    from .usage_history import last_limits, load, per_cover, per_page, usd_per_pct

    targets = [t for t in split_paths(spec.get("paths_text", "")) if Path(t).exists()]
    pages = [count_pages(t) for t in targets]
    out: dict[str, Any] = {"pages": sum(pages), "jobs": len(targets), "usd": 0.0, "pct": 0.0, "windows": 0,
                           "basis": "", "text": ""}
    if spec.get("polish_only") and not spec.get("review") and not spec.get("cover"):
        out["text"] = (f"{len(targets)}개 입력 · {sum(pages)}장 · 한 권 대사 다듬기만 — 책마다 한 번 호출"
                       "(Claude sonnet 기준 대사 835개에 약 $0.19, 대사 수에 비례)")
        return out
    if not spec.get("review") and not spec.get("cover"):
        out["text"] = f"{len(targets)}개 입력 · {sum(pages)}장 · Claude 단계 꺼짐 — 구독 사용량 없음"
        return out
    try:
        cfg = load_config(ROOT / (spec.get("config_name") or "config.yaml"))
    except Exception:  # noqa: BLE001
        from .config import Config

        cfg = Config()
    if spec.get("review_model"):
        cfg.review.model = spec["review_model"]
    if spec.get("review_send"):
        cfg.review.send = spec["review_send"]
    cfg.review.extras = bool(spec.get("sfx"))
    cfg.review.letter_rounds = max(1, int(spec.get("letter_rounds") or 1))
    cfg.review.letter_backend = "local" if spec.get("letter_local", True) else "claude"
    hist = load()
    review_usd, letter_usd, basis = per_page(cfg, hist)
    front = 2 if spec.get("skip_front", True) else 0          # 앞장(표지·속표지)은 검수하지 않는다(대략 2장)
    from .providers import NAMES, provider

    who = provider(cfg)
    review_pages = sum(max(0, n - front) for n in pages) if spec.get("review") else 0
    claude_pages = review_pages if who == "claude" else 0     # 금액은 Claude 가 맡은 단계만 어림할 수 있다
    claude_cover = spec.get("cover") and provider(cfg, cfg.cover.model) == "claude"
    usd = claude_pages * (review_usd + letter_usd) + (per_cover(cfg, hist) * len(targets) if claude_cover else 0)
    upp, upp_basis = usd_per_pct(cfg.review.usd_per_pct, hist)
    pct = usd / upp if upp else 0.0
    cap = max(1.0, cfg.review.max_usage_pct or 100)
    windows = int(pct // cap) + 1 if pct > 0 else 0
    out.update(usd=usd, pct=pct, windows=windows, basis=f"장당 {basis}·사용률 {upp_basis}")
    if review_pages and who != "claude" and not usd:
        out["text"] = (f"{len(targets)}개 입력 · {sum(pages)}장 (검수 {review_pages}장) · {NAMES[who]} 가 검수 — "
                       "사용량을 미리 어림할 수 없습니다(Claude 사용량 없음)")
        return out
    text = (f"{len(targets)}개 입력 · {sum(pages)}장 (검수 {review_pages}장) · 예상 약 ${usd:.2f}(API 정가) "
            f"≈ 5시간 사용률 {pct:.0f}%p")
    if windows > 1:
        text += f" → 5시간 창 약 {windows}개 필요(사이사이 한도 대기, 최소 {(windows - 1) * 5}시간 더)"
    if review_pages and who != "claude":
        text += f" · 표지만(검수는 {NAMES[who]}, 어림 불가)"
    text += f"  [근거: 장당 ${review_usd + letter_usd:.3f} ({basis}), 1%p=${upp:.2f} ({upp_basis})]"
    last = last_limits(hist)
    if last and last.get("five_hour") is not None:
        seen = time.strftime("%m-%d %H:%M", time.localtime(last.get("time", 0)))
        text += f"\n마지막으로 본 사용률({seen}): 5시간 {last['five_hour'] * 100:.0f}%"
        if last.get("seven_day") is not None:
            text += f" · 주간 {last['seven_day'] * 100:.0f}%"
    out["text"] = text
    return out
