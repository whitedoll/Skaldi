"""예약 실행: 잘 안 쓰는 시간대(밤)에 실행 건을 순서대로 돌린다.

GUI 프로세스 안에서 도는 작업 스레드 하나가 예약 목록(logs/schedule.json)을 20초마다 보고, 시각이 된 건을
등록한 순서대로 하나씩 runner.run_job 으로 돌린다. 앞 건이 늦게 끝나면 뒤 건은 그다음에 바로 시작한다.
Claude 한도에 걸리면 runner 가 풀릴 때까지 기다렸다 이어서 한다(그동안 뒤 건은 기다린다).

- 목록은 파일에 남으므로 GUI 를 껐다 켜도 기다리던 예약은 그대로다. 돌던 건은 '중단됨'으로 바뀐다.
- GUI(이 프로세스)가 켜져 있어야 돈다. 기다리거나 도는 예약이 있는 동안 윈도우가 절전으로 들어가지 않게 막는다
  (화면은 꺼져도 된다). 이미 잠든 PC 를 깨우지는 않는다.
- 즉시 실행과 예약 실행은 같은 GPU 를 쓰므로 RUN_LOCK 으로 한 번에 하나만 돈다.
- 시간대(기본 00:00~08:00): 끝 시각이 지나면 새 건은 시작하지 않고 다음 날 같은 시간대로 미룬다.
  끝 시각 전에 시작한 건은 끝 시각을 넘겨도(한도 대기 후 이어서 하기까지) 끝까지 돈다.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .config import ROOT
from .runner import run_job, split_paths

DEFAULT_START, DEFAULT_END = "00:00", "08:00"     # 예약 시간대 기본값(잘 안 쓰는 밤)
QUEUE = ROOT / "logs" / "schedule.json"
LOG_DIR = ROOT / "logs" / "schedule"
RUN_LOCK = threading.Lock()         # 즉시 실행·예약 실행이 함께 잡는다

STATUS_KO = {"waiting": "대기", "running": "실행 중", "done": "완료", "failed": "실패",
             "cancelled": "취소", "interrupted": "중단됨"}

_lock = threading.RLock()           # 목록 파일·메모리 상태 보호
_jobs: list[dict[str, Any]] = []
_live: dict[str, Any] = {"id": None, "st": None, "log": ""}    # 지금 도는 예약의 진행 상태(GUI 타이머가 읽는다)
_cancel: dict[str, threading.Event] = {}
_worker: threading.Thread | None = None
_loaded = False


# ---------------------------------------------------------------- 목록 파일
def _save() -> None:
    QUEUE.parent.mkdir(parents=True, exist_ok=True)
    tmp = QUEUE.with_suffix(".tmp")
    tmp.write_text(json.dumps(_jobs, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(QUEUE)


def _load() -> None:
    global _jobs, _loaded
    _loaded = True
    try:
        _jobs = json.loads(QUEUE.read_text(encoding="utf-8")) if QUEUE.exists() else []
    except (OSError, json.JSONDecodeError):
        _jobs = []
    for j in _jobs:                     # 지난번 GUI 가 돌리다 꺼진 건
        if j.get("status") == "running":
            j["status"] = "interrupted"
            j["note"] = "GUI 가 꺼져 중단됐습니다(다시 예약하면 이어서 하기를 켜고 돌리세요)"


def parse_when(text: str, now: datetime | None = None) -> datetime:
    """'02:30'(다음 그 시각), '+90'(90분 뒤), '2026-12-07 02:30' 을 받는다."""
    now = now or datetime.now()
    t = (text or "").strip()
    if not t:
        raise ValueError("예약 시각을 적어 주세요 (예: 02:30)")
    if t.startswith("+"):
        return now + timedelta(minutes=float(t[1:]))
    for fmt in ("%Y-%m-%d %H:%M", "%m-%d %H:%M"):
        try:
            at = datetime.strptime(t, fmt)
            if fmt == "%m-%d %H:%M":
                at = at.replace(year=now.year)
                if at < now - timedelta(minutes=1):
                    at = at.replace(year=now.year + 1)
            return at
        except ValueError:
            pass
    try:
        hm = datetime.strptime(t.replace("시", ":").replace("분", "").strip(), "%H:%M")
    except ValueError:
        raise ValueError(f"시각을 읽지 못했습니다: {t!r} (예: 02:30, +60, 2026-12-07 02:30)") from None
    at = now.replace(hour=hm.hour, minute=hm.minute, second=0, microsecond=0)
    if at <= now:
        at += timedelta(days=1)
    return at


def _hm(text: str) -> tuple[int, int] | None:
    try:
        t = datetime.strptime((text or "").replace("시", ":").replace("분", "").strip(), "%H:%M")
    except ValueError:
        return None
    return t.hour, t.minute


def parse_window(start: str, end: str, now: datetime | None = None) -> tuple[datetime, datetime | None]:
    """예약 시간대 (시작, 끝). 끝을 비우면 끝 없음(None). 끝은 시작 뒤 처음 오는 그 시각이다(00:00~08:00 → 같은 날 아침).

    시작이 'HH:MM' 이고 지금이 이미 오늘 그 시간대 안이면(예: 01:00 에 00:00~08:00 으로 예약) 바로 시작한다."""
    now = now or datetime.now()
    at = parse_when(start, now)
    hm_end = _hm(end) if (end or "").strip() else None
    if (end or "").strip() and hm_end is None:
        raise ValueError(f"끝 시각을 읽지 못했습니다: {end!r} (예: 08:00, 비우면 끝 없음)")

    def end_after(t: datetime) -> datetime | None:
        if hm_end is None:
            return None
        e = t.replace(hour=hm_end[0], minute=hm_end[1], second=0, microsecond=0)
        return e if e > t else e + timedelta(days=1)

    if _hm(start) is not None:                       # 매일 도는 시간대 꼴: 어제 시작한 시간대 안이면 지금 시작
        prev = at - timedelta(days=1)
        prev_end = end_after(prev)
        if prev <= now and prev_end is not None and now < prev_end:
            return now, prev_end
    return at, end_after(at)


def add(spec: dict[str, Any], at: datetime, estimate: str = "", until: datetime | None = None,
        start: str = "") -> dict[str, Any]:
    """until: 이 시각이 지나도록 시작하지 못하면 다음 날 같은 시간대로 미룬다(시작한 건은 끝까지 돈다).
    start: 사용자가 적은 시작 시각 글자('00:00' 이면 미룰 때 다음 날 00:00 부터)."""
    job = {"id": uuid.uuid4().hex[:6], "at": at.timestamp(), "created": time.time(), "status": "waiting",
           "spec": spec, "estimate": estimate, "note": "",
           "until": until.timestamp() if until else None, "start_hm": _hm(start) if start else None}
    with _lock:
        if not _loaded:
            _load()
        _jobs.append(job)
        _save()
    ensure_worker()
    return job


def cancel(job_id: str) -> str:
    with _lock:
        job = next((j for j in _jobs if j["id"] == job_id), None)
        if job is None:
            return f"예약 {job_id} 이(가) 없습니다"
        if job["status"] == "waiting":
            job["status"] = "cancelled"
            _save()
            return f"예약 {job_id} 을(를) 취소했습니다"
        if job["status"] == "running":
            ev = _cancel.get(job_id)
            if ev:
                ev.set()
            return f"실행 중인 예약 {job_id} 을(를) 멈추는 중입니다"
        return f"예약 {job_id} 은(는) 이미 {STATUS_KO.get(job['status'], job['status'])} 상태입니다"


def clear_finished() -> None:
    with _lock:
        _jobs[:] = [j for j in _jobs if j["status"] in ("waiting", "running")]
        _save()


def rows() -> list[list[Any]]:
    """GUI 표: [id, 시각, 상태, 입력, 예상 사용량, 메모]."""
    with _lock:
        out = []
        for j in sorted(_jobs, key=lambda j: (j["at"], j["created"])):
            names = [Path(p).name for p in split_paths(j["spec"].get("paths_text", ""))]
            label = ", ".join(names[:3]) + (f" 외 {len(names) - 3}개" if len(names) > 3 else "")
            note = j.get("note", "")
            if j["status"] == "running" and _live.get("id") == j["id"] and _live.get("st"):
                st = _live["st"]
                if st.get("waiting_until"):
                    note = "한도 대기 — " + time.strftime("%H:%M", time.localtime(st["waiting_until"])) + " 에 이어서"
                else:
                    note = f"{st.get('job_index', 0) + 1}/{st.get('jobs_total', 1)} {st.get('job_name', '')} · {st.get('stage', '')}"
            when = time.strftime("%m-%d %H:%M", time.localtime(j["at"]))
            if j.get("until"):
                when += "~" + time.strftime("%H:%M", time.localtime(j["until"]))
            out.append([j["id"], when,
                        STATUS_KO.get(j["status"], j["status"]), label, j.get("estimate", ""), note])
        return out


def live() -> dict[str, Any]:
    with _lock:
        return dict(_live)


def pending_count() -> int:
    with _lock:
        return sum(1 for j in _jobs if j["status"] in ("waiting", "running"))


def freeze() -> None:
    """프로그램을 끝내기 직전에 부른다. 목록을 잠가, 강제로 끝낸 예약이 '실패'로 적히지 않고
    '실행 중'으로 남게 한다(다음에 켤 때 _load 가 '중단됨'으로 바꾼다). 풀지 않는다."""
    _lock.acquire()


# ---------------------------------------------------------------- 절전 막기 (윈도우)
def _keep_awake(on: bool) -> None:
    try:
        import ctypes

        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception:  # noqa: BLE001  (윈도우가 아니면 아무것도 안 한다)
        pass


# ---------------------------------------------------------------- 작업 스레드
def _roll_over(now: float) -> None:
    """시간대 끝이 지나도록 시작 못 한 건을 다음 날 같은 시간대로 미룬다."""
    changed = False
    for j in _jobs:
        if j["status"] != "waiting" or not j.get("until") or now < j["until"]:
            continue
        span = j["until"] - j["at"]
        while j["until"] <= now:
            nxt = datetime.fromtimestamp(j["until"]) + timedelta(days=1)    # 끝 기준 다음 날(날짜 계산은 달력으로)
            j["until"] = nxt.timestamp()
        start = datetime.fromtimestamp(j["until"] - span)
        # 처음 시작 시각이 '바로 시작'이었으면 시작을 그날 시간대 시작으로 맞춘다
        if j.get("start_hm"):
            h, m = j["start_hm"]
            s0 = datetime.fromtimestamp(j["until"]).replace(hour=h, minute=m, second=0, microsecond=0)
            start = s0 if s0.timestamp() < j["until"] else s0 - timedelta(days=1)
        j["at"] = start.timestamp()
        j["note"] = f"시간대 끝까지 시작하지 못해 {start:%m-%d %H:%M} 로 미뤘습니다"
        changed = True
    if changed:
        _save()


def _next_due() -> dict[str, Any] | None:
    now = time.time()
    with _lock:
        _roll_over(now)
        due = [j for j in _jobs if j["status"] == "waiting" and j["at"] <= now
               and (not j.get("until") or now < j["until"])]
        return min(due, key=lambda j: (j["at"], j["created"])) if due else None


def _run(job: dict[str, Any]) -> None:
    ev = threading.Event()
    with _lock:
        job["status"], job["started"] = "running", time.time()
        _cancel[job["id"]] = ev
        _live.update(id=job["id"], st=None, log="")
        _save()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{datetime.now():%Y%m%d_%H%M}_{job['id']}.log"
    st: dict[str, Any] = {}
    log = ""
    last_write = 0.0
    try:
        for st, log in run_job(job["spec"], cancel=ev):
            with _lock:
                _live.update(st=dict(st), log=log)
            if time.time() - last_write > 30:           # 밤새 돌다 꺼져도 어디까지 됐는지 남게
                log_path.write_text(log, encoding="utf-8")
                last_write = time.time()
        status = ("cancelled" if ev.is_set() else
                  "done" if st.get("returncode", 1) == 0 else "failed")
        note = st.get("note", "")
    except Exception as e:  # noqa: BLE001
        status, note = "failed", f"오류: {e}"
        log += f"\n{note}\n"
    log_path.write_text(log, encoding="utf-8")
    with _lock:
        job.update(status=status, note=f"{note} · 로그 {log_path.name}", finished=time.time())
        _cancel.pop(job["id"], None)
        _live.update(st=dict(st, finished=True), log=log)
        _save()


def _loop() -> None:
    while True:
        if pending_count():
            _keep_awake(True)
        else:
            _keep_awake(False)
        job = _next_due()
        if job is None:
            time.sleep(20)
            continue
        with RUN_LOCK:                  # 즉시 실행이 도는 중이면 끝날 때까지 기다린다
            with _lock:
                if job["status"] != "waiting":      # 기다리는 사이 취소됐으면
                    continue
                if job.get("until") and time.time() >= job["until"]:   # 즉시 실행을 기다리다 시간대가 끝났으면
                    _roll_over(time.time())
                    continue
            _run(job)


def ensure_worker() -> None:
    """작업 스레드를 띄운다(GUI 시작 때 한 번, 예약을 넣을 때 혹시 죽었으면 다시)."""
    global _worker
    with _lock:
        if _worker is not None and _worker.is_alive():
            return
        if not _loaded:
            _load()
        _worker = threading.Thread(target=_loop, name="skaldi-schedule", daemon=True)
        _worker.start()


def init() -> None:
    with _lock:
        _load()
        if QUEUE.exists():
            _save()                     # '실행 중'으로 남은 건을 '중단됨'으로 고쳐 둔다
    ensure_worker()
