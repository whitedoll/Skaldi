"""Claude 사용량 실측 기록과 그것으로 하는 어림.

작업(입력 하나)이 끝날 때마다 단계별 금액(API 정가 기준)·처리한 장 수·구독 사용률 변화를
logs/claude_usage.jsonl 에 한 줄씩 남긴다. 다음 작업의 예상 사용량은 고정 상수 대신 이 기록에서
같은 설정(모델·효과음 변환·손글씨 횟수)으로 돈 최근 작업들의 장당 금액으로 어림한다.

  장당 검수 금액   = Σ검수 금액 / Σ검수한 장
  장당 손글씨 금액 = Σ손글씨 금액 / Σ검수한 장   (손글씨는 일부 장에만 붙으므로 검수한 장 전체로 나눈다)
  표지 1장 금액    = Σ표지 금액 / Σ표지 수
  사용률 1%p 금액 = Σ금액 / Σ5시간 사용률 변화   (2%p 이상 움직인 작업만. 같은 계정의 다른 사용이 섞이면
                                               금액이 작게 잡혀 예상이 보수적으로(크게) 나온다)

기록이 모자라면(검수 10장 미만) 예전 고정 상수(shuumatsu 41장 실측)에 모델 배율을 곱해 쓴다."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .config import ROOT

HISTORY = ROOT / "logs" / "claude_usage.jsonl"
RECENT = 12                 # 어림에 쓰는 최근 작업 수
MIN_PAGES = 10              # 이보다 적게 쌓이면 고정 상수로 어림한다

# 예전 고정 상수(sonnet 기준)와 모델 배율. 실측이 쌓이면 쓰이지 않는다
BASE_REVIEW = 0.065
BASE_LETTER = 0.035          # 손글씨 1회당
BASE_POLISH = 0.003                 # 한 권 대사 다듬기를 장수로 나눈 값(67장에 $0.187)
LOCAL_SHARE = 0.15                  # 로컬 손글씨에서 Claude 로 가는 몫 어림(큰 글씨 11% + 실패)
BASE_COVER = 0.07            # 표지 1회당
MODEL_FACTOR = {"sonnet": 1.0, "opus": 2.0, "haiku": 0.35}

STAGE_REVIEW, STAGE_LETTER, STAGE_COVER, STAGE_FRONT = "Claude 검수", "Claude 식자", "Claude 표지", "Claude 앞장"
STAGE_POLISH = "Claude 대사 다듬기"
STAGE_TEXT, STAGE_CROP = "Claude 글자 검수", "Claude 조각 확인"
BASE_TEXT = 0.02                    # 글자만 보내는 검수의 장당 금액(기록이 없을 때). 실측이 쌓이면 쓰이지 않는다


def _factor(model: str) -> float:
    m = (model or "sonnet").lower()
    for k, v in MODEL_FACTOR.items():
        if k in m:
            return v
    return 1.0


def load(path: Path = HISTORY) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def record(cfg, rows, limits: list[dict[str, Any]], job: str = "", path: Path = HISTORY,
           text_pages: int = 0) -> dict[str, Any] | None:
    """이번 작업의 Claude 호출(TokenRow 목록)과 사용률 기록(review.LIMITS)을 한 줄로 남긴다. 호출이 없으면 남기지 않는다."""
    rows = [r for r in rows if r.backend == "claude" and (r.cost_usd or 0) > 0]
    if not rows:
        return None

    def stage(name: str) -> tuple[float, int]:
        rs = [r for r in rows if r.stage == name]
        return round(sum(r.cost_usd or 0 for r in rs), 4), len({r.page for r in rs})

    review_usd, review_pages = stage(STAGE_REVIEW)
    letter_usd, letter_pages = stage(STAGE_LETTER)
    cover_usd, covers = stage(STAGE_COVER)
    front_usd, _ = stage(STAGE_FRONT)
    rec: dict[str, Any] = {
        "time": time.time(), "job": job,
        "model": cfg.review.model or "sonnet", "extras": bool(cfg.review.extras),
        "letter_rounds": max(1, cfg.review.letter_rounds), "cover_model": cfg.cover.model or "sonnet",
        "cover_rounds": max(1, cfg.cover.rounds),
        "review_usd": review_usd, "review_pages": review_pages,
        "letter_usd": letter_usd, "letter_pages": letter_pages,
        "letter_backend": cfg.review.letter_backend, "polish_usd": stage(STAGE_POLISH)[0],
        "cover_usd": cover_usd, "covers": covers, "front_usd": front_usd,
        "text_usd": round(stage(STAGE_TEXT)[0] + stage(STAGE_CROP)[0], 4), "text_pages": text_pages,
        "total_usd": round(sum(r.cost_usd or 0 for r in rows), 4),
    }
    pts = [d for d in limits if d.get("five_hour") is not None and "cost" in d]
    if len(pts) >= 2:
        a, b = min(pts, key=lambda d: d["time"]), max(pts, key=lambda d: d["time"])
        rec["pct_delta"] = round((b["five_hour"] - a["five_hour"]) * 100, 2)
        rec["pct_cost"] = round(b["cost"] - a["cost"], 4)
    if limits:
        last = max(limits, key=lambda d: d["time"])
        rec["last_limits"] = {k: v for k, v in last.items() if k != "cost"}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        return None
    return rec


def _recent(hist: list[dict[str, Any]], pred) -> list[dict[str, Any]]:
    return [h for h in hist if pred(h)][-RECENT:]


def per_page(cfg, hist: list[dict[str, Any]] | None = None) -> tuple[float, float, str]:
    """(장당 검수 금액, 장당 손글씨 금액, 근거 설명). 손글씨 금액은 효과음 변환을 끄면 0."""
    hist = load() if hist is None else hist
    rc = cfg.review
    model, rounds = rc.model or "sonnet", max(1, rc.letter_rounds)
    f = _factor(model)

    from .providers import sends_page
    if not sends_page(cfg):                          # 글자만 보내는 검수는 따로 센다. 손글씨는 로컬만 그린다
        tx = _recent(hist, lambda h: h.get("model") == model and h.get("text_pages", 0) > 0)
        n = sum(h["text_pages"] for h in tx)
        text, why = ((sum(h["text_usd"] for h in tx) / n, f"글자만 실측 {n}장") if n >= MIN_PAGES
                     else (BASE_TEXT * f, "글자만 기본값"))
        return text + (BASE_POLISH * f if rc.polish else 0), 0.0, why

    rv = _recent(hist, lambda h: h.get("model") == model and h.get("review_pages", 0) > 0)
    rv_pages = sum(h["review_pages"] for h in rv)
    if rv_pages >= MIN_PAGES:
        review, why = sum(h["review_usd"] for h in rv) / rv_pages, f"실측 {rv_pages}장"
    else:
        review, why = BASE_REVIEW * f, "기본값"

    if rc.polish:                                    # 한 권 대사 다듬기도 장수에 비례한다
        review += BASE_POLISH * f

    letter = 0.0
    if rc.extras and rc.letter_backend == "local":
        # 로컬이 그리면 큰 글씨가 있거나 실패한 장만 Claude 몫이다
        lt = _recent(hist, lambda h: h.get("model") == model and h.get("extras") and h.get("letter_backend") == "local"
                     and h.get("review_pages", 0) > 0)
        lt_pages = sum(h["review_pages"] for h in lt)
        letter = sum(h["letter_usd"] for h in lt) / lt_pages if lt_pages >= MIN_PAGES else BASE_LETTER * LOCAL_SHARE * rounds * f
    elif rc.extras:
        hist = [h for h in hist if h.get("letter_backend") != "local"]
        lt = _recent(hist, lambda h: h.get("model") == model and h.get("extras") and h.get("review_pages", 0) > 0
                     and h.get("letter_rounds", 1) == rounds)
        lt_pages = sum(h["review_pages"] for h in lt)
        if lt_pages >= MIN_PAGES:
            letter = sum(h["letter_usd"] for h in lt) / lt_pages
        else:
            # 같은 횟수 기록이 없으면 1회 기록을 횟수만큼 늘려 쓴다
            one = _recent(hist, lambda h: h.get("model") == model and h.get("extras") and h.get("review_pages", 0) > 0)
            one_pages = sum(h["review_pages"] for h in one)
            if one_pages >= MIN_PAGES:
                base = sum(h["letter_usd"] / max(1, h.get("letter_rounds", 1)) for h in one) / one_pages
                letter = base * rounds
            else:
                letter = BASE_LETTER * rounds * f
    return review, letter, why


def per_cover(cfg, hist: list[dict[str, Any]] | None = None) -> float:
    hist = load() if hist is None else hist
    model, rounds = cfg.cover.model or "sonnet", max(1, cfg.cover.rounds)
    cv = _recent(hist, lambda h: h.get("cover_model") == model and h.get("covers", 0) > 0)
    n = sum(h["covers"] for h in cv)
    if n >= 2:
        return sum(h["cover_usd"] / max(1, h.get("cover_rounds", 1)) for h in cv) / n * rounds
    return BASE_COVER * rounds * _factor(model)


def estimate(cfg, pages: int, cover: bool = False, hist: list[dict[str, Any]] | None = None) -> float:
    """pages 장을 검수(·손글씨)하고 cover 면 표지 하나를 다시 그리는 데 드는 금액 어림(API 정가 기준)."""
    hist = load() if hist is None else hist
    review, letter, _ = per_page(cfg, hist)
    return pages * (review + letter) + (per_cover(cfg, hist) if cover else 0.0)


def usd_per_pct(default: float, hist: list[dict[str, Any]] | None = None) -> tuple[float, str]:
    """(사용률 5시간 1%p 에 드는 금액, 근거). 기록이 없으면 default(설정값)."""
    hist = load() if hist is None else hist
    pts = _recent(hist, lambda h: h.get("pct_delta", 0) >= 2 and h.get("pct_cost", 0) > 0)
    dp = sum(h["pct_delta"] for h in pts)
    if dp >= 5:
        return max(0.05, sum(h["pct_cost"] for h in pts) / dp), f"실측 {dp:.0f}%p"
    return default, "설정값"


def last_limits(hist: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    """기록에 남은 마지막 사용률(5시간·주간)과 그 시각."""
    hist = load() if hist is None else hist
    for h in reversed(hist):
        if h.get("last_limits"):
            return h["last_limits"]
    return None
