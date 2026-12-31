"""LLM 클라이언트: Ollama(비전·텍스트), Gemini API(텍스트 번역 전용). 외부 CLI 로 하는 번역은 external.py."""
from __future__ import annotations

import csv
import io
import json
import os
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from .config import LlmCfg

# 거부 문구. "죄송"만으로는 판정하지 않는다 — すみません 의 정상 번역(죄송합니다)과 구분이 안 된다.
REFUSAL_PATTERNS = [
    r"도와드릴 수 없", r"도움을 드릴 수 없", r"번역할 수 없", r"번역해 드릴 수 없", r"제공할 수 없",
    r"응답할 수 없", r"답변할 수 없", r"부적절한 (?:내용|요청|콘텐츠)", r"정책에 (?:위배|어긋)",
    r"I can(?:'|no)t (?:help|assist|translate|provide)", r"I cannot (?:help|assist|translate|provide)",
    r"I'm sorry,? but", r"I am sorry,? but", r"not able to (?:help|assist|translate)", r"unable to (?:help|assist|translate)",
    r"inappropriate content", r"explicit content", r"against .*polic",
    r"申し訳ありませんが", r"翻訳できません", r"お手伝いできません",
]
_REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)
_HANGUL_RE = re.compile(r"[가-힣]")
# 번역할 말이 있는 글자. ー 와 ・ 는 뺀다: "・051", "ーーー" 는 옮길 말이 없어 어떤 모델의 답도 통과하지 못했다
_JA_RE = re.compile(r"[ぁ-ゖァ-ヺ一-鿿]")


CLI_BACKENDS = {"claude": "Claude", "codex": "Codex", "agy": "Antigravity"}     # 구독으로 쓰는 CLI(로컬 LLM 합계에서 뺀다)


@dataclass
class TokenRow:
    page: str
    stage: str
    model: str
    prompt: int         # 입력 토큰(이미지 포함). Ollama 는 앞 호출과 같은 앞부분을 캐시로 건너뛰면 그만큼 적게 센다
    output: int         # 출력 토큰
    images: int
    seconds: float
    cost_usd: float | None = None   # 값을 알려 주는 백엔드(claude CLI)만. API 정가 기준
    backend: str = "ollama"         # ollama | gemini | claude | codex | agy
    cache_read: int = 0             # 입력 중 캐시에서 읽은 토큰(claude)
    cache_write: int = 0            # 입력 중 캐시에 새로 쓴 토큰(claude)
    thinking: int = 0               # 출력 중 생각 토큰(claude)


class TokenLog:
    """LLM 호출마다 토큰 수를 모은다. 파이프라인이 page·stage 를 붙여 두면 어느 단계가 얼마나 쓰는지 볼 수 있다.

    --debug 로 돌리면 작업 폴더에 tokens.csv 를 남기고 장마다·단계마다 합계를 찍는다."""

    def __init__(self) -> None:
        import threading

        self.rows: list[TokenRow] = []
        self._lock = threading.Lock()       # Claude 검수는 여러 장을 동시에 보낸다
        self.page = ""
        self.stage = ""

    def reset(self) -> None:
        self.rows.clear()
        self.page = self.stage = ""

    def add(self, model: str, prompt: int | None, output: int | None, images: int, seconds: float,
            cost_usd: float | None = None, backend: str = "ollama", cache_read: int = 0, cache_write: int = 0,
            thinking: int = 0, page: str | None = None, stage: str | None = None) -> None:
        """page·stage 를 주면 그 값을 쓴다(여러 스레드에서 부를 때. self.page·stage 는 스레드끼리 공유된다)."""
        with self._lock:
            self.rows.append(TokenRow(self.page if page is None else page, self.stage if stage is None else stage, model, int(prompt or 0), int(output or 0), images,
                                      round(seconds, 2), cost_usd, backend, cache_read, cache_write, thinking))

    @contextmanager
    def scope(self, page: str | None = None, stage: str | None = None):
        """with TOKENS.scope(stage="번역"): ... 안에서 부른 호출에 page·stage 를 붙인다."""
        old = (self.page, self.stage)
        if page is not None:
            self.page = page
        if stage is not None:
            self.stage = stage
        try:
            yield
        finally:
            self.page, self.stage = old

    def total(self, rows: list[TokenRow] | None = None) -> dict[str, Any]:
        rows = self.rows if rows is None else rows
        costs = [r.cost_usd for r in rows if r.cost_usd is not None]
        return {"calls": len(rows), "prompt": sum(r.prompt for r in rows), "output": sum(r.output for r in rows),
                "seconds": sum(r.seconds for r in rows), "cost_usd": sum(costs) if costs else None,
                "cache_read": sum(r.cache_read for r in rows), "cache_write": sum(r.cache_write for r in rows),
                "thinking": sum(r.thinking for r in rows)}

    def cost(self, backend: str = "claude") -> float:
        """지금까지 그 백엔드에 든 금액(API 정가 기준)."""
        with self._lock:
            return sum(r.cost_usd or 0.0 for r in self.rows if r.backend == backend)

    def by(self, key: str, rows: list[TokenRow] | None = None) -> dict[str, dict[str, Any]]:
        rows = self.rows if rows is None else rows
        groups: dict[str, list[TokenRow]] = {}
        for r in rows:
            groups.setdefault(getattr(r, key) or "-", []).append(r)
        return {k: self.total(v) for k, v in groups.items()}

    def page_line(self, page: str) -> str:
        """한 장의 로컬 LLM 토큰 요약 한 줄(Claude 검수는 review.usage_line 이 따로 찍는다)."""
        rows = [r for r in self.rows if r.page == page and r.backend not in CLI_BACKENDS]
        if not rows:
            return ""
        t = self.total(rows)
        parts = " ".join(f"{k} {v['prompt']:,}/{v['output']:,}" for k, v in self.by("stage", rows).items())
        return f"토큰 입력 {t['prompt']:,} · 출력 {t['output']:,} · 호출 {t['calls']} ({parts})"

    def claude_lines(self) -> list[str]:
        """Claude CLI 합계(늘 찍는다). 호출이 없으면 빈 목록."""
        rows = [r for r in self.rows if r.backend == "claude"]
        if not rows:
            return []
        t = self.total(rows)
        n = len(rows)
        pages = len({r.page for r in rows if r.page}) or n
        cost = t["cost_usd"] or 0.0
        return [f"Claude 합계: {pages}장·호출 {n}번 · 입력 {t['prompt']:,}(캐시 쓰기 {t['cache_write']:,}·읽기 {t['cache_read']:,})"
                f" · 출력 {t['output']:,}(생각 {t['thinking']:,}) · ${cost:.3f} (호출당 ${cost / n:.3f},"
                f" 입력 {t['prompt'] // n:,} · 출력 {t['output'] // n:,}) · 호출 시간 합 {t['seconds']:.0f}s",
                "  (금액은 API 정가 기준이다. 구독으로 쓰면 그만큼 사용 한도가 줄어든다)"]

    def cli_lines(self) -> list[str]:
        """Codex·Antigravity 합계. 금액은 CLI 가 알려 주지 않아 토큰만 적는다. 호출이 없으면 빈 목록."""
        out = []
        for key, name in CLI_BACKENDS.items():
            rows = [r for r in self.rows if r.backend == key]
            if key == "claude" or not rows:
                continue
            t, n = self.total(rows), len(rows)
            out.append(f"{name} 합계: {len({r.page for r in rows if r.page}) or n}장·호출 {n}번 · 입력 {t['prompt']:,}"
                       f"(캐시 읽기 {t['cache_read']:,}) · 출력 {t['output']:,}(생각 {t['thinking']:,})"
                       f" · 호출 시간 합 {t['seconds']:.0f}s")
        return out

    def summary_lines(self) -> list[str]:
        """로컬 LLM(Ollama 등) 합계. 첫 줄은 늘, 나머지(단계·모델별)는 --debug 일 때 찍는다."""
        rows = [r for r in self.rows if r.backend not in CLI_BACKENDS]
        if not rows:
            return []
        t = self.total(rows)
        pages = len({r.page for r in rows if r.page}) or 1
        out = [f"로컬 LLM 토큰 합계: 입력 {t['prompt']:,} · 출력 {t['output']:,} · 호출 {t['calls']} "
               f"(장당 입력 {t['prompt'] // pages:,} · 출력 {t['output'] // pages:,})"]
        for k, v in sorted(self.by("stage", rows).items(), key=lambda kv: -kv[1]["prompt"]):
            out.append(f"  {k:8} 입력 {v['prompt']:>10,} · 출력 {v['output']:>8,} · 호출 {v['calls']:>4} · {v['seconds']:.0f}s")
        for k, v in self.by("model", rows).items():
            out.append(f"  [{k}] 입력 {v['prompt']:,} · 출력 {v['output']:,}")
        return out

    def save_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["page", "stage", "backend", "model", "prompt_tokens", "cache_read", "cache_write",
                        "output_tokens", "thinking_tokens", "images", "seconds", "cost_usd"])
            for r in self.rows:
                w.writerow([r.page, r.stage, r.backend, r.model, r.prompt, r.cache_read, r.cache_write, r.output,
                            r.thinking, r.images, r.seconds, "" if r.cost_usd is None else r.cost_usd])


TOKENS = TokenLog()


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def extract_json(text: str) -> dict[str, Any]:
    """모델이 JSON 앞뒤에 잡담을 붙였을 때를 대비해 첫 { ... } 블록을 파싱."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    raise ValueError(f"JSON 파싱 실패: {text[:200]!r}")


class OllamaClient:
    def __init__(self, cfg: LlmCfg):
        import ollama

        self.cfg = cfg
        self.client = ollama.Client(host=cfg.ollama_host)

    def chat_json(
        self,
        model: str,
        prompt: str,
        images: list[Image.Image] | None = None,
        schema: dict[str, Any] | None = None,
        system: str | None = None,
        num_ctx: int = 8192,
        num_predict: int | None = None,
    ) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        msg: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            msg["images"] = [png_bytes(im) for im in images]
        messages.append(msg)
        options: dict[str, Any] = {"temperature": self.cfg.temperature, "num_ctx": num_ctx}
        if num_predict:
            options["num_predict"] = num_predict     # 같은 글자를 끝없이 반복하는 폭주를 끊는다
        kwargs: dict[str, Any] = dict(
            model=model,
            messages=messages,
            format=schema or "json",
            options=options,
        )
        t0 = time.time()
        try:
            resp = self.client.chat(think=False, **kwargs)
        except Exception as e:  # think 파라미터를 모르는 모델/버전
            if "think" in str(e).lower():
                resp = self.client.chat(**kwargs)
            else:
                raise
        TOKENS.add(model, getattr(resp, "prompt_eval_count", 0), getattr(resp, "eval_count", 0),
                   len(images or []), time.time() - t0)
        return extract_json(resp.message.content or "")

    def chat_text(self, model: str, prompt: str, system: str | None = None) -> str:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        t0 = time.time()
        resp = self.client.chat(model=model, messages=messages,
                                options={"temperature": self.cfg.temperature})
        TOKENS.add(model, getattr(resp, "prompt_eval_count", 0), getattr(resp, "eval_count", 0), 0, time.time() - t0)
        return resp.message.content or ""


class GeminiClient:
    """무료 등급 주의: 입력이 구글 제품 개선에 사용되며 성인물 입력은 약관 위반이다."""

    def __init__(self, cfg: LlmCfg):
        from google import genai

        key = os.environ.get(cfg.gemini_api_key_env)
        if not key:
            raise RuntimeError(f"환경변수 {cfg.gemini_api_key_env} 가 없습니다.")
        self.cfg = cfg
        self.client = genai.Client(api_key=key)

    def chat_json(self, model, prompt, images=None, schema=None, system=None, num_ctx=None, num_predict=None):
        from google.genai import types

        if schema:                              # 답 형식을 강제하지 않으므로 글로 알려 준다
            prompt += "\n\n답의 JSON 스키마: " + json.dumps(schema, ensure_ascii=False)
        contents: list[Any] = [prompt]
        for im in images or []:
            contents.append(types.Part.from_bytes(data=png_bytes(im), mime_type="image/png"))
        t0 = time.time()
        r = self.client.models.generate_content(
            model=model or self.cfg.gemini_model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                temperature=self.cfg.temperature,
            ),
        )
        um = getattr(r, "usage_metadata", None)
        TOKENS.add(model or self.cfg.gemini_model, getattr(um, "prompt_token_count", 0),
                   getattr(um, "candidates_token_count", 0), len(images or []), time.time() - t0, backend="gemini")
        return extract_json(r.text or "")


def make_client(cfg: LlmCfg):
    """외부 CLI(external_model)는 검수 설정도 필요해 pipeline.client 가 external.ExternalClient 를 따로 만든다."""
    if cfg.backend == "gemini":
        return GeminiClient(cfg)
    return OllamaClient(cfg)


def looks_refused(text_ja: str, text_ko: str) -> bool:
    """거부·순화 판정. 빈 출력, 거부 문구, 원문이 있는데 한글이 없는 경우."""
    if not text_ja.strip():
        return False
    if not text_ko.strip():
        return True
    if _REFUSAL_RE.search(text_ko):
        return True
    if not _HANGUL_RE.search(text_ko) and _JA_RE.search(text_ja):
        return True
    return False
