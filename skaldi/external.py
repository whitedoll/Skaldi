"""번역을 외부 CLI(Claude·Codex·Antigravity)에 맡긴다(llm.external_model). Ollama·gemma4 가 없어도 돈다.

OllamaClient 와 같은 chat_json 을 갖춰 번역·이름표·효과음 가리기가 그대로 쓴다. 부르는 일은 검수와 같은
review.call_model 이 하고, 대사 글만 보낸다. 사용 한도에 걸리면 wait 일 때는 풀릴 때까지 기다렸다 이어 가고, 아니면
stopped 에 이유를 적는다(pipeline 이 보고 작업을 멈춘다)."""
from __future__ import annotations

import time
from typing import Any

from .config import Config
from .llm import TOKENS

MAX_FAILS = 3               # 잇따라 이만큼 실패하면 로그인 문제 따위로 보고 멈춘다
UNKNOWN_WAIT = 30 * 60      # 풀리는 시각을 모를 때 다시 볼 간격(초)
MAX_WAITS = 12
MARGIN = 120                # 풀리는 시각 뒤 여유(초)


def _own(cfg: Config) -> Config:
    """검수를 로컬로 돌리는 설정(review.backend: ollama)이어도 번역은 external_model 이 맡게 한 사본."""
    cfg = cfg.model_copy(deep=True)
    cfg.review.backend = "claude"
    return cfg


def check(cfg: Config) -> str:
    """부를 수 있으면 빈 문자열, 아니면 이유. CLI 가 깔렸는지만 본다(로그인은 불러 봐야 안다)."""
    from .providers import NAMES, command, provider
    from .review import available

    cfg, model = _own(cfg), cfg.llm.external_model
    if available(cfg, model):
        return ""
    prov = provider(cfg, model)
    return (f"번역을 맡길 {NAMES[prov]} CLI('{command(cfg, prov)}')를 찾을 수 없습니다. 설치하고 로그인하거나, "
            "번역 모델을 로컬로 바꾸세요(설정의 llm.external_model 을 비움)")


class ExternalClient:
    slow_call = True            # 한 번 부르는 데 수 초. translate._ask_failed 가 다시 물을 것을 모아 보낸다

    def __init__(self, cfg: Config, wait: bool = False, log=print):
        self.cfg, self.wait, self.log = _own(cfg), wait, log
        self.stopped = ""
        self._fails = self._waits = 0

    def chat_json(self, model: str, prompt: str, images=None, schema: dict[str, Any] | None = None,
                  system: str | None = None, num_ctx=None, num_predict=None) -> dict[str, Any]:
        from .review import blocked, budget_ok, call_model

        if images:
            raise ValueError("외부 번역 모델에는 그림을 보내지 않는다")
        text = f"{system}\n\n{prompt}" if system else prompt
        while not self.stopped:
            ok, why = budget_ok(self.cfg, 0.0, model)       # Claude 는 review.max_usage_pct 를 넘으면 부르지 않는다
            if ok:
                data, _, err = call_model(self.cfg, [{"type": "text", "text": text}], schema or {"type": "object"},
                                          model=model, effort=self.cfg.llm.external_effort,
                                          timeout=self.cfg.review.timeout, page=TOKENS.page, stage=TOKENS.stage)
                if data is not None and not err:
                    self._fails = 0
                    return data
                why = blocked(self.cfg, model)
                if not why:
                    self._fails += 1
                    if self._fails >= MAX_FAILS:
                        self.stopped = err
                    raise RuntimeError(err)
            self._limit(model, why)
        raise RuntimeError(self.stopped)

    def _limit(self, model: str, why: str) -> None:
        """한도에 걸렸다. 기다리기로 했으면 풀릴 때까지 자고, 아니면 멈춘다."""
        from .providers import provider
        from .review import LIMITS, Budget, resets_at

        if not self.wait or self._waits >= MAX_WAITS:
            self.stopped = why
            return
        self._waits += 1
        at = resets_at(self.cfg)
        now = time.time()
        until = at + MARGIN if at and at > now else now + UNKNOWN_WAIT
        self.log(f"번역이 사용 한도에 걸려 {time.strftime('%m-%d %H:%M', time.localtime(until))} 까지 기다립니다: {why}")
        time.sleep(until - now)
        Budget.hits.pop(provider(self.cfg, model), None)
        LIMITS.clear()                  # 옛 사용률이 남으면 풀린 뒤에도 막힌 것으로 본다
