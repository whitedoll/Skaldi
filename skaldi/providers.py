"""Claude 말고 다른 회사의 CLI(Codex, Antigravity)로 검수 단계를 부른다.

모델 이름 앞에 어느 CLI 인지 붙인다. 앞에 아무것도 없으면 Claude 다(예전 설정과 같다).

  sonnet                     Claude CLI (claude -p)
  codex:gpt-5.6-luna         OpenAI Codex CLI (codex exec)
  agy:gemini-4-neon-medium   Google Antigravity CLI (agy, 예전 Gemini CLI 의 후속)
  ollama:qwen3-vl:8b-instruct  내 컴퓨터의 Ollama

세 CLI 모두 코딩 에이전트라 그대로 부르면 파일을 뒤지거나 명령을 실행할 수 있다. 빈 임시 폴더에서 읽기 전용(샌드박스)으로
부르고 세션을 남기지 않는다(agy 는 끄는 옵션이 없어 대화 기록이 agy 쪽에 남는다). 프롬프트는 표준 입력으로 넘긴다 —
Windows 명령줄은 32,767자까지라 한 권 대사나 SVG 가 들어간 글은 인자로 넘길 수 없다.

고른 회사로 대사가 전송된다. 페이지 그림은 review.send 가 허락할 때만 보낸다(sends_page)."""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .config import Config
from .llm import TOKENS, extract_json

NAMES = {"claude": "Claude", "codex": "Codex", "agy": "Antigravity", "ollama": "로컬"}


def split_model(spec: str) -> tuple[str, str]:
    """'codex:gpt-5.6-luna' → ('codex', 'gpt-5.6-luna'). 모르는 앞말은 이름의 일부로 보고 Claude 로 둔다."""
    head, sep, tail = (spec or "").partition(":")
    if sep and head in NAMES:
        return head, tail
    return "claude", spec or ""


def provider(cfg: Config, model: str | None = None) -> str:
    """이 모델(기본은 review.model)을 부를 곳. review.backend=ollama 면 모델 이름과 상관없이 로컬이다."""
    if cfg.review.backend == "ollama":
        return "ollama"
    return split_model(cfg.review.model if model is None else model)[0]


def sends_page(cfg: Config, model: str | None = None) -> bool:
    """이 모델(기본은 review.model)에 페이지 그림을 보내도 되는가(review.send). 아니면 글자와 의심되는 글자 조각만 보낸다."""
    prov = provider(cfg, model)
    if prov == "ollama" or cfg.review.send == "page":
        return True
    return cfg.review.send == "auto" and prov == "claude"


def command(cfg: Config, prov: str) -> str:
    rc = cfg.review
    return {"claude": rc.command, "codex": rc.codex_command, "agy": rc.agy_command}.get(prov, "")


# ---------------------------------------------------------------- 고를 수 있는 모델
CLAUDE_MODELS = ["sonnet", "opus", "haiku"]


def _list_codex(exe: str, cwd: Path) -> list[tuple[str, str]]:
    rc, out, _ = _run([exe, "debug", "models"], "", cwd, 30)
    if rc:
        return []
    return [(str(m.get("display_name") or m["slug"]), m["slug"])
            for m in json.loads(out).get("models", []) if m.get("visibility") == "list"]


def _list_agy(exe: str, cwd: Path) -> list[tuple[str, str]]:
    rc, out, _ = _run([exe, "models"], "", cwd, 30)
    rows = [line.split("\t", 1) for line in out.splitlines() if "\t" in line]      # '모델<탭>이름'
    return [] if rc else [(name.strip(), slug.strip()) for slug, name in rows]


def installed(cfg: Config) -> list[str]:
    """이 PC 에 깔린 외부 CLI: claude, codex, agy 가운데 찾은 것."""
    return [p for p in ("claude", "codex", "agy") if shutil.which(command(cfg, p))]


def list_models(cfg: Config, only_installed: bool = False) -> list[tuple[str, str]]:
    """검수·번역 모델로 고를 수 있는 것 [(화면에 보일 이름, 설정에 적을 이름)]. Codex·Antigravity 는 깔린 CLI 에 직접 묻는다
    (약 5초). 안 깔렸거나 로그인하지 않았으면 그 회사 것만 빠진다. only_installed 면 Claude 도 깔렸을 때만 넣는다."""
    def ask(job) -> list[tuple[str, str]]:
        prov, lister = job
        exe = shutil.which(command(cfg, prov))
        if not exe:
            return []
        try:
            with tempfile.TemporaryDirectory(prefix="skaldi_", ignore_cleanup_errors=True) as d:
                return [(f"{NAMES[prov]} · {name}", f"{prov}:{slug}") for name, slug in lister(exe, Path(d))]
        except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
            return []

    with ThreadPoolExecutor(2) as pool:
        found = list(pool.map(ask, [("codex", _list_codex), ("agy", _list_agy)]))
    claude = [] if only_installed and "claude" not in installed(cfg) else CLAUDE_MODELS
    return [(f"Claude · {m}", m) for m in claude] + [x for part in found for x in part]


# ---------------------------------------------------------------- 답 형식(JSON 스키마)
def strict_schema(s: Any) -> Any:
    """Codex(OpenAI)의 엄격한 스키마로 바꾼다: 객체마다 모든 항목이 required 여야 하고 다른 항목은 금지다.
    없어도 되던 항목은 null 을 허용해 required 에 넣는다(답을 받은 뒤 drop_nulls 로 뺀다)."""
    if not isinstance(s, dict):
        return s
    out = dict(s)
    if "properties" in s:
        need = set(s.get("required") or [])
        out["properties"] = {k: strict_schema(v) if k in need else _nullable(strict_schema(v))
                             for k, v in s["properties"].items()}
        out["required"] = list(s["properties"])
        out["additionalProperties"] = False
    if "items" in s:
        out["items"] = strict_schema(s["items"])
    return out


def _nullable(s: dict[str, Any]) -> dict[str, Any]:
    t = s.get("type")
    types = list(t) if isinstance(t, list) else [t]
    if "null" in types:
        return s
    out = {**s, "type": [*types, "null"]}
    if "enum" in s:
        out["enum"] = [*s["enum"], None]
    return out


def drop_nulls(v: Any, s: Any) -> Any:
    """원래 스키마에서 없어도 되던 항목이 null 로 왔으면 뺀다(받는 쪽은 '없음'으로 다룬다)."""
    if isinstance(v, dict) and isinstance(s, dict) and "properties" in s:
        need, props = set(s.get("required") or []), s["properties"]
        return {k: drop_nulls(x, props.get(k)) for k, x in v.items() if x is not None or k in need}
    if isinstance(v, list) and isinstance(s, dict) and "items" in s:
        return [drop_nulls(x, s["items"]) for x in v]
    return v


def missing_keys(v: Any, s: Any, at: str = "") -> str:
    """답에 꼭 있어야 할 항목이 빠졌거나 모양이 다르면 그 자리, 괜찮으면 빈 문자열."""
    if not isinstance(s, dict):
        return ""
    if "properties" in s:
        if not isinstance(v, dict):
            return at or "(전체)"
        for k in s.get("required") or []:
            if k not in v:
                return f"{at}.{k}".lstrip(".")
        for k, x in v.items():
            if x is not None and (bad := missing_keys(x, s["properties"].get(k), f"{at}.{k}".lstrip("."))):
                return bad
    elif "items" in s:
        if not isinstance(v, list):
            return at
        for i, x in enumerate(v):
            if bad := missing_keys(x, s["items"], f"{at}[{i}]"):
                return bad
    return ""


# ---------------------------------------------------------------- 부르기
def _unpack(content: list[dict[str, Any]], folder: Path, mark) -> tuple[str, list[Path]]:
    """Claude 식 content(이미지·글이 섞인 목록)를 글 하나와 그림 파일들로. 그림 자리에는 mark(번호, 파일) 를 넣어
    글과 그림의 순서를 지킨다('p1' 다음 그림, '영역 #3 원본' 다음 그림)."""
    parts, files = [], []
    for c in content:
        if c.get("type") == "image":
            p = folder / f"img{len(files) + 1:02d}.jpg"
            p.write_bytes(base64.b64decode(c["source"]["data"]))
            files.append(p)
            parts.append(mark(len(files), p))
        elif c.get("type") == "text":
            parts.append(c["text"])
    return "\n".join(parts), files


def _kill_tree(p: subprocess.Popen) -> None:
    """CLI 가 띄운 자식까지 끝낸다. 부모만 죽이면 자식이 출력 관을 쥐고 있어 기다림이 끝나지 않는다."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            os.killpg(p.pid, signal.SIGKILL)
    except OSError:
        pass
    if p.poll() is None:
        p.kill()


def _run(cmd: list[str], text: str, cwd: Path, timeout: int) -> tuple[int, str, str]:
    """(종료 코드, 표준 출력, 표준 오류). 시간을 넘기면 TimeoutExpired."""
    extra: dict[str, Any] = ({"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt"
                             else {"start_new_session": True})
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(cwd),
                         text=True, encoding="utf-8", errors="replace", **extra)
    try:
        out, err = p.communicate(text, timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_tree(p)
        p.communicate()
        raise
    return p.returncode, out, err


def _json_lines(text: str) -> list[dict[str, Any]]:
    out = []
    for line in text.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(ev, dict):
            out.append(ev)
    return out


def _codex(exe: str, content, schema, model: str, effort: str, timeout: int, tmp: Path
           ) -> tuple[Any, dict[str, int], str]:
    text, files = _unpack(content, tmp, lambda n, p: f"[첨부 이미지 {n}]")
    sp = tmp / "schema.json"
    sp.write_text(json.dumps(strict_schema(schema), ensure_ascii=False), encoding="utf-8")
    cmd = [exe, "exec", "--json", "--ephemeral", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
           "-s", "read-only", "--disable", "shell_tool", "-c", "web_search=disabled", "--output-schema", str(sp)]
    if model:
        cmd += ["-m", model]
    if effort:
        cmd += ["-c", f"model_reasoning_effort={effort}"]
    for f in files:
        cmd += ["-i", str(f)]
    rc, out, err = _run([*cmd, "-"], text, tmp, timeout)
    answer, usage, fail = "", {}, ""
    for ev in _json_lines(out):
        kind, item = ev.get("type"), ev.get("item") or {}
        if kind == "item.completed" and item.get("type") == "agent_message":
            answer = item.get("text") or ""
        elif kind == "turn.completed":
            u = ev.get("usage") or {}
            read, write = int(u.get("cached_input_tokens") or 0), int(u.get("cache_write_input_tokens") or 0)
            usage = {"input": max(0, int(u.get("input_tokens") or 0) - read - write), "cache_read": read,
                     "cache_write": write, "output": int(u.get("output_tokens") or 0),
                     "thinking": int(u.get("reasoning_output_tokens") or 0)}
        elif kind == "turn.failed":
            fail = str((ev.get("error") or {}).get("message") or "실패")
        elif kind == "error":
            fail = fail or str(ev.get("message") or "실패")
    if usage and answer:                             # 중간 재시도 알림(error)이 있었어도 끝까지 답했으면 성공이다
        fail = ""
    elif not fail:
        fail = f"결과 없음 (종료 코드 {rc}): {(err or out)[-300:].strip()}"
    return answer, usage, fail


_AGY_EFFORT = re.compile(r"-(low|medium|high|xhigh)$")


def _agy(exe: str, content, schema, model: str, effort: str, timeout: int, tmp: Path
         ) -> tuple[Any, dict[str, int], str]:
    text, _ = _unpack(content, tmp, lambda n, p: f"@{p.name}")      # 작업 폴더 기준 파일 이름을 적으면 그림으로 붙는다
    sp = tmp / "schema.json"
    sp.write_text(json.dumps(schema, ensure_ascii=False), encoding="utf-8")
    cmd = [exe, "--output-format", "json", "--json-schema", str(sp), "--sandbox", "--no-server",
           "--disable-slash-commands"]
    if model:
        cmd += ["--model", model]
    if effort and not _AGY_EFFORT.search(model):     # 모델 이름에 이미 생각 정도가 들어 있으면 그것을 따른다
        cmd += ["--effort", effort]
    rc, out, err = _run(cmd, text, tmp, timeout)
    ev = next((e for e in reversed(_json_lines(out)) if "status" in e), None)
    if ev is None:
        return "", {}, f"결과 없음 (종료 코드 {rc}): {(err or out)[-300:].strip()}"
    u = ev.get("usage") or {}
    read = int(u.get("cache_read_tokens") or 0)
    usage = {"input": max(0, int(u.get("input_tokens") or 0) - read), "cache_read": read, "cache_write": 0,
             "output": int(u.get("output_tokens") or 0), "thinking": int(u.get("thinking_tokens") or 0)}
    if ev.get("status") != "SUCCESS":
        return "", usage, str(ev.get("error") or ev.get("status"))
    return ev.get("structured_output") or ev.get("response") or "", usage, ""


_RUNNERS = {"codex": _codex, "agy": _agy}


def call_cli(cfg: Config, prov: str, content: list[dict[str, Any]], schema: dict[str, Any], *, model: str = "",
             effort: str = "", timeout: int = 300, page: str = "", stage: str = ""
             ) -> tuple[dict[str, Any] | None, dict[str, Any], str]:
    """Codex·Antigravity 를 한 번 부른다. review.call_claude 와 같은 (JSON 답, 토큰, 오류 문구) 를 돌려준다.
    금액은 CLI 가 알려 주지 않으므로 cost_usd 는 None 이다."""
    name = NAMES[prov]
    cmd = command(cfg, prov)
    exe = shutil.which(cmd)
    if not exe:
        return None, {}, f"{name} CLI('{cmd}')를 찾을 수 없음"
    t0 = time.time()
    try:
        with tempfile.TemporaryDirectory(prefix="skaldi_", ignore_cleanup_errors=True) as d:
            raw, used, err = _RUNNERS[prov](exe, content, schema, model, effort, timeout, Path(d))
    except subprocess.TimeoutExpired:
        return None, {}, f"{timeout}초 안에 끝나지 않음"
    except OSError as e:
        return None, {}, f"{name} CLI 를 실행하지 못함: {e}"
    secs = time.time() - t0
    usage: dict[str, Any] = {}
    if used:
        usage = {"backend": prov, "model": model or prov, **used, "cost_usd": None, "seconds": round(secs, 1), "turns": 1}
        TOKENS.add(usage["model"], used["input"] + used["cache_read"] + used["cache_write"], used["output"],
                   sum(c.get("type") == "image" for c in content), secs, backend=prov, cache_read=used["cache_read"],
                   cache_write=used["cache_write"], thinking=used["thinking"], page=page, stage=stage)
    if err:
        return None, usage, f"{name} 오류: {err[:300]}"
    data = raw
    if not isinstance(data, dict):
        try:
            data = extract_json(str(raw))
        except Exception:  # noqa: BLE001
            data = None
    if not isinstance(data, dict):
        return None, usage, f"JSON 으로 답하지 않음(거절일 수 있다): {str(raw)[:200]}"
    data = drop_nulls(data, schema)
    if bad := missing_keys(data, schema):
        return None, usage, f"답 형식이 맞지 않음(빠진 항목: {bad})"
    return data, usage, ""
