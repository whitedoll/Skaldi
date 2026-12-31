"""번역을 누가 할지 고른다: 내 PC 의 모델(Ollama) 또는 이 PC 에 깔린 외부 CLI(Claude·Codex·Antigravity).

  uv run python scripts/choose_translator.py                  # 목록을 보고 번호로 고른다
  uv run python scripts/choose_translator.py --model local    # 묻지 않고 정한다(local 또는 sonnet, codex:…, agy:…)

고른 모델에 짧은 대사를 보내 로그인까지 확인한 뒤 config.yaml 의 llm.external_model 에 적는다.
종료 코드: 0 외부 모델, 3 내 PC, 1 고르지 못함(setup.ps1 이 보고 Ollama 를 깔지 정한다).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from skaldi.config import ROOT as CONFIG_ROOT, check_text, load_config  # noqa: E402
from skaldi.providers import NAMES, installed, list_models  # noqa: E402

LOCAL = 3
GUIDE = ("  외부 모델을 쓰려면 아래 가운데 하나를 설치하고 로그인한 뒤 다시 실행하세요.\n"
         "    Claude       https://claude.com/claude-code\n"
         "    Codex        https://developers.openai.com/codex/cli\n"
         "    Antigravity  https://antigravity.google")


def save(model: str) -> None:
    """config.yaml 의 그 줄만 고친다(주석과 다른 값은 그대로)."""
    path = CONFIG_ROOT / "config.yaml"
    raw = path.read_bytes().decode("utf-8")
    new, n = re.subn(r"(?m)^(  external_model:[ \t]*)(\"[^\"\r\n]*\"|[^\s#]*)", lambda m: f'{m[1]}"{model}"', raw, count=1)
    if not n:
        new, n = re.subn(r"(?m)^llm:[ \t]*(\r?)$", lambda m: f'llm:{m[1]}\n  external_model: "{model}"{m[1]}', raw, count=1)
    if not n or check_text(new)[0] or new.count("external_model:") < 1:
        raise SystemExit("config.yaml 을 고치지 못했습니다. llm.external_model 을 직접 적으세요.")
    if new != raw:
        path.write_bytes(new.encode("utf-8"))


def test(model: str) -> str:
    """짧은 대사를 번역해 본다. 되면 빈 문자열, 아니면 이유."""
    from skaldi.external import ExternalClient, check

    cfg = load_config()
    cfg.llm.external_model = model
    if why := check(cfg):
        return why
    schema = {"type": "object", "properties": {"ko": {"type": "string"}}, "required": ["ko"]}
    try:
        ko = ExternalClient(cfg).chat_json(model, "다음 일본어를 한국어로 번역해 ko 에 넣어라: おはよう", schema=schema)["ko"]
    except Exception as e:  # noqa: BLE001
        return str(e)
    print(f"  확인: おはよう → {ko}")
    return ""


def ask(cfg) -> str:
    """번호로 고른 모델 이름. 그냥 Enter 는 지금 설정."""
    found = installed(cfg)
    print("  이 PC 에 깔린 CLI: " + (", ".join(NAMES[p] for p in found) if found else "없음"))
    if not found:
        print(GUIDE)
    rows = [("내 PC 에서 번역 (Ollama + gemma4, 약 23GB 내려받기, 대사가 밖으로 나가지 않음)", "local"),
            *(list_models(cfg, only_installed=True) if found else [])]
    now = cfg.llm.external_model or "local"
    if now not in [m for _, m in rows]:
        rows.append((f"지금 설정 · {now}", now))
    print("\n  번역을 누가 할까요? 외부 모델은 대사가 그 회사로 전송되고 구독 사용량을 씁니다.")
    for i, (name, model) in enumerate(rows, 1):
        print(f"   {i:2}. {name}" + ("  ← 지금 설정" if model == now else ""))
    while True:
        s = input("  번호 (그냥 Enter 는 지금 설정): ").strip()
        if not s:
            return now
        if s.isdigit() and 1 <= int(s) <= len(rows):
            return rows[int(s) - 1][1]
        print("  목록의 번호를 적어 주세요.")


def main() -> int:
    ap = argparse.ArgumentParser(description="번역을 맡길 모델을 고른다")
    ap.add_argument("--model", default=None, help="묻지 않고 정한다: local 또는 외부 모델 이름")
    args = ap.parse_args()
    while True:
        try:
            model = args.model or ask(load_config())
        except (EOFError, KeyboardInterrupt):
            print("\n  고르지 않아 지금 설정을 그대로 둡니다.")
            return 0 if load_config().llm.external_model else LOCAL
        if model == "local":
            save("")
            print("  번역: 내 PC")
            return LOCAL
        print(f"  {model} 을(를) 불러 봅니다...")
        why = test(model)
        if not why:
            save(model)
            print(f"  번역: {model} (config.yaml 의 llm.external_model)")
            return 0
        print(f"  쓸 수 없습니다: {why}\n  CLI 를 한 번 실행해 로그인했는지 확인하세요.")
        if args.model:
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
