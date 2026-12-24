"""한 권의 대사를 순서대로 모아 Claude 에 한 번 보내, 주고받는 말의 흐름·말투·호칭을 맞춘 결과를 전후로 비교한다(시험용).

작업 폴더는 읽기만 한다. 그림은 보내지도 다시 그리지도 않는다.
사용: python bench_dialogue_polish.py "작품 폴더 이름 일부"
결과: output/bench_dialogue_polish/{result.json, compare.md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from skaldi.config import ROOT, load_config
from skaldi.normalize import leftover_cjk, normalize_ko
from skaldi.page import Page
from skaldi.review import budget_ok, call_claude, usage_line

OUT = ROOT / "output" / "bench_dialogue_polish"
SCHEMA = {"type": "object", "required": ["characters", "fixes"], "properties": {
    "characters": {"type": "array", "items": {"type": "object", "required": ["name", "speech"], "properties": {
        "name": {"type": "string"}, "speech": {"type": "string"}}}},
    "fixes": {"type": "array", "items": {"type": "object", "required": ["page", "id", "ko", "why"], "properties": {
        "page": {"type": "string"}, "id": {"type": "integer"}, "ko": {"type": "string"}, "why": {"type": "string"}}}}}}
PROMPT = """일본 만화 한 권의 한국어 번역을 처음부터 끝까지 이어 읽고 대사의 흐름을 다듬는다. 이미 한 쪽씩 따로 번역·검수했기 때문에,
쪽이 바뀌면 말투·호칭이 달라지거나 묻고 답하는 말이 어긋난 곳이 있을 수 있다.

먼저 characters 에 주요 인물과 말투(누구에게 존댓말·반말을 쓰는지, 서로 부르는 호칭)를 한 줄씩 정리한다.
그다음 그 기준과 앞뒤 대사에 비추어 어색한 곳만 fixes 에 넣는다:
- 같은 인물의 말투·호칭이 앞뒤와 다른 곳, 묻고 답하는 말이 맞물리지 않는 곳, 문장이 여러 칸에 나뉘었는데 이어지지 않는 곳,
  주어·대상을 앞뒤 문맥과 다르게 옮긴 곳, 직역투라 대화로 어색한 곳, 같은 낱말·이름의 표기가 흔들리는 곳.
- 원문(ja)의 뜻·감정·수위는 바꾸지 않는다. 원문에 없는 내용을 보태지 않는다. 원문이 일부러 말투를 바꾼 곳은 그대로 둔다.
- 말풍선에 들어가야 하니 지금 번역보다 두세 글자 넘게 길어지지 않게 한다.
- 원문은 판독기가 읽어 틀릴 수 있고, 그림이 없어 말한 사람을 알 수 없을 때가 있다. 확실하지 않으면 고치지 않는다.
- 취향 차이일 뿐인 것은 넣지 않는다. ko 에는 번역문만, why 는 20자 안팎으로 짧게.

형식: '## 쪽' 아래에 '번호 | 원문 | 지금 번역' 이 읽는 순서대로 있다. JSON 으로만 답한다.

"""


def main() -> None:
    work = next(p for p in sorted((ROOT / "output").iterdir()) if sys.argv[1] in p.name and (p / "json").is_dir())
    one = lambda s: " ".join(s.split())   # noqa: E731
    lines, now, order = [], {}, []
    for f in sorted((work / "json").glob("*.json")):
        rs = [r for r in Page.load(f).ordered() if r.render and r.text_ko.strip()]
        if rs:
            lines.append(f"## {f.stem}")
        for r in rs:
            lines.append(f"{r.id} | {one(r.text_ja)} | {one(r.text_ko)}")
            now[(f.stem, r.id)] = (one(r.text_ja), one(r.text_ko))
            order.append((f.stem, r.id))
    cfg = load_config()
    cfg.review.backend = "claude"
    ok, why = budget_ok(cfg, 0.4)
    print(f"{work.name}\n대사 {len(now)}개, {sum(map(len, lines)):,}자 · 한도: {why}", flush=True)
    if not ok:
        return
    data, usage, err = call_claude(cfg, [{"type": "text", "text": PROMPT + "\n".join(lines)}], SCHEMA, model=cfg.review.model,
                                   effort=cfg.review.effort, timeout=900, stage="Claude 대사 다듬기")
    print(usage_line(usage, "Claude 대사 다듬기"), err, flush=True)
    if err or not data:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps({"work": work.name, "usage": usage, **data}, ensure_ascii=False, indent=1), encoding="utf-8")
    fixes, bad = {}, []
    for x in data["fixes"]:
        k = (str(x["page"]), x["id"])
        ko = normalize_ko(x["ko"])
        if k not in now or not ko or leftover_cjk(ko):
            bad.append(x)
        elif ko != now[k][1]:
            fixes[k] = (ko, x["why"])
    md = [f"# 대사 다듬기 전후\n\n{work.name}\n", f"대사 {len(now)}개 중 {len(fixes)}개 고침 · 쓸 수 없는 제안 {len(bad)}개\n", "## 인물과 말투\n"]
    md += [f"- **{c['name']}**: {c['speech']}" for c in data["characters"]]
    md += ["\n## 고친 대사\n", "| 쪽·번호 | 원문 | 전 | 후 | 이유 |", "|---|---|---|---|---|"]
    esc = lambda s: s.replace("|", "/")   # noqa: E731
    for k in order:
        if k in fixes:
            md.append(f"| {k[0]}·{k[1]} | {esc(now[k][0])} | {esc(now[k][1])} | {esc(fixes[k][0])} | {esc(fixes[k][1])} |")
    (OUT / "compare.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    grow = [len(v[0]) - len(now[k][1]) for k, v in fixes.items()]
    print(f"고침 {len(fixes)} · 버림 {len(bad)} · 4자 이상 길어짐 {sum(g >= 4 for g in grow)}")


if __name__ == "__main__":
    main()
