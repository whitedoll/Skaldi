"""qwen3.8 27B 손글씨 식자를 빠르게 하는 방법 비교: 양자화(Q4/Q2) × 답 형식(SVG 전체 / 글자 배치만).

배치만 받는 방식은 모델이 '글자|x|y|크기|기울기' 만(좌표만 방식은 숫자만) 쓰고 SVG 는 코드가 만든다(출력 토큰이 줄고, 깨진 SVG·글자를 덮는 테두리가 없다).
bench_lettering_local.py 의 쪽·채점·비교표를 그대로 쓴다. 결과: output/bench_lettering_speed/
"""
from __future__ import annotations

import collections
import json
import re
import shutil
import subprocess
import sys
import time
from html import escape
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

import bench_lettering_local as B
from skaldi import lettering as LT
from skaldi import review as R
from skaldi.config import ROOT, load_config

PAGES = ["4363717:008", "4368007:042", "4368007:015", "tachibana omina:005", "tachibana omina:020", "tachibana omina:010"]
Q4, Q2 = "qwen3.8:27b", "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL"
RUNS = {"Q4-배치만": (Q4, "layout"), "Q2-SVG": (Q2, ""), "Q2-배치만": (Q2, "layout"), "Q2-좌표만": (Q2, "xy")}
CTX = 10240
SCHEMA = {"type": "object", "required": ["regions"], "properties": {"regions": {"type": "array", "items": {
    "type": "object", "required": ["id", "bold", "outline", "glyphs"], "properties": {
        "id": {"type": "integer"}, "bold": {"type": "boolean"}, "outline": {"type": "string"},
        "glyphs": {"type": "array", "items": {"type": "string"}}}}}}}
RULES = """답 형식: SVG 는 쓰지 않는다. 글자 배치만 JSON 으로 답하면 프로그램이 그린다.
- 영역마다 id, bold(원문 획이 굵으면 true), outline(원문 글자에 테두리가 있으면 그 색 "#ffffff", 없으면 ""), glyphs.
- glyphs 는 번역 글을 한 글자씩 차례로 "글자|x|y|크기|기울기" 로 적는다. x 는 글자 가운데, y 는 기준선(원래 크기 좌표), 크기는 px, 기울기는 -25~25.
- 번역의 모든 글자와 문장부호(?!~…♡)를 하나도 빠뜨리지 않는다. 빈칸만 뺀다.
- 세로로 긴 자리는 위에서 아래로 쌓는다. 글자는 모두 box 안에 들어간다."""
last: dict = {}


def to_svg(data: dict, text: str) -> str:
    w, h = map(int, re.search(r'width="(\d+)" height="(\d+)"', text).groups())
    info = {d["id"]: d for d in json.loads(re.search(r"^\[\{.*\}\]$", text, re.M).group(0))}
    out = []
    for g in data["regions"]:
        d = info.get(g["id"])
        if d is None:
            continue
        fill = d["fill"] or "#000000"
        line = d["outline"] or (g["outline"] if re.fullmatch(r"#[0-9a-fA-F]{6}", g["outline"]) else "")
        under, over = [], []
        for s in g["glyphs"]:
            try:
                ch, x, y, size, rot = s.rsplit("|", 4)
                x, y, size, rot = float(x), float(y), float(size), max(-25.0, min(25.0, float(rot)))
            except ValueError:
                continue
            font = "NanumSquareRound" if d["style"] == "plain" else "Nanum Brush Script"
            font = "Jua" if re.search("[♡♥❤]", ch) else font
            a = (f'x="{x:g}" y="{y:g}" font-family="{font}" font-size="{size:g}" text-anchor="middle" '
                 f'stroke-linejoin="round" transform="rotate({rot:g} {x:g} {y:g})"')
            bold = size * 0.06 if g["bold"] and d["style"] != "plain" else 0
            if line:                              # 테두리는 모든 글자 아래에 먼저 깐다
                under.append(f'<text {a} fill="{line}" stroke="{line}" stroke-width="{size * 0.18 + bold:.1f}">{escape(ch)}</text>')
            over.append(f'<text {a} fill="{fill}" stroke="{fill}" stroke-width="{bold:.1f}">{escape(ch)}</text>')
        out += under + over
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">{"".join(out)}</svg>'


def compact_call(cfg, content, schema, **kw):
    text = content[-1]["text"]
    new = text[:text.index("SVG 규칙:")] + RULES
    data, usage, err = R._call_ollama(cfg, [*content[:-1], {"type": "text", "text": new}], SCHEMA, timeout=kw["timeout"])
    if err or not data:
        return None, usage, err or "답 없음"
    return {"svg": to_svg(data, text)}, usage, ""


XY_RULES = """답 형식: 글자도 SVG 도 쓰지 않는다. 글자마다 놓을 자리만 JSON 숫자로 답하면 프로그램이 그린다.
- 영역마다 "r번호": {{"bold": 원문 획이 굵으면 true, "outline": 원문 글자에 테두리가 있으면 "#ffffff" 없으면 "", "pos": [[x, y, 크기, 기울기], ...]}}.
- pos 는 아래 글자 목록과 같은 차례·같은 개수다. x 는 글자 가운데, y 는 기준선(원래 크기 좌표), 크기는 px, 기울기는 -25~25.
- 세로로 긴 자리는 위에서 아래로 쌓는다. 글자는 box 를 꽉 채우되 밖으로 나가지 않는다.
글자 목록:
{chars}"""


def fit_box(pos: list, box: list[int]) -> list:
    """글자 묶음을 통째로 늘리거나 줄이고 옮겨 원문 자리(box) 가운데를 채운다(모양·상대 크기는 그대로)."""
    xs = [v for x, y, s, _ in pos for v in (x - s * 0.42, x + s * 0.42)]
    ys = [v for x, y, s, _ in pos for v in (y - s * 0.75, y + s * 0.15)]
    k = min((box[2] - box[0]) / max(1, max(xs) - min(xs)), (box[3] - box[1]) / max(1, max(ys) - min(ys)))
    k = max(0.3, min(2.5, k))
    cx, cy, bx, by = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return [[round(bx + (x - cx) * k, 1), round(by + (y - cy) * k, 1), round(s * k, 1), r] for x, y, s, r in pos]


def xy_call(cfg, content, schema, **kw):
    text = content[-1]["text"]
    info = json.loads(re.search(r"^\[\{.*\}\]$", text, re.M).group(0))
    chars = {d["id"]: [c for c in d["ko"] if not c.isspace()] for d in info}
    props = {f"r{i}": {"type": "object", "required": ["bold", "outline", "pos"], "properties": {
        "bold": {"type": "boolean"}, "outline": {"type": "string", "enum": ["", "#ffffff"]},
        "pos": {"type": "array", "minItems": len(c), "maxItems": len(c), "items": {
            "type": "array", "minItems": 4, "maxItems": 4, "items": {"type": "integer"}}}}} for i, c in chars.items()}
    rules = XY_RULES.format(chars="\n".join(f"r{i} ({len(c)}개): {' '.join(c)}" for i, c in chars.items()))
    data, usage, err = R._call_ollama(cfg, [*content[:-1], {"type": "text", "text": text[:text.index("SVG 규칙:")] + rules}],
                                      {"type": "object", "required": list(props), "properties": props}, timeout=kw["timeout"])
    if err or not data:
        return None, usage, err or "답 없음"
    regions = []
    for d in info:
        g = data[f"r{d['id']}"]
        pos = fit_box([[x, y, max(8, s), r] for x, y, s, r in g["pos"]], d["box"])
        regions.append({"id": d["id"], "bold": g["bold"], "outline": g["outline"],
                        "glyphs": [f"{c}|{x}|{y}|{s}|{r}" for c, (x, y, s, r) in zip(chars[d["id"]], pos)]})
    return {"svg": to_svg({"regions": regions}, text)}, usage, ""


def missing(svg: str, rs) -> str:
    """문장부호까지 세어 빠진 글자."""
    norm = lambda s: re.sub(r"\s", "", s.replace("…", "...").replace("~", "~").replace("！", "!").replace("？", "?"))   # noqa: E731
    want = collections.Counter(norm("".join(r.text_ko for r in rs)))
    got = collections.Counter(norm(B.html.unescape("".join(re.findall(r">([^<]*)<", svg)))))
    return "".join((want - got).elements())


def main() -> None:
    B.OUT = ROOT / "output" / "bench_lettering_speed"
    B.OUT.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "output/bench_lettering_local/qwen3.8-27B", B.OUT / "Q4-SVG(지금)", dirs_exist_ok=True)
    files = LT._font_files(load_config())
    pages = []
    for spec in PAGES:
        _, page, src = B.find_page(spec)
        rs = [r for r in LT.items(page) if not LT.is_plain(r)]
        im = Image.open(src).convert("RGB")
        a = np.asarray(im)
        pages.append((spec, src, rs, im, Image.fromarray(cv2.inpaint(a, LT.erase_mask(a, rs, page.layout), 5, cv2.INPAINT_TELEA))))
    orig = R.call_claude
    for label in sys.argv[1:] or RUNS:
        model, compact = RUNS[label]
        cfg = load_config()
        rc = cfg.review
        rc.backend, rc.local_model, rc.local_keep_alive, rc.local_ctx = "ollama", model, "10m", CTX
        rc.letter_rounds, rc.timeout, rc.local_predict = 1, 300, 3000
        R.call_claude = {"layout": compact_call, "xy": xy_call}.get(compact, orig)
        (B.OUT / label).mkdir(exist_ok=True)
        for spec, src, rs, im, erased in pages:
            f = B.OUT / label / f"{B.pid(spec)}.json"
            if f.exists():
                continue
            svg, usages, err, secs = B.call(cfg, model, src, im, erased, rs)
            m = B.measure(svg, rs, im.size, files) if svg else {"ok": False, "why": err}
            f.write_text(json.dumps({"model": model, "seconds": secs, "error": err, "usage": usages, "svg": svg, "measure": m},
                                    ensure_ascii=False, indent=1), encoding="utf-8")
            u = usages[0] if usages else {}
            print(time.strftime("%H:%M:%S"), label, spec, f"{secs}s (올리기 {u.get('load_seconds')}s) 입력 {u.get('input')} 출력 {u.get('output')}",
                  json.dumps(m, ensure_ascii=False), flush=True)
        subprocess.run(["ollama", "stop", model], capture_output=True)
    labels = ["Q4-SVG(지금)", *RUNS]
    B.sheet(SimpleNamespace(model=[f"{x}=x" for x in labels], page=PAGES), files)
    for lb in labels:
        for spec, _, rs, _, _ in pages:
            p = B.OUT / lb / f"{B.pid(spec)}.json"
            rec = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
            u = (rec.get("usage") or [{}])[0]
            print(lb, spec, "빠진 글자:", repr(missing(rec["svg"], rs)) if rec.get("svg") else "실패", "| 모델 시간", u.get("seconds"), "출력", u.get("output"))


if __name__ == "__main__":
    main()
