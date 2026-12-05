"""Claude 단계(검수·손글씨 식자·표지·앞장 판별)를 로컬 비전 모델로 돌려 Claude 결과와 비교한다.

이미 Claude 검수를 마친 작업 폴더를 기준으로 쓴다. 저장된 JSON 을 검수 전 상태로 되돌린 복사본을 모델마다 만들고,
실제 파이프라인 함수(_review_chunk → 검수·반영·다시 그리기·손글씨, _redraw_cover, find_with_claude)를
review.backend=ollama 로 돌린다. Claude 쪽은 다시 부르지 않고 작업 폴더에 남은 결과를 쓴다(사용량 0).

사용:
  python bench_claude_local.py --work "output/<작품>_ko" --pages 006,010 --cover 001 \
      --model ornith=hf.co/unsloth/Ornith-1.0-9B-GGUF:Q6_K --model qwythos=hf.co/empero-ai/Qwythos-9B-v2-GGUF:Q6_K
  --model 이름=모델:text  → 이미지를 빼고 글만 보낸다(비전 없는 모델)
결과: output/bench_claude_local/report.md, compare/<쪽>.jpg (원본 | Claude | 모델들)
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from skaldi.config import load_config
from skaldi.llm import TOKENS
from skaldi.page import Page
from skaldi.pipeline import Pipeline

FONT = Path(__file__).resolve().parent / "fonts" / "NanumSquareRoundEB.ttf"


def pre_review(page: Page) -> Page:
    """Claude 검수가 바꾼 것을 되돌린다: 고친 번역은 before 로, 색 고침은 없앰, Claude 가 찾은 글자·분할 모델 후보는 뺌
    (파이프라인이 다시 넣는다), 손글씨로 바꾼 원본 유지 영역은 다시 원본 유지로."""
    p = copy.deepcopy(page)
    rv = p.review or {}
    by_id = {r.id: r for r in p.regions}
    for f in rv.get("fixes") or []:
        if f.get("id") in by_id:
            by_id[f["id"]].text_ko = f.get("before", by_id[f["id"]].text_ko)
    keep = []
    for r in p.regions:
        r.color_fix = r.outline_fix = None
        if r.notes.startswith("Claude 가 찾은 글자") or r.notes.startswith("분할 모델 후보"):
            continue
        if r.lettering:
            r.lettering, r.render, r.text_ko, r.category = None, False, "", "sfx"
        keep.append(r)
    p.regions = keep
    p.review = None
    p.lettering = None
    p.warnings = [w for w in p.warnings if not w.startswith("검수")]
    return p


def prepare(work: Path, out: Path, stems: list[str]) -> None:
    for sub in ("json", "clean", "layout", "pillow"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for s in stems:
        jp = work / "json" / f"{s}.json"
        if jp.exists():
            pre_review(Page.load(jp)).save(out / "json" / f"{s}.json")
        for sub, ext in (("clean", ".png"), ("layout", ".json")):
            f = work / sub / f"{s}{ext}"
            if f.exists():
                shutil.copy2(f, out / sub / f.name)


def src_of(work: Path, stem: str) -> Path:
    return next(p for p in sorted((work / "src").iterdir()) if p.stem == stem)


def run_model(label: str, model: str, text_only: bool, args, work: Path, root: Path) -> dict:
    out = root / label
    if out.exists():
        shutil.rmtree(out)
    stems = args.pages + ([args.cover] if args.cover else [])
    prepare(work, out, stems)
    cfg = load_config(args.config) if args.config else load_config()
    rc = cfg.review
    rc.enabled, rc.backend, rc.local_model, rc.local_text_only = True, "ollama", model, text_only
    rc.workers, rc.local_keep_alive = 1, args.keep_alive
    if args.predict:
        rc.local_predict = args.predict
    rc.letter_rounds = 1
    cfg.cover.rounds = 1
    pipe = Pipeline(cfg, out_dir=out, debug=False, keep_work=True)
    TOKENS.reset()
    res: dict = {"label": label, "model": model, "text_only": text_only, "pages": {}, "cover": None, "front": None}
    pages = {}
    for s in args.pages:
        src = src_of(work, s)
        page = Page.load(out / "json" / f"{s}.json")
        pipe.render(src, page, ["pillow"])
        pages[src] = page
    t0 = time.time()
    pipe._review_chunk(pages, ["pillow"])
    res["review_wall"] = round(time.time() - t0, 1)
    for src, page in pages.items():
        rv = page.review or {}
        res["pages"][src.stem] = {
            "fixes": rv.get("fixes") or [], "lettered": rv.get("lettered") or [], "colors": rv.get("colors") or [],
            "issues": rv.get("issues") or [], "error": rv.get("error") or "", "usage": rv.get("usage") or {},
            "letter_ok": bool(page.lettering and page.lettering.get("svg")),
            "letter_err": [w for w in page.warnings if "손글씨 식자 실패" in w],
        }
    if args.cover:
        src = src_of(work, args.cover)
        t0 = time.time()
        before = out / "pillow" / src.name
        pipe._redraw_cover(src, ["pillow"])
        res["cover"] = {"ok": before.exists(), "seconds": round(time.time() - t0, 1)}
    if args.front:
        from skaldi.frontmatter import find_with_claude

        imgs = sorted((work / "src").iterdir())
        t0 = time.time()
        try:
            got = find_with_claude(imgs, cfg, log=lambda s: None)
            res["front"] = {"got": sorted(p.stem for p in (got or {})), "raw": {p.stem: v for p, v in (got or {}).items()},
                            "seconds": round(time.time() - t0, 1)}
        except Exception as e:  # noqa: BLE001
            res["front"] = {"error": str(e)[:200]}
    res["tokens"] = [r.__dict__ for r in TOKENS.rows]
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def claude_ref(work: Path, stems: list[str], cover: str | None) -> dict:
    res: dict = {"label": "claude", "pages": {}}
    for s in stems:
        rv = Page.load(work / "json" / f"{s}.json").review or {}
        res["pages"][s] = {"fixes": rv.get("fixes") or [], "lettered": rv.get("lettered") or [],
                           "colors": rv.get("colors") or [], "issues": rv.get("issues") or [],
                           "error": rv.get("error") or "", "usage": rv.get("usage") or {}}
    return res


def montage(work: Path, root: Path, stem: str, labels: list[str], name_of=None) -> Path:
    src = src_of(work, stem)
    cols = [("원본", src), ("Claude", work / "pillow" / src.name)]
    cols += [(lb, root / lb / "pillow" / src.name) for lb in labels]
    h = 1100
    ims = []
    for title, p in cols:
        im = Image.open(p).convert("RGB") if p.exists() else Image.new("RGB", (780, h), (200, 200, 200))
        im = im.resize((int(im.width * h / im.height), h))
        ims.append((title, im))
    W = sum(i.width for _, i in ims) + 10 * (len(ims) - 1)
    canvas = Image.new("RGB", (W, h + 50), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    f = ImageFont.truetype(str(FONT), 34)
    x = 0
    for title, im in ims:
        canvas.paste(im, (x, 50))
        d.text((x + 8, 6), title, font=f, fill=(0, 0, 0))
        x += im.width + 10
    path = root / "compare" / f"{stem}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=85)
    return path


def report(work: Path, root: Path, ref: dict, results: list[dict], args) -> Path:
    L = [f"# Claude ↔ 로컬 모델 비교\n", f"- 기준 작품: `{work.name}`", f"- 쪽: {', '.join(args.pages)}"
         + (f" · 표지 {args.cover}" if args.cover else ""), "- Claude 는 작업 폴더에 남은 결과(다시 부르지 않음)\n"]
    L.append("## 요약\n")
    L.append("| 모델 | 검수 실패 | 고친 번역 | Claude 와 같은 id | 손글씨 판정 | 손글씨 SVG 성공 | 검수 초/쪽 | 손글씨 초/쪽 | 표지 | 앞장 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    cfix = {s: {f["id"] for f in v["fixes"]} for s, v in ref["pages"].items()}
    n_cfix = sum(len(v) for v in cfix.values())
    n_clet = sum(len(v["lettered"]) for v in ref["pages"].values())
    L.append(f"| Claude(sonnet) | 0 | {n_cfix} | — | {n_clet} | — | "
             f"{sum(v['usage'].get('seconds', 0) for v in ref['pages'].values()) / max(1, len(ref['pages'])):.0f} | — | 기존 | — |")
    for r in results:
        ps = r["pages"]
        fails = sum(1 for v in ps.values() if v["error"])
        nfix = sum(len(v["fixes"]) for v in ps.values())
        same = sum(len({f["id"] for f in v["fixes"]} & cfix.get(s, set())) for s, v in ps.items())
        nlet = sum(len(v["lettered"]) for v in ps.values())
        need_letter = [v for v in ps.values() if v["lettered"]]
        lok = sum(1 for v in need_letter if v["letter_ok"])
        tk = r.get("tokens") or []
        rv_s = [t["seconds"] for t in tk if t["stage"] == "Claude 검수"]
        lt_s = [t["seconds"] for t in tk if "식자" in (t["stage"] or "")]
        cov = r.get("cover")
        fr = r.get("front") or {}
        L.append(f"| {r['label']}{' (글만)' if r['text_only'] else ''} | {fails}/{len(ps)} | {nfix} | {same} | {nlet} | "
                 f"{lok}/{len(need_letter)} | {sum(rv_s) / max(1, len(rv_s)):.0f} | "
                 f"{(sum(lt_s) / max(1, len(lt_s))) if lt_s else 0:.0f} | "
                 f"{'그림' if cov and cov['ok'] else ('실패' if cov else '-')} | {fr.get('got', fr.get('error', '-'))} |")
    L.append("\n## 쪽별\n")
    for s in args.pages:
        L.append(f"### {s}\n")
        L.append(f"![](compare/{s}.jpg)\n")
        rows = [("Claude", ref["pages"].get(s, {}))] + [(r["label"], r["pages"].get(s, {})) for r in results]
        for name, v in rows:
            if not v:
                continue
            L.append(f"**{name}**" + (f" — ⚠ {v['error']}" if v.get("error") else "")
                     + (f" — 손글씨 실패: {v['letter_err']}" if v.get("letter_err") else ""))
            for f in v.get("fixes") or []:
                L.append(f"- ✎ #{f['id']} {f['before']} → **{f['after']}**" + (f" — {f['why']}" if f.get("why") else ""))
            for x in v.get("lettered") or []:
                L.append(f"- ✍ #{x['id']} {x.get('ja', '')} → {x['ko']} ({x.get('style', '')})")
            for i in (v.get("issues") or [])[:6]:
                L.append(f"- ! {i.get('what', '')}" + (f" (#{i['id']})" if i.get("id") is not None else ""))
            L.append("")
    path = root / "report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--pages", required=True, help="쉼표 구분 쪽 이름(파일 stem)")
    ap.add_argument("--cover", default=None)
    ap.add_argument("--front", action="store_true", help="앞장 판별도 비교")
    ap.add_argument("--model", action="append", required=True, help="이름=모델[:text]")
    ap.add_argument("--out", type=Path, default=Path("output/bench_claude_local"))
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--keep-alive", default="0", help="Ollama keep_alive(LaMa 와 VRAM 을 나누려면 0)")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--predict", type=int, default=0, help="출력 상한(기본은 config review.local_predict)")
    args = ap.parse_args()
    args.pages = [p.strip() for p in args.pages.split(",") if p.strip()]
    work, root = args.work, args.out
    root.mkdir(parents=True, exist_ok=True)
    results = []
    for spec in args.model:
        label, model = spec.split("=", 1)
        text_only = model.endswith(":text")
        model = model[:-5] if text_only else model
        rpath = root / label / "result.json"
        if args.report_only and rpath.exists():
            results.append(json.loads(rpath.read_text(encoding="utf-8")))
            continue
        print(f"=== {label} ({model}{', 글만' if text_only else ''})", flush=True)
        results.append(run_model(label, model, text_only, args, work, root))
    ref = claude_ref(work, args.pages, args.cover)
    for s in args.pages + ([args.cover] if args.cover else []):
        montage(work, root, s, [r["label"] for r in results])
    print(report(work, root, ref, results, args))


if __name__ == "__main__":
    main()
