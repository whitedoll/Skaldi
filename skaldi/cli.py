"""Skaldi — 만화 번역 CLI.

사용 예) 이 프로젝트는 패키지로 설치하지 않으므로 'uv run python -m skaldi' 로 부른다
  uv run python -m skaldi samples                       # 기본 렌더러(config: render.default)
  uv run python -m skaldi samples --render both         # pillow + anytext + 비교 이미지
  uv run python -m skaldi samples --rerender            # JSON만 읽어 다시 그림
  uv run python -m skaldi samples --force               # JSON이 있어도 다시 분석
  uv run python -m skaldi samples --files 08.webp       # 특정 파일만
  uv run python -m skaldi "samples/book.zip"            # zip/cbz → output/book_ko.zip
  uv run python -m skaldi a.zip b.zip samples           # 여러 개를 한 번에 (모델은 한 번만 로드)
  uv run python -m skaldi samples --out-root D:/결과    # 저장 폴더 지정 → D:/결과/samples_ko/
  uv run python -m skaldi samples --out D:/결과/여기    # 그 폴더에 바로 (이름 접미사 없음)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config
from .export import export_result
from .pipeline import Pipeline, ClaudeBudgetError, NothingToResumeError
from .progress import emit
from .render import resolve_names

ARCHIVE_EXTS = (".zip", ".cbz")


def _export_only(args, cfg, renderers) -> int:
    """이미 처리된 작업 폴더에서 결과만 내보낸다. 입력은 작업 폴더(<이름>_ko) 또는 원래 입력 이름."""
    root = cfg.abs(cfg.paths.output)
    rc = 0
    for target in args.inputs:
        work = target if (target / (args.export or renderers[0])).is_dir() else None
        if work is None:                       # 원래 입력 이름을 줬으면 작업 폴더를 찾아 준다
            name = target.stem if target.suffix else target.name
            cand = (args.out or root / f"{name}{cfg.paths.output_suffix}")
            work = cand if cand.is_dir() else target
        renderer = args.export or renderers[0]
        try:
            if args.zip:
                dest = work.parent / (work.name + ".zip")
            else:
                dest = work.parent / (work.name + "_결과")
            made = export_result(work, renderer, dest, as_zip=args.zip)
            print(f"→ {made}", flush=True)
        except FileNotFoundError as e:
            print(f"내보내기 실패: {e}", file=sys.stderr)
            rc = 2
    return rc


def main(argv: list[str] | None = None) -> int:
    # 한국어 윈도우 콘솔은 기본 cp949 라, 도움말의 '—' 한 글자에 UnicodeEncodeError 로 죽는다
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001  (파이프·리다이렉트 등 바꿀 수 없는 스트림)
            pass
    ap = argparse.ArgumentParser(prog="skaldi", description="Skaldi — 일본어 만화 페이지를 한국어로 식자한다.")
    ap.add_argument("inputs", type=Path, nargs="+", help="페이지 이미지 폴더 또는 zip/cbz 파일 (여러 개 가능)")
    ap.add_argument("--out", type=Path, default=None,
                    help="결과를 이 폴더에 바로 넣는다 (이름 접미사를 붙이지 않음). 입력이 하나일 때만")
    ap.add_argument("--out-root", type=Path, default=None,
                    help="결과를 담을 상위 폴더 (기본: config 의 paths.output). "
                         "입력마다 그 안에 <입력이름><접미사> 폴더를 만든다")
    ap.add_argument("--render", default=None, help="pillow | anytext | both | 쉼표 구분 목록")
    ap.add_argument("--rerender", action="store_true",
                    help="모델을 돌리지 않고 JSON으로 다시 그림 (--debug 로 남겨 둔 작업 폴더가 있어야 한다)")
    ap.add_argument("--force", action="store_true", help="JSON이 있어도 다시 분석")
    ap.add_argument("--backend", choices=["ollama", "gemini"], default=None, help="번역 백엔드 덮어쓰기")
    ap.add_argument("--ocr", choices=["hayai", "llm"], default=None, help="OCR 백엔드 덮어쓰기")
    ap.add_argument("--files", nargs="*", default=None, help="입력 폴더 안에서 처리할 파일명")
    ap.add_argument("--config", type=Path, default=None, help="config.yaml 경로")
    ap.add_argument("--export", default=None, help="내보낼 렌더러 (기본: 첫 번째 렌더러)")
    ap.add_argument("--zip", action="store_true",
                    help="폴더 입력도 결과를 zip 으로 내보낸다 (zip 입력은 원래부터 zip 으로 나온다)")
    ap.add_argument("--no-skip-front", action="store_true",
                    help="표지·속표지 자동 건너뛰기를 끄고 앞장도 번역한다 "
                         "(기본값은 config 의 frontmatter.skip)")
    ap.add_argument("--no-skip-wordless", action="store_true",
                    help="책 뒷부분(wordless.after 이후)의 대사 없는 장(그림만·효과음만)도 번역·검수한다 "
                         "(기본값은 config 의 wordless.skip)")
    ap.add_argument("--debug", action="store_true",
                    help="작업 폴더(<이름>_ko/)에 중간 산출물(src·json·clean)을 남기고 debug/ 에 글자 상자·"
                         "말풍선 상자·글자 자리를 겹쳐 그린 그림도 남긴다. 없으면 결과(zip 또는 이미지)만 남는다")
    ap.add_argument("--free-horizontal", action=argparse.BooleanOptionalAction, default=None,
                    help="말풍선 밖 긴 세로 글을 원문 자리 근처에 가로로 쓰고 흰 외곽선 띠까지 지운다 "
                         "(--no-free-horizontal 이면 세로로). 주지 않으면 설정 파일의 render.free_vertical")
    ap.add_argument("--match-font", action=argparse.BooleanOptionalAction, default=None,
                    help="원문 글꼴 계열·굵기를 따라간다 (--no-match-font 면 모두 기본 고딕 한 가지). "
                         "주지 않으면 설정 파일의 render.match_font")
    ap.add_argument("--vertical-text", action=argparse.BooleanOptionalAction, default=None,
                    help="번역문을 세로로 쓰는 것을 허용한다(--no-vertical-text 면 말풍선·라벨·말풍선 밖 글 모두 가로로). "
                         "주지 않으면 설정 파일의 render.vertical_text")
    ap.add_argument("--cover", action=argparse.BooleanOptionalAction, default=None,
                    help="표지(첫 장) 제목 로고를 Claude CLI 가 SVG 로 다시 그린다. 주지 않으면 설정 파일의 cover.enabled")
    ap.add_argument("--cover-locate", choices=["vlm", "seg"], default=None,
                    help="표지에서 지울 글자 자리 찾기: vlm(로컬 비전 모델 cover.locate_model) | seg(분할 모델만). "
                         "주지 않으면 설정 파일의 cover.locate")
    ap.add_argument("--review", action=argparse.BooleanOptionalAction, default=None,
                    help="그린 뒤 Claude CLI(claude -p)로 장마다 번역·깔끔함을 검수하고 고친 번역으로 다시 그린다. "
                         "장마다·작업 끝에 Claude 토큰과 금액(API 정가 기준)을 찍는다. 주지 않으면 설정 파일의 review.enabled")
    ap.add_argument("--polish-only", action=argparse.BooleanOptionalAction, default=None,
                    help="장마다 검수는 하지 않고, 책 끝에 한 권 대사를 --review-model 에 한 번 보내 말투·호칭·이름·흐름만 다듬는다"
                         "(--review 를 켜면 늘 하므로 쓰이지 않는다). 주지 않으면 설정 파일의 review.polish_only")
    ap.add_argument("--sfx", action=argparse.BooleanOptionalAction, default=None,
                    help="효과음·신음 손글씨 변환: 원본으로 남긴 효과음·신음을 번역해 붓펜 손글씨로 다시 그린다"
                         "(--no-sfx 면 대사·나레이션만). 검수를 꺼도 --letter-local 이면 로컬 모델이 그린다. "
                         "주지 않으면 설정 파일의 review.extras")
    ap.add_argument("--letter-rounds", type=int, default=None,
                    help="손글씨 식자를 그린 뒤 보여 주고 고치게 하는 횟수(기본 1, 2 면 사용량 약 2배). 주지 않으면 review.letter_rounds")
    ap.add_argument("--letter-local", action=argparse.BooleanOptionalAction, default=None,
                    help="손글씨를 로컬 모델(review.letter_local_model)이 먼저 그리고, 실패하거나 큰 글씨가 있는 장만 Claude 가 "
                         "그린다(--no-letter-local 이면 모두 Claude). 주지 않으면 review.letter_backend")
    ap.add_argument("--claude-max-usage", type=float, default=None,
                    help="Claude 5시간·주간 사용률이 이 %% 를 넘을 것 같으면 Claude 단계를 시작하지 않거나 멈춘다(기본 90, 0 이면 끔)")
    ap.add_argument("--claude-resume", action="store_true",
                    help="한도 때문에 못 한 Claude 단계(검수·손글씨·표지)만 이어서 한다(작업 폴더의 claude_pending.json)")
    ap.add_argument("--claude-wait", action="store_true",
                    help="작업 전 한도 어림이 모자라도 작업을 막지 않고, 모자라는 Claude 단계만 claude_pending.json 에 "
                         "미뤄 둔다(한도가 풀린 뒤 --claude-resume 으로 이어서 한다. GUI 가 기다렸다 자동으로 부른다)")
    ap.add_argument("--review-model", default=None,
                    help="검수에 쓸 모델. Claude 는 sonnet | opus | haiku, 다른 CLI 는 codex:gpt-5.6-luna · "
                         "agy:gemini-4-neon-medium · ollama:모델 처럼 앞말을 붙인다. 주지 않으면 review.model")
    ap.add_argument("--review-send", choices=["auto", "text", "page"], default=None,
                    help="검수에 보내는 것. text: 글자만(판독이 의심되는 곳만 글자 조각), page: 페이지 그림도, "
                         "auto: Claude 는 page·Codex 와 Antigravity 는 text. 주지 않으면 review.send")
    ap.add_argument("--cover-model", default=None,
                    help="표지 제목을 다시 그릴 모델(--review-model 과 같은 꼴). 주지 않으면 cover.model")
    ap.add_argument("--export-only", action="store_true",
                    help="모델을 돌리지 않고, 이미 처리된 작업 폴더에서 결과만 내보낸다")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.backend:
        cfg.llm.backend = args.backend
    if args.ocr:
        cfg.ocr.backend = args.ocr
    if args.free_horizontal is not None:
        cfg.set_free_horizontal(args.free_horizontal)
    if args.match_font is not None:
        cfg.set_match_font(args.match_font)
    if args.review is not None:
        cfg.review.enabled = args.review
    if args.polish_only is not None:
        cfg.review.polish_only = args.polish_only
    if args.review_model:
        cfg.review.model = args.review_model
    if args.review_send:
        cfg.review.send = args.review_send
    if args.cover_model:
        cfg.cover.model = args.cover_model
    if args.sfx is not None:
        cfg.review.extras = args.sfx
    if args.letter_rounds is not None:
        cfg.review.letter_rounds = max(1, args.letter_rounds)
    if args.letter_local is not None:
        cfg.review.letter_backend = "local" if args.letter_local else "claude"
    if args.claude_max_usage is not None:
        cfg.review.max_usage_pct = args.claude_max_usage
    if args.claude_resume:
        args.rerender = True
    if args.cover is not None:
        cfg.cover.enabled = args.cover
    if args.cover_locate:
        cfg.cover.locate = args.cover_locate
    if args.vertical_text is not None:
        cfg.render.vertical_text = args.vertical_text
    cfg.apply_vertical_policy()                 # 다른 스위치를 다 적용한 뒤에(세로쓰기를 막으면 모두 가로로)
    # --files 로 장을 직접 고른 사람은 그 장을 처리하려는 것이다. 표지를 골랐는데 말없이
    # 건너뛰면 당황스러우므로 앞장 판정을 끈다.
    if args.no_skip_front or args.files:
        cfg.frontmatter.skip = False
    if args.no_skip_wordless or args.files:      # 장을 직접 골랐으면 그 장을 처리하려는 것이다
        cfg.wordless.skip = False
    if args.out and len(args.inputs) > 1:
        print("--out 은 입력이 하나일 때만 쓸 수 있습니다. 여러 개면 --out-root 를 쓰세요.", file=sys.stderr)
        return 2
    if args.out and args.out_root:
        print("--out 과 --out-root 는 함께 쓸 수 없습니다.", file=sys.stderr)
        return 2
    if args.out_root:
        cfg.paths.output = args.out_root        # 입력마다 이 폴더 안에 <이름><접미사> 로 들어간다

    renderers = resolve_names(args.render, cfg)
    if args.export_only:
        return _export_only(args, cfg, renderers)
    # 입력이 여러 개여도 파이프라인(=모델)은 하나만 만들어 재사용한다.
    # 평소에는 결과만 남기고 중간 산출물(src·json·clean)은 지운다. --debug 면 작업 폴더를 그대로 두고,
    # --rerender 는 그 작업 폴더의 JSON 을 읽어야 하므로 역시 둔다.
    pipe = Pipeline(cfg, out_dir=args.out, debug=args.debug, keep_work=args.debug or args.rerender)
    pipe.resume = args.claude_resume
    pipe.defer_claude = args.claude_wait
    total = len(args.inputs)
    emit("plan", total=total, renderers=renderers)
    failed = 0
    try:
        for i, target in enumerate(args.inputs):
            is_archive = target.is_file() and target.suffix.lower() in ARCHIVE_EXTS
            emit("job", index=i, total=total, name=target.name, kind="zip" if is_archive else "dir")
            if total > 1:
                print(f"\n=== [{i + 1}/{total}] {target} ===", flush=True)
            if is_archive:
                try:
                    pipe.run_archive(target, renderers, rerender=args.rerender, force=args.force,
                                     files=[Path(f) for f in args.files] if args.files else None,
                                     export_renderer=args.export)
                except (ClaudeBudgetError, NothingToResumeError) as e:
                    print(f"! {e}", flush=True)
                    failed += 1
                continue
            if not target.is_dir():
                print(f"입력 폴더가 없습니다: {target}", file=sys.stderr)
                failed += 1
                continue
            files = [target / f for f in args.files] if args.files else None
            # --out 을 직접 주면 그 경로를 그대로 쓴다 (이름을 덧붙이지 않음)
            try:
                result = pipe.run_dir(target, renderers, rerender=args.rerender, force=args.force, files=files,
                                      out_dir=args.out, as_zip=args.zip, export_renderer=args.export)
            except (ClaudeBudgetError, NothingToResumeError) as e:
                print(f"! {e}", flush=True)
                failed += 1
                continue
            print(f"→ {result}", flush=True)
    finally:
        pipe.close()
    emit("done", ok=failed == 0)
    return 2 if failed and failed == total else 0


if __name__ == "__main__":
    raise SystemExit(main())
