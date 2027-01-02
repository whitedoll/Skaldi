# Skaldi

일본어 만화를 **한국어로 식자까지 끝낸 이미지**로 바꿔 주는 개인용 도구. 폴더나 zip을 넣으면 번역된 폴더·zip이 나온다.

- 말풍선을 찾아 원문을 지우고, 번역문을 원문과 비슷한 글꼴·크기로 그려 넣는다.
- 번역은 내 컴퓨터의 Ollama 모델로 한다(인터넷에 원고를 보내지 않는다). 원하면 [외부 모델](#외부-모델로-번역)(Claude·Codex·Antigravity)에 맡길 수도 있다.
- 효과음과 뜻 없는 신음은 건드리지 않고 원본 그림을 남긴다.
- 결과가 마음에 안 들면 **검수 화면**에서 번역문만 고치고 그 페이지만 다시 그릴 수 있다.

이름은 고대 노르드어 *skáld*(이야기를 자기 언어로 읊는 시인)에서 왔다.

## 필요한 것

| | 내용 |
|---|---|
| 그래픽카드 | NVIDIA, VRAM 12GB 이상 권장 (RTX 3080 Ti 12GB에서 개발·실측) |
| 저장 공간 | 약 30GB (번역 모델 15.4GB + 예비 번역 모델 7.6GB + 나머지 모델 1.3GB + 파이썬 패키지 4.7GB). 외부 모델로 번역하면 약 6GB |
| 메모리 | 32GB에서 실측. VRAM 12GB면 번역 모델 약 6GB가 일반 메모리로 넘친다. 모자라면 `config.yaml` 의 `llm` 에 적힌 2비트 모델(11GB)로 바꾸거나 외부 모델로 번역한다 |
| [Ollama](https://ollama.com/download) | 번역·분류용. 없으면 설치 스크립트가 깔고 켠다. 번역할 때 실행 중이어야 한다. 외부 모델로 번역하면 필요 없다 |
| 윈도우 | 아래 설치 스크립트는 Windows PowerShell 기준. macOS·Linux는 [수동 설치](#수동-설치) 참고 |

## 설치

1. [ZIP 내려받기](https://github.com/whitedoll/Skaldi/archive/refs/heads/main.zip) (또는 `git clone https://github.com/whitedoll/Skaldi.git`)
2. 압축을 풀고 폴더 안의 **`install.bat` 을 두 번 누른다.**
3. 끝나면 바탕 화면의 **Skaldi** 를 두 번 눌러 연다.

"Windows의 PC 보호" 창이 뜨면 '추가 정보 → 실행'을 누른다. 설치 중에 윈도우가 권한을 물을 수 있다. 끊기거나 실패하면 `install.bat` 을 다시 누르면 된다. 이미 된 것은 건너뛴다.

`install.bat` 은 순서대로 이런 일을 한다.

1. 그래픽카드·메모리·빈 공간 확인
2. Visual C++ 런타임과 WebView2가 없으면 winget으로 설치
3. `uv`(파이썬 환경 관리자)가 없으면 설치하고, 파이썬과 패키지를 `.venv` 에 설치
4. 번역을 내 PC에서 할지, 이 PC에 깔린 외부 CLI(Claude·Codex·Antigravity)에 맡길지 번호로 고르기. 외부 모델을 고르면 짧은 대사로 로그인까지 확인하고 5번을 건너뛴다
5. Ollama가 없으면 winget으로 설치하고, `config.yaml` 에 적힌 번역 모델 내려받기 (약 23GB)
6. 탐지·글자 판독·분할·지우기 모델 내려받기 (약 1.3GB)
7. GPU와 번역 모델이 제대로 보이는지 점검
8. 바탕 화면에 바로가기 만들기 (폴더를 옮겼으면 `install.bat` 을 다시 누른다)

winget으로 까는 프로그램은 각 프로그램의 약관에 동의한 것으로 하고 설치한다.

> **상업적으로 쓰려면 먼저 확인할 것.** 기본으로 켜져 있는 분할 모델(koharu)은 학술·비상업 조건의 자료(Manga109)로, 글자 판독 모델(Hayai·CharSpot)은 비상업 조건의 자료가 섞인 데이터로 학습됐다. 상업 용도라면 `config.yaml` 의 `layout.enabled` 를 `false` 로, `ocr.backend` 를 `llm` 으로 바꾼다(글자 판독이 느려지고 부정확해진다). 얼굴 찾기 모델은 AGPL-3.0 이 걸릴 수 있으니 `render.avoid_faces` 도 `false` 로 둔다. 모델별 조건은 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 있다.

선택 옵션(명령 창에서):

```bash
.\install.bat -Translator local    # 번역 모델을 묻지 않고 내 PC 로
.\install.bat -Translator sonnet   # 묻지 않고 외부 모델로 (codex:…, agy:… 도 된다)
.\install.bat -SkipOllama   # Ollama 와 번역 모델은 나중에
.\install.bat -NoShortcut   # 바탕 화면 바로가기를 만들지 않기
.\install.bat -Gemini       # Gemini 번역 백엔드도 설치
.\install.bat -Anytext      # AnyText 렌더러(비교용)까지
```

설치가 끝난 뒤 환경만 다시 점검하려면:

```bash
uv run python scripts/setup_check.py
```

<details>
<summary><b>수동 설치</b> (macOS·Linux이거나 스크립트를 쓰고 싶지 않을 때)</summary>

```bash
# 우분투에서 독립 창에 필요한 시스템 패키지 (22.04 는 libasound2t64 대신 libasound2)
sudo apt install libnss3 libxkbfile1 libasound2t64 libegl1 libgl1 libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-keysyms1 libxcb-shape0

uv sync                                        # 파이썬 패키지 (GUI 포함)
uv sync --extra gemini --extra anytext         # 선택 기능까지
ollama pull hf.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL   # 번역·분류 모델
uv run python scripts/download_models.py       # 탐지·OCR·분할·얼굴·LaMa·글꼴
uv run python scripts/download_models.py --anytext   # AnyText 가중치까지 (약 2GB)
uv run python scripts/setup_check.py           # 점검
```

번역이 안 된 대사는 같은 모델에 하나씩 다시 묻는다. 그래도 안 된 것만 `config.yaml` 의 `llm.translate_fallbacks`(기본 gemma4:12b)에 묻는다. 없어도 돌아간다. 다른 모델을 부르면 GPU 에 올리고 내리느라 한 번에 약 16초가 든다.
</details>

## 외부 모델로 번역

gemma4와 Ollama 없이, 구독 중인 AI의 CLI로 번역할 수 있다. 글자 찾기·판독·지우기·그리기는 그대로 내 PC에서 한다.

1. [Claude Code](https://claude.com/claude-code), [Codex CLI](https://developers.openai.com/codex/cli), [Antigravity](https://antigravity.google) 가운데 하나를 설치하고 로그인한다.
2. 아래 셋 중 편한 방법으로 모델을 고른다. 깔린 CLI는 프로그램이 찾아 목록에 넣는다.
   - 설치할 때, 또는 나중에 `uv run python scripts/choose_translator.py`
   - GUI 실행 탭의 '번역 모델'(그 실행에만 적용)
   - 명령줄 `--translate-model sonnet` (`codex:모델`, `agy:모델`, 되돌리려면 `local`)

- **대사 글이 그 회사로 전송된다.** 페이지 그림은 보내지 않는다. 다만 `review.send` 를 `page` 나 `auto` 로 바꿨다면 앞장을 가리는 데 앞 8장의 그림을 보낼 수 있다.
- 구독 사용량을 쓴다. 장당 1~2번 부르고, sonnet으로 세 장에 약 $0.10(API 정가 기준)이 들었다.
- 성인물은 거부되거나 약관에 걸릴 수 있다. 번역을 거부한 대사는 원문으로 남는다(JSON의 `refused`).
- 한도에 걸리면 GUI에서는 '한도에 걸리면 풀릴 때까지 기다렸다 이어서'가 켜져 있을 때 기다렸다 이어 간다(CLI는 `--claude-wait`). 꺼져 있으면 원문이 남은 책을 내보내지 않고 멈춘다.
- 손글씨는 gemma4가 있으면 gemma4가, 없으면 원문의 굵기·기울기를 잰 값만으로 그린다.

## 써 보기

가장 쉬운 방법은 GUI다.

```bash
uv run python gui.py
```

독립 창이 열린다. zip이나 폴더를 고르고 실행을 누르면 된다.

터미널 없이 두 번 눌러 열고 싶으면 바로가기를 한 번 만들어 둔다(윈도우는 바탕 화면, 우분투는 앱 목록).

```bash
uv run python scripts/make_shortcut.py
```

명령줄로도 같다.

```bash
uv run python -m skaldi samples          # samples/ 폴더의 이미지를 번역 → output/samples_ko/
uv run python -m skaldi "book.zip"       # zip/cbz → output/book_ko.zip
uv run python -m skaldi a.zip b.zip      # 여러 개를 한 번에 (모델은 한 번만 올린다)
```

> `uv run skaldi` 는 동작하지 않는다. 이 프로젝트는 패키지로 설치하지 않아서 `uv run python -m skaldi` 를 써야 한다.

한 장에 약 40초 걸린다(탐지·OCR·순서 판정·번역·지우기·그리기 전부 포함, RTX 3080 Ti 기준). 다른 프로그램이 GPU를 쓰고 있으면 크게 느려지므로, 번역 중에는 GPU를 쓰는 다른 작업을 함께 돌리지 않는 편이 좋다.

### 자주 쓰는 옵션

| 옵션 | 쓰임 |
|---|---|
| `--files 08.webp 09.webp` | 그 파일만 처리 (표지 건너뛰기도 자동으로 꺼진다) |
| `--translate-model 모델` | 번역을 맡길 모델. `local` 또는 외부 CLI 모델(`sonnet`, `codex:…`, `agy:…`) |
| `--rerender` | 모델을 돌리지 않고 저장된 JSON으로 다시 그리기만 (`--debug` 로 남긴 작업 폴더가 필요) |
| `--force` | JSON이 있어도 처음부터 다시 분석 |
| `--out-root D:/결과` | 저장 폴더 지정 → `D:/결과/<이름>_ko/` |
| `--out D:/결과/여기` | 그 폴더에 바로 (이름 접미사 없음, 입력 하나일 때만) |
| `--zip` | 폴더 입력도 결과를 zip으로 (zip 입력은 원래부터 zip) |
| `--export-only --zip` | 이미 처리된 작업에서 결과 이미지만 다시 뽑기 |
| `--config config_book.yaml` | 작품별 식자 설정 사용 |
| `--no-skip-front` | 표지·속표지도 번역 |
| `--review` | 그린 뒤 Claude CLI(`claude -p`)로 장마다 번역·깔끔함·글자 색을 검수하고, 고친 번역·색으로 다시 그린다. 장마다·작업 끝에 Claude 토큰과 금액, 구독 사용량 변화를 찍는다 (`--review-model opus` 로 모델 지정) |
| `--polish-only` | 장마다 검수는 하지 않고, 번역이 끝난 뒤 한 권의 원문·번역 글을 검수 모델(`--review-model`)에 한 번 보내 말투·호칭·이름·흐름만 다듬는다(기본 꺼짐, `review.polish_only`) |
| `--claude-resume` | Claude 사용 한도 때문에 못 한 검수·대사 다듬기·손글씨·표지만 이어서 한다(작업 폴더의 `claude_pending.json`, GUI '남은 AI 작업 이어서 하기') |
| `--letter-rounds N` | 손글씨 식자를 그린 뒤 고치는 횟수(기본 1, 2 면 사용량 약 2배) |
| `--letter-local` / `--no-letter-local` | 손글씨를 로컬 모델(gemma4 26B, `review.letter_local_model`)이 먼저 그리고, 실패하거나 큰 글씨가 있는 장만 Claude 가 그린다(기본 켜짐) |
| `--claude-max-usage P` | Claude 5시간·주간 사용률이 P% 를 넘을 것 같으면 시작하지 않거나 그 자리에서 멈춘다(기본 90, 0 이면 끔) |
| `--cover` | 표지(첫 장)의 일본어 제목 로고를 지우고 AI(`cover.model`)가 SVG 로 그린 한글 로고를 얹는다(아래 'AI 표지') |
| `--render both` | pillow·anytext 둘 다 그리고 비교 이미지까지 |
| `--debug` | 작업 폴더(src·json·clean)를 남기고, 상자·글자 자리를 겹쳐 그린 그림을 `debug/` 에. 장마다 LLM 토큰 수를 찍고 호출별 기록을 `tokens.csv` 로 남긴다 |

전체 목록은 `uv run python -m skaldi --help`.

## 결과물

평소에는 결과만 남는다. 이름은 `<입력 이름>_ko` (접미사는 `config.yaml` 의 `paths.output_suffix`).

```
output/
  book_ko.zip   ← zip 입력의 결과 (뷰어로 바로 볼 수 있다. 원본 압축의 항목 이름·순서 그대로)
  book_ko/      ← 폴더 입력의 결과 (번역된 이미지만. --zip 이면 book_ko.zip)
```

중간 산출물은 실행 중에만 `output/.book_ko.work_xxxx/` 에 있다가 끝나면 지워진다. 실패하면 지우지 않고 두므로 `--export-only` 로 된 데까지 건질 수 있다.

`--debug` 를 켜면(GUI 는 "디버그" 체크) 예전처럼 작업 폴더를 통째로 남긴다. LLM 이 쓴 토큰도 장마다·단계마다(순서·글꼴·번역) 찍고, 호출 하나하나를 작업 폴더의 `tokens.csv` 에 남긴다(디버그가 아니어도 작업이 끝나면 합계 한 줄은 찍는다). 검수 탭, `--rerender`, `--export-only`, 내보내기 탭은 이렇게 남긴 작업 폴더가 있어야 쓸 수 있다.

```
output/
  book_ko/
    src/      압축을 푼 원본
    json/     좌표·원문·번역·판정 결과 (여기를 고치고 --rerender)
    layout/   말풍선·글자 분할 결과
    clean/    원문을 지운 이미지
    pillow/   ← 완성된 번역 이미지
    debug/    상자·글자 자리를 겹쳐 그린 그림
  book_ko.zip  ← 결과 zip
```

남에게 주거나 뷰어로 볼 때는 결과 이미지만 필요하므로, GUI의 **내보내기 탭**이나 `--export-only` 로 렌더 결과만 뽑아낼 수 있다.

## GUI

```bash
uv run python gui.py             # 독립 창
uv run python gui.py --browser   # 브라우저로 열기 (http://127.0.0.1:7860, --port 7870 으로 포트 지정 가능)
```

- **창을 닫으면 프로그램이 끝난다.** 번역이 돌고 있거나 기다리는 예약이 있으면 닫기 전에 묻는다. 닫으면 돌던 작업은 중단되고, 기다리던 예약은 다시 켤 때까지 돌지 않는다.
- 윈도우는 Edge WebView2(윈도우 11에 기본 포함), 우분투는 Qt로 창을 띄운다. 창을 띄울 수 없으면 이유를 찍고 브라우저로 연다.

- **실행 탭** — 입력을 한 줄에 하나씩 여러 개 넣고 순서대로 처리한다. `📦 zip/파일 선택`(Ctrl·Shift로 여러 개), `📁 폴더 선택`(취소를 누를 때까지 반복해서 물어본다), `🗑 목록 비우기`. 다른 기기에서 접속했다면 "브라우저에서 올리기"로 업로드한다. 진행 막대에 전체·현재 작업 진행률과 남은 시간, 지금 도는 단계가 실시간으로 뜬다.
- **검수 탭** — 페이지를 고르면 원본과 결과를 나란히 보여 준다. 표에서 `text_ko`(번역문), `category`(대사/나레이션/라벨/효과음/신음), `render`(그릴지), `style`(인쇄체/손글씨 판정)를 고치고 **저장 후 다시 그리기**를 누르면 그 페이지만 다시 그린다.
- **내보내기 탭** — 이미 처리한 작업에서 결과 이미지만 zip이나 폴더로 뽑는다.
- **단어집 탭** — 원문 낱말마다 번역을 하나로 고정한다(`ちんこ`·`チンコ` → 자지, `バイト` → 알바). 저장하면 다음 실행부터 모든 작품에 적용된다(아래 '단어집').
- **설정 탭** — `config.yaml` 을 바로 고쳐 저장한다. 다음 실행부터 적용된다. 문법이나 값이 틀리면 저장하지 않고 어디가 틀렸는지 알려 주고, 모르는 항목(오타)은 따로 짚어 준다. 저장 직전 내용은 `logs/config.yaml.bak` 에 남는다. GUI 는 `config.yaml` 하나만 쓴다(다른 설정 파일은 CLI `--config`).
- **AI 대사검수 / 검수 모델** — 켜면 그린 뒤 장마다 고른 모델로 검수하고, 끝에 한 권 대사를 이어 읽어 말투·호칭·이름을 맞춘다(아래 'AI 대사검수').

### AI 표지

`--cover`(GUI '표지 제목 AI로 다시 그리기')를 켜면 첫 장의 제목 로고만 따로 다시 그린다. Claude 는 이미지를 만들지는 못하지만
SVG 는 잘 짜므로, 원본에서 글자 자리만 남기고 나머지를 회색으로 덮은 그림을 보여 주고 한국어 제목과 로고 SVG 를 받아
`resvg` 로 그려 제목을 지운 표지에 얹는다. 표지 그림은 보내지 않으며(글자 자리에 함께 걸린 주변 픽셀은 남을 수 있다),
'검수에 보내는 것'이 글자만이어도 그린다. 로고만 얹은 결과를 다시 보여 주며 한 번 더 고치게 한다(`cover.rounds`, 기본 2).

- 제목은 분할 모델 글자 중 큰 것(`cover.min_area`, 페이지의 2% 이상)만 지운다. 작가명처럼 작은 글자는 그대로 둔다.
- 글꼴은 `fonts/` 의 것만 쓴다. 원본 글자 크기를 재서 그 0.7배 이상으로 쓰라고 알려 준다.
- 권수 배지처럼 제목 밑에 깔려 있던 그림 가장자리는 지운 뒤 얼룩이 남는다. 그 자리를 찾아 원본처럼 살짝 걸쳐 가리라고 알려 준다.
- sonnet 으로 표지 한 장에 약 $0.11~0.13(API 정가 기준), 1분 남짓. nashio 3권 시험에서는 sonnet 이 opus 보다 나았다.
- 회차마다 디자인이 꽤 달라진다. `--debug` 면 작업 폴더 `cover/` 에 회차별 SVG·지운 표지·제목이 남는다.

### AI 대사검수

**사용 한도 지키기.** 작업을 시작하기 전에 아주 작은 호출로 지금 5시간·주간 사용률을 알아 오고, 장 수로 쓸 양을 어림해
`review.max_usage_pct`(기본 90%)를 넘을 것 같으면 작업을 시작하지 않는다(사용률 1%p ≈ $0.30, 작업 중 실측으로 고친다).
작업 중에 한도 오류를 만나거나 넘을 것 같으면 그 뒤 Claude 단계는 멈추고(번역·그리기는 계속), 못 한 장과 단계를
작업 폴더의 `claude_pending.json` 에 남긴다. 한도가 풀린 뒤 같은 입력으로 '남은 AI 작업 이어서 하기'(`--claude-resume`)를
켜고 돌리면 그 장들만 검수·손글씨·표지를 이어서 하고 zip 을 다시 만든다. 표지는 맨 앞에서 그려 한도가 차도 남는다.

`claude` CLI 가 설치돼 로그인돼 있으면 쓸 수 있다. 앞장과 본문 시작은 로컬 모델이 가리므로 Claude 를 쓰지 않는다. 검수 모델에게 맡기려면
`frontmatter.judge: review` 로 바꾼다(작품당 약 $0.03·5초).

**효과음·신음 손글씨 변환**(`review.extras`, GUI '효과음·신음 손글씨 변환', CLI `--sfx`/`--no-sfx`). 그리는 대사뿐 아니라 원본으로 남긴 영역(효과음으로 분류된 것, 판독이 엇갈려
남긴 것)과, 분할 모델이 글자·효과음으로 잡았지만 탐지기가 놓친 덩어리까지 번호 상자를 그린 그림과 함께 보낸다. Claude 가
번역할 외침·신음·기합(きたッ→왔다♡, くるッ→온다)인지, 그림과 엉킨 의성어라 원본으로 둘지 정하고, 어느 상자에도 안 든 글자도
찾아 보탠다(`review.find_missed`). 번역하기로 한 것은 그 자리를 지우고 Claude 가 원문 느낌(손글씨·굵은 외침, 기울기, 테두리)을
살려 손글씨(손글씨 대사와 같은 `render.fonts.hand` 글꼴, 글자마다 크게 다른 크기·기울기로 원문 자리를 채운다)로 SVG 를 그린다. 테두리·색은 원본을 따른다(원본에 테두리가 없으면
넣지 않는다). 글꼴은 무료(OFL) 한글 글꼴인 학교안심 민들레홀씨(♡ 는 `fonts/sfx/` 의 Jua)를 쓰고, 마음에 드는
한국어판 식자 예시를 `refs/lettering_ref.webp`(`review.letter_reference`)에 두면 그 느낌을 따른다(저장소에는 안 넣는다).
**검수를 꺼도 된다**: '손글씨를 로컬 모델로'(`--letter-local`)가 켜져 있으면, 검수를 끄거나 글자만 보낼 때는 번역 단계가 효과음·신음으로
분류해 원본으로 남긴 글을 로컬 모델이 모두 그린다(Claude 사용량 없음). 이때 탐지기가 놓친 글자는 말풍선 안의 것만 찾는다(`layout.fill_bubbles`).
동작·사물 소리(もにゅ, ズプ)는 글자만 보고 옮기면 장면과 안 맞을 때가 많아 원본을 두고, 신음·외침·말(おっ, はい)만 그린다.
다만 말풍선 안의 소리는 번역해 그린다(`review.letter_bubble_sounds`). 말풍선 밖까지 모두 그리려면 `review.letter_sounds: true` 로 바꾼다.

`れろれろ` → '레로레로', `んべ` → '응베' 처럼 가나를 한글로 적기만 한 번역은 한국어 의성어('낼름낼름', '베에')로 바꾼다.
자주 나오는 소리의 번역은 [sounds.yaml](sounds.yaml) 에서 고친다. 맞는 말이 없는 소리는 원본을 두며, 음역해서라도 쓰려면 실행 탭의
'말이 안 되는 소리는 원본 두기'를 끄거나 `translate.keep_nonsense: false`(CLI `--no-keep-nonsense`)로 바꾼다.
그린 SVG 는 JSON(`lettering`)에 남아 `--rerender` 때는 Claude 를 다시 부르지 않는다. 그런 장은 그리기·고치기 2번으로 약 $0.12~0.17 더 든다.

그다음 원본과 번역해 그린 페이지를 함께 보내, 판독(OCR)이 틀려 생긴 오역·빠진 뜻·어색한 말투를 고치고, 글자·외곽선 색이 원본과 눈에 띄게 다르면 원본 색으로 바꾸고(`review.check_colors`), 덜 지운 자국·얼룩·그림을 가린 글을 경고로 남긴다. 고친 장만 글을 다시 그린다(지운 그림은 그대로 쓴다). 원래 번역과 고친 번역·이유는 JSON 의 `review` 에 남는다.

로그에 장마다 이렇게 찍히고, 작업이 끝나면 합계가 나온다(`--debug` 면 호출별 `tokens.csv` 도 남는다).

```
012.webp AI 대사검수(claude-sonnet-5-5) 입력 10,864(캐시 쓰기 7,972·읽기 2,890) · 출력 3,871(생각 2,531) · $0.071 · 33s · 고침 5 · 문제 7
Claude 합계: 2장 · 입력 21,731(…) · 출력 7,258(생각 4,773) · $0.137 (장당 $0.068, …)
```

금액은 API 정가 기준이다. 구독으로 쓰면 돈이 빠져나가지 않는 대신 그만큼 사용 한도가 준다. 그래서 작업 끝에 `구독 사용량(claude CLI 계정…): 5시간 40% → 41% · 주간 6% → 7%` 처럼 검수 첫 장과 마지막 장 때의 5시간·주간 사용률도 찍는다(1% 단위이고, 같은 계정의 다른 대화도 같은 한도를 쓰므로 그 사이 쓴 전부가 들어간다). test 쪽 기준 sonnet 이 장당 약 $0.07·30초, opus 는 약 2배다. 여러 장을 동시에 보낸다(`review.workers`, GPU 는 쓰지 않는다). `review.max_cost_usd` 로 한 작업의 금액 한도를, `review.effort: low` 로 생각 토큰을 줄일 수 있다. 페이지 이미지와 대사가 Anthropic 으로 전송되고, 성인 작품은 장에 따라 검수를 거절할 수 있다(그때는 번역을 그대로 둔다).


### 다른 CLI 로 검수하기 (Codex · Antigravity)

검수(대사 다듬기 포함)·손글씨·표지·앞장은 모델 이름 앞말로 부를 곳을 고른다. CLI 를 설치하고 로그인해 두어야 한다.

| 모델 이름 | 부르는 곳 | 모델 목록 보기 |
|---|---|---|
| `sonnet` · `opus` · `haiku` | Claude CLI(`claude`) | |
| `codex:gpt-5.6-luna` | OpenAI Codex CLI(`codex`) | `codex debug models` |
| `agy:gemini-4-neon-medium` | Google Antigravity CLI(`agy`, Gemini CLI 의 후속) | `agy models` |
| `ollama:qwen3-vl:8b-instruct` | 내 컴퓨터의 Ollama | `ollama list` |

`--review-model`(검수·대사 다듬기·손글씨·앞장)과 `--cover-model`(표지), 또는 GUI '검수 모델' 목록에서 고른다. Codex·Antigravity 모델은 깔린 CLI 에 물어 화면이 뜨고 약 5초 뒤 목록에 들어온다. 목록에 없는 이름은 직접 적는다.

- 고른 회사로 대사가 전송된다. 성인물은 거절되거나 약관에 걸릴 수 있다.
- Codex·Antigravity 는 금액을 알려 주지 않아 토큰만 찍고(남은 한도는 `agy usage` 등으로 직접 본다), 사용량 어림은 Claude 몫만 한다.
  한도 오류를 만나면 그 CLI 만 멈추고 나머지 장은 이어서 하기로 남긴다.
- Antigravity 는 대화 기록이 그 CLI 쪽에 남는다(끄는 옵션이 없다).

### 글자만 보내는 검수

GUI '검수에 보내는 것', `--review-send`, `review.send` 로 고른다.

| 값 | 보내는 것 |
|---|---|
| `text`(기본) | 원문·번역 글. 판독이 의심되는 곳만 그 글자 부분을 잘라 보낸다(장당 `review.max_crops` 곳까지, 0 이면 조각도 안 보낸다) |
| `page` | 페이지 그림도 |
| `auto` | Claude 는 `page`, Codex·Antigravity 는 `text` |

`text` 는 몇 장의 글을 한 번에 보내 오역·말투·호칭·문맥을 고친다. 모델이 이상하다고 짚은 원문과 두 판독기가 다르게 읽은 곳만
글자 조각을 보고 다시 읽는다. 페이지를 봐야 하는 일은 하지 않는다: 글자 색, 덜 지운 자국, 놓친 글자를 찾는 일이다(표지는 글자 부분만 보내므로 `text` 여도 그린다).
효과음·신음 손글씨는 로컬 모델만으로 그린다. `ollama:` 모델은 밖으로 나가지 않으므로 늘 페이지를 본다.

## 작품별 설정

### 용어집 — 이름 표기와 말투

인물 이름, 말투 방침, 참고 사항을 적어 두면 번역에 반영된다. 세 곳을 읽어 합치고 뒤에 오는 것이 이긴다.

| 순서 | 위치 | 쓰임 |
|---|---|---|
| 1 | `glossary.yaml` (프로젝트 루트) | 모든 작품 공통 |
| 2 | `<zip이름>.glossary.yaml` (zip 옆) 또는 `<폴더>/glossary.yaml` | 그 작품 전용 |
| 3 | `<결과폴더>/<이름>_ko/glossary.yaml` | 한 번 돌린 뒤 고칠 때 (`--force` 해도 안 지워진다) |

```yaml
# G:/manga/book.glossary.yaml
names:
  高崎梨杏: 타카사키 리안
  藤ねぇ: 후지 누나
style: |
  주인공은 반말, 선배에게는 존댓말.
notes:
  - 3권부터 두 사람은 사귀는 사이
```

`names` 와 `terms`(아래 단어집)는 같은 키가 있으면 뒤엣것이 덮어쓰고, `style` 과 `notes` 는 이어 붙는다. 어떤 파일을 읽었는지는 실행 로그에 `용어집: ...` 으로 찍힌다.

### 단어집 — 낱말 번역 고정

`glossary.yaml` 의 `terms` 이고 GUI '단어집' 탭에서 고친다. 작품별 용어집 파일에도 적을 수 있고, 같은 원문은 뒤엣것이 이긴다(`enabled: false` 로 그 작품에서만 끌 수 있다).

```yaml
terms:
  - ja: [バイト]            # 원문 표기들. 적은 글자 그대로 찾으므로 히라가나·가타카나를 따로 적는다
    ko: 알바                # 고정할 번역
    wrong: [아르바이트]     # 번역에 나오면 ko 로 바꾼다(뒤의 조사도 맞춘다)
    skip: []                # 원문이 이 말의 일부면 무시한다 (チンコ 에 パチンコ)
```

그 쪽 원문에 나온 낱말만 번역 모델에 알려 주고, 번역에 그 낱말이 없으면 `wrong` 표기를 바꾼 뒤 그래도 없을 때 그 대사만 다시 묻는다. 끝내 들어가지 않으면 검수 탭의 경고에 남는다. 표지를 AI 로 다시 그릴 때도 단어집을 함께 주고, `wrong` 표기가 그려지면 한 번 더 고치게 한다. 표지 제목을 직접 정하려면 작품별 용어집에 `cover: 제목은 …` 처럼 적는다(표지에만 쓰인다). AI 대사검수가 고친 글도 단어집을 어기면 받지 않는다. 이미 번역해 둔 작품은 다시 번역해야 바뀐다.

### 식자 설정 — 글꼴·크기·지우기

그림에 관한 것은 `config.yaml` 이다. GUI '설정' 탭에서 고칠 수 있다. 작품별로 다르게 하려면 복사해서 `config_<이름>.yaml` 로 두고 CLI 로 고른다.

```bash
uv run python -m skaldi "book.zip" --config config_book.yaml
```

파일 맨 위에 `base: config.yaml` 을 적으면 그 파일을 먼저 읽고 **바꾼 값만** 덮어쓴다. 통째로 복사하지 않아도 되고, `config.yaml` 을 고치면 같이 따라간다.

번역문은 모두 가로로 쓰고, 글꼴은 말풍선 안 손글씨 대사만 손글씨 글꼴이고 나머지는 기본 고딕 한 가지다.

자주 만지는 값만 추리면 이렇다. 나머지는 파일 안 주석과 [내부 동작](docs/내부동작.md)에 있다.

| 값 | 기본 | 뜻 |
|---|---|---|
| `render.src_font_scale` | 0.79 | 글자 크기 전체 배율. 글자가 작으면 올린다 |
| `render.min_src_ratio` | 0.8 | 번역문을 원문 글자 크기의 이 배 밑으로는 줄이지 않는다. 자리가 좁으면 단어 중간에서도 줄을 바꾼다. 크기를 더 고르게 하려면 올린다. 0이면 끔 |
| `render.word_src_ratio` | 0.7 | 단어 중간을 끊기 전에 원문 크기의 이 배까지는 단어 단위로 줄여 본다. 끊긴 단어가 거슬리면 내린다 |
| `render.bubble_grow` | 1.4 | 말풍선 대사를 원문 글자 크기의 이 배까지 키워 말풍선을 채운다(안 들어가면 줄인다). 말풍선이 비어 보이면 올린다 |
| `render.bubble_group_floor` | 0.8 | 한 페이지 대사 글자 크기를 서로 맞추는 정도. 0이면 끔 |
| `render.bubble_fit` | 0.7 | 1에 가까울수록 글자가 말풍선 곡선을 안 벗어나지만 작아진다 |
| `llm.order_by` | panel | 읽기 순서와 말풍선 밖 글자 분류. `panel` 은 칸 배치로 순서를 정하고 종류는 번역할 때 함께 묻는다. `vision` 은 비전 모델이 페이지를 보고 정한다(장당 약 3.5초 느림) |
| `render.match_style` | true | 말풍선 안 글자가 인쇄체인지 손글씨인지 판정. 효과음 가려내기와 손글씨 대사 글꼴에 쓰여 보통 켜 둔다 |
| `render.hand_dialogue` | true | 말풍선 안 손글씨 대사는 손글씨 글꼴로 그린다. 원문을 일본어 인쇄 글꼴(윈도에 깔린 것)과 견줘 손글씨인지 가린다 |
| `render.bubble_stroke_ratio` | 0.15 | 말풍선 안 글자의 흰 외곽선 두께. 0이면 없음 |
| `erase.widen_bubbles` | false | 좁은 말풍선을 넓혀 글자를 키운다(원본 말풍선 모양이 바뀐다) |
| `render.free_place` | true | 말풍선 밖 대사·나레이션을 원문보다 조금 큰 가로 덩어리로 만들어 같은 칸의 덜 복잡한 그림 위로 옮긴다. 한 상자에 든 여러 사람의 말은 나눠 쓴다. false 면 원문 상자 안에 맞춘다 |
| `render.free_grow` | 1.2 | `free_place` 일 때 글자 크기 목표(원문 글자 크기의 배수). 자리가 없으면 줄인다 |
| `render.avoid_faces` | true | `free_place` 일 때 얼굴을 찾아(작은 모델, CPU) 그 위에는 되도록 글을 놓지 않는다. 모델(44.6MB)은 처음 쓸 때 내려받는다 |
| `erase.lama_model` | lama_large | 글자 지우기 모델. `lama_large`(만화·애니로 더 학습한 LaMa, 망점·선·말풍선 테두리를 이어 메운다) / `big_lama`(예전 기본, 일반 사진용) |
| `erase.lama_large_size` | 2048 | `lama_large` 를 돌릴 페이지 긴 변 상한. 이보다 큰 페이지만 줄여 돌린다 |
| `erase.bubble_wipe` | true | 바탕이 평평한 말풍선은 테두리 안쪽을 통째로 바탕색으로 칠한다(옅은 자국·테두리 깎임을 막는다, `layout.erase` 필요) |
| `erase.lama_size` | 1024 | (`big_lama` 일 때만) LaMa 를 돌릴 페이지 긴 변. 1024 쯤으로 줄이면 두꺼운 자리에서 흰 얼룩·회색 줄이 덜 남는 대신 메운 자리가 흐려진다. 0이면 원래 크기 |
| `layout.enabled` | true | 말풍선·글자·효과음 분할 모델 사용(장당 +2.4초) |
| `layout.fill_missed` | false | 탐지기가 통째로 놓친 대사(말풍선 밖 세로 글 등)를 분할 모델로 찾아 보탠다. 손글씨 효과음도 대사로 잡혀 번역될 수 있어 꺼 둔다 |
| `layout.fill_bubbles` | true | 탐지기가 놓친 작은 손글씨 말풍선을 보탠다. 분할 모델이 글자로 봤고 말풍선 안이라는 근거(분할 모델의 말풍선, 닫힌 테두리, 또는 탐지기가 약하게 본 말풍선)가 있고 두 판독이 맞을 때만 받는다. 보탠 영역은 처음에 `notes` 가 '말풍선 글 보충' 이다 |
| `layout.fill_outside` | true | 탐지기가 놓친 말풍선 밖 손글씨(외침·대사)를 보탠다. 분할 모델이 글자로 봤고 두 판독의 일치도가 `layout.outside_min`(0.6) 이상일 때만 받는다. 쪼개진 열은 한 글로 묶는다. 짧은 동작·사물 소리는 원본을 두고 말·신음만 손글씨로 그린다. 보탠 영역은 `notes` 가 '말풍선 밖 글 보충' 으로 시작한다 |
| `translate.keep_nonsense` | true | 한국어로 옮길 말이 없는 소리는 음역하지 않고 원본을 둔다. 번역 모델이 두 번 다 그렇게 답한 것만 |
| `layout.moji` | true | 그래도 놓친 손글씨 말풍선을 다른 글자 탐지 모델(moji)로 한 번 더 찾는다. 깨끗이 지울 수 있는 말풍선만 보탠다. `layout.fill_bubbles` 가 켜져 있을 때만 돈다. CPU 로 장당 약 0.5초, 모델(122MB)은 처음 쓸 때 내려받는다 |
| `layout.veil` | true | 반투명한 판에 쓴 유채색 외곽선 글씨(검은 판의 분홍 글씨 등)를 보태고, 판은 남긴 채 획과 외곽선만 지워 원문 색으로 쓴다. `layout.fill_bubbles` 가 꺼져 있으면 놓친 글을 보태지는 않는다 |
| `perf.batch_pages` | 4 | 이만큼씩 묶어 탐지·OCR → 번역 → 그리기 순서로 돈다. 1이면 한 장씩(느림) |
| `frontmatter.skip` | true | 표지·속표지는 번역하지 않고 원본을 둔다 |
| `frontmatter.judge` | local | 만화가 시작하는 장을 누가 가리나: `local`(로컬 비전 모델) / `review`(검수 모델) / `rule`(규칙) |

## 잘 안 될 때

| 증상 | 확인할 것 |
|---|---|
| 외부 모델 번역이 멈춘다 | 로그에 이유가 나온다. CLI를 한 번 실행해 로그인했는지, 사용 한도가 남았는지 확인 → `uv run python scripts/choose_translator.py` |
| 번역이 시작되지 않는다 | Ollama가 실행 중인지, 모델을 받았는지 → `uv run python scripts/setup_check.py` |
| 너무 느리다 | GPU를 못 잡은 경우가 많다. 위 점검에서 GPU 이름이 보이는지 확인 |
| 글자가 일본어로 남아 있다 | 효과음·신음·읽기 실패로 **일부러 원본을 남긴 것**이다. JSON의 `notes` 에 이유가 적힌다. 번역시키려면 검수 탭에서 `category` 를 `dialogue` 로 바꾸고 `render` 를 켠다 |
| 대사가 통째로 번역 안 되고 남아 있다 (JSON에 그 자리 영역이 없다) | 탐지기가 놓친 것이다. `layout.fill_missed: true` 로 켜면 분할 모델로 보탠다. 보탠 영역은 `notes` 에 '분할 모델 보충' 으로 적힌다. 효과음까지 번역되면 다시 끈다 |
| 번역문이 말풍선을 넘친다 | JSON에 `overflow: true` 로 표시된다. 검수 탭에서 문장을 줄이는 게 가장 깔끔하다 |
| 글자가 너무 작다 | `render.src_font_scale` 을 올리거나, `erase.widen_bubbles: true` 로 말풍선을 넓힌다 |
| 자리마다 글자 크기가 너무 다르다 | `render.min_src_ratio` 를 0.9 쯤으로 올린다(대신 단어 중간 줄바꿈이 늘어난다) |
| 이름이 잘못 정해져 끝까지 틀리게 나온다 | 프로그램이 정한 표기는 작업 폴더 `auto_names.json` 에 있다. 용어집 `names` 에 맞는 표기를 적으면 그쪽을 따른다 |
| 어떤 모델도 번역을 거부한다 | JSON에 `refused: true` 로 남는다. 검수 탭에서 직접 입력 |

## 더 읽을거리

- [내부 동작](docs/내부동작.md) — 왜 이렇게 만들었는지(헛읽기 거르기, 말풍선 안쪽 계산, 글자 크기 맞추기, 모델 선택 근거)
- [옛 README 대비 변경점](docs/README-변경점.md) — 이 문서를 다시 쓰면서 고친 것과 새로 넣은 것

## 주의

- 개인용 도구다. 번역 결과를 배포할 생각이라면 원저작물의 권리를 먼저 확인할 것.
- Gemini 백엔드(`--backend gemini`)는 번역 전용이다. 무료 등급은 입력이 구글 제품 개선에 쓰이고, 성인물 입력은 약관 위반이다.
- 생성 렌더러(AnyText)는 글자 정확도가 Pillow보다 낮다. 비교용으로 둔 것이다.
- 분할 모델(koharu)은 Manga109로 학습된 학술·비상업 용도 모델이다.
- 글자 판독 모델 Hayai·CharSpot 은 Apache-2.0 으로 배포되지만 비상업 조건의 자료가 섞인 데이터로 학습됐다.
- 지우기 모델 `lama_large` 가중치(dreMaz/AnimeMangaInpainting)는 MIT, 그 바탕인 LaMa 와 `skaldi/lama.py` 의 신경망 구조는 Apache-2.0 이다. 자세한 고지는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## 라이선스

이 프로젝트의 자체 코드와 문서는 [Apache License 2.0](LICENSE)으로 배포한다. 글꼴, 에이전트 스킬, 내려받아 쓰는 모델은 각자의 라이선스를 따른다([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). 이 라이선스는 번역하는 만화에 대한 권리를 주지 않는다. 원본이나 번역본을 배포하려면 원저작권자의 허락이 필요하다.
