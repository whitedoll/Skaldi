# 외부 구성 요소 라이선스 고지

이 저장소가 쓰거나 내려받는 외부 코드·모델·글꼴의 라이선스를 정리한다. 자체 코드는 Apache-2.0(LICENSE)이고,
여기 적힌 것은 각자의 라이선스를 따른다. 모델 가중치는 저장소에 넣지 않으며, 사용자가 각 배포처에서 받는다.
(2026-12-31 에 모델 배포처의 라이선스 표기를 다시 확인했다. 배포하기 전에 다시 확인할 것. 법률 자문은 아니다.)

요약: 이 저장소에 든 것(자체 코드, 고쳐 쓴 Apache-2.0 코드, OFL 글꼴, MIT 스킬)은 고지를 함께 두면 무료로 공개해도 된다.
조건이 걸리는 것은 저장소에 없고 사용자가 따로 받는 모델이다. **모델 가중치를 저장소나 설치 파일에 넣어 다시 배포하지 말 것.**

## 지우기 모델

### lama_large (기본) — `erase.lama_model: lama_large`

- 가중치: `lama_large_512px.ckpt`, Hugging Face [dreMaz/AnimeMangaInpainting](https://huggingface.co/dreMaz/AnimeMangaInpainting)
- 라이선스: **MIT** (모델 카드 메타데이터에 표기. 저장소에 LICENSE 파일과 저작권자 표기는 없다)
- 내용: 원본 big-lama 를 만화·애니 그림 약 30만 장으로 더 학습시킨 것(모델 카드 설명)
- 바탕이 된 big-lama 는 아래 Apache-2.0 이므로, 배포할 때는 두 고지를 함께 남긴다
- 저장소에 넣지 않는다. 처음 쓸 때 `models/lama-large/` 에 받는다(약 205MB, `.gitignore` 의 `models/`)

### big_lama (예전 기본) — `erase.lama_model: big_lama`

- 패키지: [simple-lama-inpainting](https://github.com/enesmsahin/simple-lama-inpainting) — Apache-2.0
- 가중치: 그 패키지가 자기 GitHub 릴리스에서 받는 `big-lama.pt`(원본 big-lama 를 TorchScript 로 묶은 것).
  따로 라이선스 표기가 없어 원본 LaMa 의 Apache-2.0 을 따른다고 본다

## 신경망 구조 코드 (`skaldi/lama.py`)

`skaldi/lama.py` 의 FFC 신경망(FourierUnit, SpectralTransform, FFC, FFC_BN_ACT, FFCResnetBlock,
FFCResNetGenerator 와 같은 구조)은 원본 LaMa 의 구조를 이 프로젝트에서 다시 쓴 것이다.

- 원본: [advimman/lama](https://github.com/advimman/lama) — Copyright 2021 Samsung Research
- 라이선스: Apache License, Version 2.0 — <https://www.apache.org/licenses/LICENSE-2.0>
- 바꾼 점: big-lama 설정(ngf 64, 내려가기 3번, 잔차 블록 18개, 전역 비율 0.75, LFU 없음)만 남기고 나머지
  선택지를 뺐다. FFT 는 float32 로, 나머지는 bf16 autocast 로 돌린다. 입력을 8 의 배수로 반사 덧대기 한다.

> Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in
> compliance with the License. Unless required by applicable law or agreed to in writing, software distributed
> under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.

배포할 때는 Apache-2.0 전문(위 주소)을 함께 넣어야 한다.

## 글자 판독 재확인 코드 (`skaldi/charspot.py`)

전처리와 글자표 구성은 [manga-ocr-charspot](https://huggingface.co/muscgab/manga-ocr-charspot-base) 의 `core.py`,
`backends/onnx.py` 에서 필요한 부분만 가져와 줄인 것이다.

- 라이선스: Apache License, Version 2.0 (전문은 이 저장소의 LICENSE 와 같다)
- 바꾼 점: 이미지 한 장씩만 받고, 글자별 상자·점수와 GPU 실행은 뺐다

## 독립 창

`uv sync` 가 PyPI 에서 받아 설치하며 저장소에는 넣지 않는다.

- [pywebview](https://github.com/r0x0r/pywebview): BSD-3-Clause
- [PySide6](https://pypi.org/project/PySide6/)(Qt, Qt WebEngine): 리눅스에서만 설치한다. **LGPL-3.0**(또는 GPL·상용).
  실행 파일 하나로 묶어 배포하려면 LGPL 조건(고지, Qt 를 바꿔 끼울 수 있게 하기)을 따로 지켜야 한다

## 파이썬 패키지

`uv sync` 가 받아 설치하며 저장소에는 넣지 않는다. 2026-12-31 에 윈도우 기본 설치 92개의 표기를 훑었고, GPL·AGPL 표기는
없었다. 분할 모델이 쓰는 RF-DETR Seg 2XL 구조는 Apache-2.0 이다(PML 1.0 은 `rfdetr_plus` 의 탐지용 XL·2XL 만 해당하며 쓰지 않는다).
`.venv` 를 통째로 묶어 배포하면 패키지별 고지와 NVIDIA CUDA 라이브러리의 재배포 조건을 따로 확인해야 한다.

## 쓰지 않은 것

[manga-image-translator](https://github.com/zyddnys/manga-image-translator)(GPL-3.0)에도 같은 가중치를 불러오는
코드가 있지만 가져오지 않았다. 이 저장소에는 GPL 코드가 들어 있지 않다. 두 구현의 출력이 같은지만 비교했다
(같은 입력에서 차이 평균 0.09/255, bf16 반올림 수준).

## 그 밖의 모델

2026-12-31 에 각 배포처의 표기를 확인했다. 표기는 바뀔 수 있으니 상업적으로 쓰기 전에 다시 확인할 것.

| 모델 | 쓰는 곳 | 표시된 라이선스 | 주의 |
|---|---|---|---|
| [ogkalu/comic-text-and-bubble-detector](https://huggingface.co/ogkalu/comic-text-and-bubble-detector) | 말풍선·글자 탐지 | Apache-2.0 | |
| [mayocream/koharu-layout-rfdetr-seg-2xl-1152](https://huggingface.co/mayocream/koharu-layout-rfdetr-seg-2xl-1152) | 글자·효과음 분할(기본 켜짐) | other(별도 조건) | **Manga109(학술·비상업)로 학습. 상업적으로 쓰지 말 것.** 모델 카드는 소프트웨어(RF-DETR)만 Apache-2.0 이라 하고, 가중치를 쓰거나 다시 배포할 권리를 따로 적지 않았다. `layout.enabled: false` 로 끌 수 있다 |
| [adambarbato/moji-detect-rfdetr](https://huggingface.co/adambarbato/moji-detect-rfdetr) | 놓친 손글씨 말풍선 찾기(`layout.moji`) | Apache-2.0 | 학습 자료를 공개하지 않는다. 정답은 Gemini 로 만들었다고 적혀 있다 |
| [Hayai OCR v2.7](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova) | 글자 판독 | Apache-2.0 | **비상업 조건(CC BY-NC-SA)의 자료로 학습.** 상업적으로 쓰기 전에 확인할 것 |
| [CharSpot base](https://huggingface.co/muscgab/manga-ocr-charspot-base) | 글자 판독 재확인 | Apache-2.0 | **비상업 조건(CC BY-NC-SA 4.0)의 자료가 학습에 들어 있다**(모델 저장소의 NOTICE.md) |
| [deepghs/anime_face_detection](https://huggingface.co/deepghs/anime_face_detection) | 얼굴 위치 찾기(`render.avoid_faces`) | MIT | 배포자 표기는 MIT 지만 YOLOv8 이다. [Ultralytics 는 자기 도구로 학습한 모델에도 AGPL-3.0 이 적용된다고 주장한다](https://www.ultralytics.com/license). 다시 배포하거나 상업적으로 쓰지 말 것. `render.avoid_faces: false` 로 끌 수 있다 |
| [Gemma 4 26B-A4B](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF) | 번역·읽기 순서 판정(Ollama) | Apache-2.0 | |
| [Qwen3-VL 30B-A3B](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct) | 표지 로고 위치(Ollama) | Apache-2.0 | |
| [Qwen3.8 27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | 손글씨 식자(Ollama) | Apache-2.0 | |
| [tolgacangoz/anytext](https://huggingface.co/tolgacangoz/anytext) | 생성 렌더러(선택 기능) | Apache-2.0 | 함께 받는 anytext-controlnet 도 Apache-2.0 |

Claude 와 Gemini 는 외부 서비스이며, 각 서비스의 이용 약관을 따른다.

## 본문·손글씨 글꼴 (`fonts/`, `fonts/sfx/`)

모두 **SIL Open Font License 1.1** 이다. 전문은 같은 폴더의 `OFL-<이름>.txt` 에 있다. 글꼴 파일만 따로 파는 것은 안 된다.

- `fonts/`: 나눔고딕, 나눔명조, 나눔손글씨 붓, 나눔손글씨 펜, 나눔스퀘어라운드, Noto Sans KR, 학교안심 민들레홀씨
- `fonts/sfx/`: Black Han Sans, Do Hyeon, Dokdo, Gaegu, Jua, Nanum Brush Script
- 나눔스퀘어라운드는 받은 곳에 라이선스 파일이 없었다. `OFL-NanumSquareRound.txt` 는 글꼴 파일 안의 저작권 표시에
  OFL 1.1 전문을 붙여 만든 것이다. OFL 표기는 산돌구름 글꼴 안내에서 확인했다(네이버 공식 안내 페이지로는 확인하지 못했다).
- 학교안심 민들레홀씨는 2027-01-02 에 한국교육학술정보원(KERIS)의
  [배포 페이지](https://copyright.keris.or.kr/wft/fntDwnldView?fntGrpId=GFT202509240000000000003)에서 받았다. OFL 표기는 그 페이지에서
  확인했다. 받은 zip 에 라이선스 파일이 없어 글꼴 안의 저작권 표시에 OFL 1.1 전문을 붙여 두었다. 글꼴 파일은 고치지 않았다.

## 에이전트 스킬 (`.agents/skills/`)

`grill-me`, `grilling` 은 [mattpocock/skills](https://github.com/mattpocock/skills) 의 것이다.
Copyright (c) 2026 Matt Pocock, MIT License — 전문은 `.agents/LICENSE-mattpocock-skills.txt`.
(2026-12-25 의 원본과 비교하면 `grilling/SKILL.md` 만 내용이 다르다.)

## 표지 로고용 글꼴 (`fonts/display/`)

2026-12-06 에 [google/fonts](https://github.com/google/fonts) 의 `ofl/` 에서 받았다. 모두 **SIL Open Font License 1.1** 이다.
글꼴로 그린 결과 이미지는 상업적으로 써도 되고 배포해도 된다. 글꼴 파일을 함께 배포할 때는 OFL 파일을 같이 넣어야 하며,
글꼴 파일만 따로 파는 것은 안 된다. 각 글꼴의 저작권자는 같은 폴더의 `OFL-<이름>.txt` 첫 줄에 있다.

Bagel Fat One, Black And White Picture, Cute Font, Diphylleia, Dongle(Bold), East Sea Dokdo, Gasoek One,
Grandiflora One, Gugi, Hi Melody, Kirang Haerang, Moirai One, Poor Story, Single Day, Song Myung, Stylish, Yeon Sung
