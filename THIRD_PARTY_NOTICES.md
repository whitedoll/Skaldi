# 외부 구성 요소 라이선스 고지

이 저장소가 쓰거나 내려받는 외부 코드·모델 중 지우기(LaMa)와 관련된 것의 라이선스를 정리한다.
(2026-11-30 에 각 배포처에서 확인한 내용이다. 배포하기 전에 다시 확인할 것.)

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

## 쓰지 않은 것

[manga-image-translator](https://github.com/zyddnys/manga-image-translator)(GPL-3.0)에도 같은 가중치를 불러오는
코드가 있지만 가져오지 않았다. 이 저장소에는 GPL 코드가 들어 있지 않다. 두 구현의 출력이 같은지만 비교했다
(같은 입력에서 차이 평균 0.09/255, bf16 반올림 수준).

## 그 밖의 모델

- 분할 모델(koharu)은 Manga109 로 학습된 학술·비상업 용도 모델이다(README '주의').
- 글꼴은 `fonts/`, `fonts/sfx/`, `fonts/display/` 의 OFL 무료 글꼴이다(각 OFL 파일 참고).
- 표지 로고 비전 모델(`cover.locate_model`, 기본 Qwen3-VL 30B-A3B)은 Ollama 로 받아 쓴다. 저장소에 넣지 않는다.

## 표지 로고용 글꼴 (`fonts/display/`)

2026-12-06 에 [google/fonts](https://github.com/google/fonts) 의 `ofl/` 에서 받았다. 모두 **SIL Open Font License 1.1** 이다.
글꼴로 그린 결과 이미지는 상업적으로 써도 되고 배포해도 된다. 글꼴 파일을 함께 배포할 때는 OFL 파일을 같이 넣어야 하며,
글꼴 파일만 따로 파는 것은 안 된다. 각 글꼴의 저작권자는 같은 폴더의 `OFL-<이름>.txt` 첫 줄에 있다.

Bagel Fat One, Black And White Picture, Cute Font, Diphylleia, Dongle(Bold), East Sea Dokdo, Gasoek One,
Grandiflora One, Gugi, Hi Melody, Kirang Haerang, Moirai One, Poor Story, Single Day, Song Myung, Stylish, Yeon Sung
