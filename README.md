# DETOX
# VideoQA를 위한 능동형(Pro-Active) 신호 정제 및 시간적 MMR 키프레임 샘플링

긴 영상에서 VideoQA(비디오 질의응답)에 가장 유용한 프레임을 선택하는 **능동형(Pro-Active)**
키프레임 샘플러입니다. BLIP/CLIP 관련성 점수는 노이즈와 국소 스파이크가 많아 그대로 상위 K개를
취하면(Top-K) 잡음 피크에 낚이거나 한 구간에 몰립니다. 본 방법은 이 신호를 3단계로 **정제(Detox)**
합니다: ① **엣지 보존 확산**으로 구조는 유지한 채 잡음만 제거 → ② **적응형 임계화**로 의미 있는
후보 프레임만 선별 → ③ **시간적 MMR**로 시간축 다양성까지 확보한 최종 K개를 선택합니다.

핵심 구현: [`frame_selector_detox.py`](frame_selector_detox.py) → `ProActiveSampler`.

---

## 왜 신호 정제(Detox)인가?

프레임별 관련성 점수 `s(t)`를 그대로 쓰면 생기는 문제와, 각 모듈이 이를 어떻게 해결하는지:

| 문제 | 해결 모듈 |
|------|-----------|
| 점수 곡선의 잡음·스파이크 → 단순 Gaussian 평활화는 실제 경계까지 뭉갬 | **① Perona-Malik 이방성 확산** (엣지 보존 denoising) |
| 고정 임계값은 영상마다 다른 점수 분포에 맞지 않음 | **② Rosin 단봉 임계화 + 지역 적응형 임계화** (하이브리드) |
| 후보가 고득점 한 구간에 몰림 → 시간적 커버리지 상실 | **③ 시간적 MMR** (temporal-distance 기반 다양성) |

---

## 방법 — 3단계 파이프라인

### ① 동적 Perona-Malik 확산 (엣지 보존 평활화)
Savitzky-Golay 다항식 사전 필터(window=7, polyorder=2)로 미세 잡음을 1차 제거한 뒤,
Perona-Malik 이방성 확산으로 **경계(급격한 관련성 전이)는 보존**하면서 평탄 구간의 잡음만
확산·제거합니다. 확산 계수의 임계값 `κ`는 **그래디언트의 90 백분위수로 자동 결정**됩니다
(수동 지정 불필요).
```python
c_east = exp(-(∇u)² / κ²)          # κ = percentile(|∇u|, 90) 자동
u += γ · div(c · ∇u)               # n_iter=20, γ=0.1
```

### ② 하이브리드 적응형 임계화 (후보 선별)
서로 보완적인 두 임계값의 합집합으로 후보 프레임을 뽑고, 안전망으로 Top-K를 합칩니다.
- **Rosin 단봉 임계화**: 히스토그램의 최빈 피크와 마지막 비영 구간을 잇는 직선에서 가장 먼
  지점을 임계값으로 삼는 기하학적 방법(배경 피크 + 꼬리 형태에 강함).
- **지역 적응형 임계화**: 슬라이딩 윈도우(기본 60)의 `평균 + α·표준편차`로 국소 임계값 산출.
```python
candidates = (scores ≥ rosin_thresh) ∪ (scores ≥ local_thresh) ∪ Top-K
```

### ③ 시간적 MMR 선택 (다양성 확보)
영상 특징 벡터 없이 **프레임 간 시간 거리**만으로 다양성을 정의하는 MMR을 반복 적용합니다.
이미 선택된 프레임과 시간적으로 가까울수록 중복(redundancy) 페널티가 커져, 고득점이면서도
시간축에 고르게 퍼진 K개가 선택됩니다.
```python
Sim(i, j)  = exp( -(i-j)² / (2σ²) )                    # σ=15 (시간 감쇠)
MMR(i)     = λ · Relevance(i) − (1−λ) · max_j Sim(i, j) # λ=0.6
```

---

## 주요 파라미터

파라미터-라이트 설계로, 아래 기본값은 모든 벤치마크에서 그대로 사용하도록 튜닝되어 있습니다.

| 모듈 | 파라미터 | 기본값 | 의미 |
|------|----------|--------|------|
| ① PM 확산 | `n_iter`, `γ`, `κ` | 20, 0.1, **auto** | 확산 반복/스텝, 엣지 임계(90분위 자동) |
| ① SavGol | `window`, `polyorder` | 7, 2 | 사전 평활 |
| ② 임계화 | `window_size`, `α`, `top_k` | 60, 1.0, 5 | 지역 윈도우/민감도/안전망 |
| ③ MMR | `k`, `λ`, `σ` | **K**, 0.6, 15 | 프레임 수 / 관련성-다양성 균형 / 시간 감쇠 |

---

## 저장소 구조

```
Detox_Keyframe_Sampler/
├── frame_selector_detox.py            # 샘플러 본체 (ProActiveSampler)
├── requirements.txt                   # 전체 연구 환경 (pip)
├── README.md                          # 본 문서
└── lmms-eval/                         # 평가 하네스 (VideoQA 정확도)
    └── lmms_eval/
        ├── tasks/                     # longvideobench, videomme, nextqa, egoschema, mlvu, ...
        └── models/                    # llava_onevision, qwen2_vl, llava_vid, ... (use_topk=True)
```

---

## 설치

```bash
# Python 3.10–3.12. VideoQA 평가 단계에는 CUDA GPU가 필요합니다.
# (신호 처리에 scipy / scikit-image 사용)
pip install -r requirements.txt

# 평가 하네스 설치 (editable):
cd lmms-eval && pip install -e . && cd ..
```

---

## 데이터 준비 — 프레임별 관련성 점수

샘플러는 **사전 계산된** 프레임별 관련성 점수를 입력으로 사용합니다. 이미지–텍스트 매칭
모델(BLIP/CLIP)로 한 번 생성해 두며, 서로 정렬된 두 개의 JSON 파일을 만듭니다:

| 파일 | 내용 |
|------|------|
| `scores.json` | (QA 항목별) 프레임별 관련성 점수 리스트 |
| `frames.json` | (QA 항목별) 위 점수가 대응되는 실제 프레임 인덱스 리스트 |

> 본 프로젝트에서는 AKS 스코어링 파이프라인
> (`blip_image_text_matching.py` / `feature_extract*.py`)으로 생성하며,
> `AKS/outscores/<dataset>/blip/{scores.json,frames.json}` 에 저장됩니다.

---

## 1단계 — 샘플러 실행

`frame_selector_detox.py` 하단의 경로를 수정하거나
`process_lvb_dataset_parallel(...)` 를 직접 호출한 뒤 실행합니다:

```bash
python frame_selector_detox.py
```

`process_lvb_dataset_parallel` 의 입력 / 출력:

| 인자 | 의미 |
|------|------|
| `input_json_path` | 벤치마크 QA JSON (예: `egoschema/test.json`, `lvb_val.json`) |
| `blip_score_path` | `scores.json` (프레임별 관련성) |
| `frames_json_path`| `frames.json` (해당 점수의 프레임 인덱스) |
| `k` | **선택할 프레임 수** |
| `output_json_path`| 증강되어 저장되는 JSON (`include_frame_idx_*.json`) |
| `visualize` | `True` 이면 항목별 점수·임계값·선택 프레임 시각화 저장 |

각 출력 항목에는 다음이 추가됩니다(점수 인덱스는 실제 프레임 인덱스로 매핑됨):
```json
{ "...": "...", "frame_idx": [52, 67, 202, ...], "frame_num": 8, "use_topk": false }
```

---

## 2단계 — lmms-eval 로 VideoQA 정확도 평가

1단계에서 생성한 JSON을 태스크의 `data_files` 로 지정합니다. 예를 들어
`lmms-eval/lmms_eval/tasks/longvideobench/longvideobench_val_v.yaml` 에서:

```yaml
dataset_kwargs:
  data_files: {"validation": include_frame_idx_detox_k32.json}
```

그 다음 평가를 실행합니다. 모델은 `use_topk=True` 를 통해 각 항목의 `frame_idx` 리스트를
읽어 **정확히 그 프레임들만** 디코딩합니다:

```bash
cd lmms-eval
accelerate launch --num_processes 4 --main_process_port 12345 -m lmms_eval \
    --model llava_onevision \
    --model_args pretrained=lmms-lab/llava-onevision-qwen2-7b-ov,use_topk=True \
    --tasks longvideobench_val_v \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix llava_onevision_detox \
    --output_path ./results/
```

### 프레임 인덱스가 소비되는 방식
`use_topk=True` 이면 VideoQA 모델은 기본 균일 샘플러를 우회하고 다음을 수행합니다:
```python
top_id    = doc['frame_idx']          # ProActive(Detox) 샘플러가 생성
frame_idx = sorted(top_id[:max_frames_num])
spare_frames = vr.get_batch(frame_idx)   # 정확히 이 프레임들을 디코딩
```
따라서 실험 간 **유일한 변수는 프레임 선택 연산자**뿐이며, 동일한 VQA 모델 아래에서
샘플링 전략을 공정하게(apples-to-apples) 비교할 수 있습니다.

---

## 지원 벤치마크 / 모델

- **벤치마크:** LongVideoBench, Video-MME, NExT-QA, EgoSchema, MLVU, LVBench (`lmms_eval/tasks/` 참조).
- **모델:** `lmms_eval/models/` 의 `use_topk` 지원 모델 — 예: `llava_onevision`,
  `qwen2_vl`, `llava_vid`, `longva`, `llama_vid`.

---

## 라이선스

`lmms-eval/` 평가 하네스는 원본 라이선스를 따릅니다(`lmms-eval/LICENSE` 참조).
`frame_selector_detox.py` 샘플러는 연구 목적으로 공개됩니다.
