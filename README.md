<div align="center">

# A6-2 · AI가 어디서 틀리는지 진단하는 모델 리포트

**베이스라인 → 딥러닝 → 편향/분산 진단 → 오차 분석 → 개선 재측정**
네 가지 산출물을 같은 252일 / 같은 800장 위에서 다시 잰 기록

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![Tests](https://img.shields.io/badge/tests-34%20passed%20%C2%B7%201%20skipped-3fb950)](#-검증)
[![Gates](https://img.shields.io/badge/gates-4%2F4%20pass-3fb950)](#-게이트)
[![발표 자료](https://img.shields.io/badge/발표%20자료-19%20장-58a6ff)](index.html)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

[**발표 자료**](https://giyeop-cody.github.io/codyssey-A6-2-mission) · [**진단**](reports/diagnosis.md) · [**오차 분석**](reports/error_actions.md) ·
[**베이스라인**](reports/baseline_report.md) · [**누수**](reports/leakage.md) · [**재현**](docs/reproduce-verification.md)

</div>

---

## 한 줄 요약

> **"딥러닝이 이겼다"고 쓰지 않기 위해, 이긴 폭의 신뢰구간까지 쟀다.**

| 실험 | 결과 | 판정 |
|---|---|---|
| 시계열 LSTM-delta vs Naive | MAE 3.188 vs 3.201 (개선 +0.41%) | **유의하지 않음** (95% 구간 −0.049~+0.020, 0 포함) |
| 시계열 level 표현 (첫 시도) | MAE 8.36 (−161%) | **분포 이동** — Train 최대 257, Test 87% 초과 |
| Few-shot FT vs Scratch | 69.96% vs 55.08% (+14.88%p) | 전이학습 이점 확인 |
| Few-shot LP vs FT | 0.811~0.839 vs 0.775~0.838 | **겹침 — 우열 주장 안 함** |
| 오차 분석 | 오류 134건 중 고양이↔개 95건 (70.9%) | 데이터 품질 < **클래스 유사성** |
| 신뢰도 보정 | 평균 신뢰 91.7% vs 실제 정확도 83.3% | **과신** (ECE 0.085) |

## 미션 6개 산출물 → 이 레포의 어디

| # | 요구 | 산출물 | 상태 |
|---:|---|---|---|
| 1 | 전이학습 + 시계열 RNN 소스 | [`src/transfer.py`](src/transfer.py), [`src/ts_models.py`](src/ts_models.py), [`src/ts_baselines.py`](src/ts_baselines.py) | 완료 |
| 2 | 성능 진단 리포트 (편향/분산 + 해결 전략) | [`reports/diagnosis.md`](reports/diagnosis.md) | 완료 |
| 3 | 오차 분석표 (오분류 134건, 태그 + 조치) | [`reports/errors.csv`](reports/errors.csv) 정본 + [`reports/error_actions.md`](reports/error_actions.md) | 완료 (30건 이미지 판독) |
| 4 | 베이스라인 비교 리포트 | [`reports/baseline_report.md`](reports/baseline_report.md), [`reports/baselines.csv`](reports/baselines.csv) | 완료 (베이스라인 9종) |
| 5 | 필수 시각화 4종 | `figures/` — 학습 곡선 2장 · 예측 vs 실제 · 베이스라인 막대 · 오분류 갤러리 | 완료 |
| 6 | 누수 방지 근거 + 실측 | [`reports/leakage.md`](reports/leakage.md), [`scripts/run_leakage_demo.py`](scripts/run_leakage_demo.py) | 완료 |

## 파이프라인

```
AAPL 일봉 1255개 · 시간순 7/1/2                          CIFAR-10 4클래스 · ResNet18
        │ Train 통계로만 정규화                                  │ 공식 train 안 k-shot
        ▼                                                        ▼
┌─────────────────────────────────┐                      ┌─────────────────────────────────┐
│ [R3] 베이스라인 9종             │                      │ [R1] Linear Probing vs FT       │
│ Naive / SMA(5,10,20)            │                      │ k = 10 / 20 / 40                │
│ EMA(.1,.3,.5) / 선형(t,lag20)   │                      │ 시드 3개                        │
└─────────────────────────────────┘                      └─────────────────────────────────┘
                ▼                                                        ▼
┌─────────────────────────────────┐                      ┌─────────────────────────────────┐
│ [R4] LSTM/GRU × level/delta     │                      │ [R2] 오분류 134건 추출          │
│ 5시드 학습 곡선                 │                      │ 자동 태그 + 30건 판독           │
│ 편향/분산 진단 → 조치           │                      │ → 태그별 조치 매핑              │
└─────────────────────────────────┘                      └─────────────────────────────────┘
                ┴───────────────────────────┬────────────────────────────┴
                                            ▼
                            [R5] 누수 4검사 + 위반 실측 6종
                                            ▼
                         게이트 G1~G4 · pytest 34 · 발표 자료
```

## 핵심 수치

<table>
<tr>
<td width="25%" align="center">

**시계열 개선**
### +0.41%
<sub>Naive 3.201 → LSTM-delta 3.188<br>95% CI 0 포함 → 유의하지 않음</sub>

</td>
<td width="25%" align="center">

**전이학습 이점**
### +14.88%p
<sub>Scratch 55.08% → FT 69.96%<br>64px · 8 epoch · 3시드</sub>

</td>
<td width="25%" align="center">

**오차 집중도**
### 70.9%
<sub>오류 134건 중 고양이↔개 95건<br>dog→cat 57건 · cat→dog 38건</sub>

</td>
<td width="25%" align="center">

**과신**
### ECE 0.085
<sub>평균 신뢰 91.7% vs 정확도 83.3%<br>Test 정확도 0.833, 0.8–0.9 구간은 20%p 과신</sub>

</td>
</tr>
</table>

## 필수 시각화 4종 (그리고 해설)

### ① Train/Validation 손실 곡선 — 편향/분산 진단

<img src="figures/ts_learning_curves.png" width="900">

| 패널 | 끝 Gap | 진단 | 근거 |
|---|---:|---|---|
| LSTM-level | 0.002 | **분포 이동** (과적합 아님) | Train/Validation 손실이 비슷한데 Test MAE 가 Naive 의 2.6배 |
| GRU-level | 0.003 | 동일 | Test 가격 86.9% 가 Train 범위 밖 |
| LSTM-delta | 0.362 | **High Variance** | Train 0.93, Validation 1.24 → early stopping 적용 |
| GRU-delta | 0.375 | High Variance | 시드 5개 모두 같은 모양 |

> "Train 이 낮고 Validation 이 높으면 정규화"라는 공식은 level 표현에서 **틀린 처방**이 된다.
> level 의 문제는 과적합이 아니라 학습 구간 밖의 가격이었다.

<img src="figures/cnn_learning_curves.png" width="520">

CNN(FT, k=40, 3시드)은 Train 0.05 / Validation 0.35 에서 멈춘다 — 전형적인 High Variance.
k 가 커질수록 Validation 최저가 0.555 → 0.434 → 0.348 로 내려가므로, **표본 추가**가 가장 직접적인 처방이다.

### ② 예측 vs 실제

<img src="figures/timeseries_pred.png" width="900">

| 선 | 의미 |
|---|---|
| 검정 실선 | 실제 종가 |
| 주황 | LSTM-delta (5시드 평균) — 실제를 거의 따라간다 |
| 파랑 | GRU-delta (5시드 평균) |
| 빨강 점선 | LSTM-level — Train 최댓값(257) 근처에 눌러앉아 300 구간을 못 따라간다 |

level 이 나쁜 이유는 예측력 부족이 아니라 **출력 범위 제한**이다. delta 는 y(t−1) 에 변화량을 더하므로
범위 제한이 사라진다. 대신 변화량 자체의 예측력이 낮아 Naive 와 거의 같은 성능이 된다 — 두 사실이
모순이 아니라는 점이 이 그림의 핵심이다.

### ③ 베이스라인 비교 막대

<img src="figures/baseline_bar.png" width="820">

| 모델 | MAE | Naive 대비 |
|---|---:|---:|
| Naive | 3.201 | – |
| EMA(0.5) | 3.832 | −19.7% (Naive보다 나쁨) |
| 선형회귀(lag 20) | 3.405 | −6.4% |
| **LSTM-delta** | **3.188** | **+0.41%** |
| **GRU-delta** | **3.193** | **+0.27%** |
| LSTM-level | 8.364 | −161% |
| GRU-level | 9.315 | −191% |

SMA·EMA 는 최근 값을 평균으로 희석하느라 Naive 보다 나쁘다. 주가 예측에서 "복잡한 모델"이
"어제 값을 그대로 쓰는 것"을 못 이기는 이유를 보여주는 표다. 선형회귀(시간 t)는 추세 외삽으로 37.08.

### ④ 오분류 이미지 갤러리 (태그별 그룹)

<img src="figures/error_gallery.png" width="820">

| 그룹 | 30건 중 | 대표 관찰 |
|---|---:|---|
| 데이터 품질 | 7 | 어두운 털, 흐린 얼굴 |
| 배경/잡음 | 7 | 난간·가구와 융합, 원경의 트럭 |
| 객체 부분 촬영 | 5 | 얼굴만 확대, 하단 잘림 |
| 클래스 유사성 | 11 | 뾰족한 귀의 개, 긴 목의 흰 고양이 |

갤러리에서 **같은 이미지가 어느 그룹에 속했는지**는 [`reports/error_gallery_groups.csv`](reports/error_gallery_groups.csv) 에,
원본 이미지는 [`figures/error_review_30/`](figures/error_review_30/) 에 있다.

## Few-shot (CIFAR-10 4클래스, ResNet18 112px, 3시드, Test 800장)

| k (클래스당) | LP (헤드만 학습) | FT (전체 미세 조정) |
|---:|---|---|
| 10 | 0.811 ± 0.024 | 0.775 ± 0.042 |
| 20 | 0.830 ± 0.005 | 0.823 ± 0.008 |
| 40 | 0.839 ± 0.007 | 0.838 ± 0.014 |

세 구간 모두 평균±표준편차가 겹친다. 그래서 "LP 가 낫다/FT 가 낫다"를 주장하지 않는다.
k=10 에서 FT 의 표준편차가 0.042 로 큰 것은 표본 40장에서 전체 가중치를 학습하는 절차 자체가
불안정하다는 뜻이고, 이것이 **검증 손실 기준 체크포인트 복원**을 기본으로 넣은 이유다.

## 진단이 틀린 가설을 어떻게 걷어냈는가

| 가설 | 검증 | 결과 |
|---|---|---|
| "어두워서 틀린다" | 어두운 이미지 오류율 vs 전체 | 21.5% vs 16.8% → **가설 약함** |
| "라벨이 잘못됐다" | 자동 '라벨 의심' 40건 중 30건 판독 | 확정 0건, 1건 판독 불가 → **기각** |
| "정규화를 더 걸면 좋아진다" | weight_decay 0.005 + BN 동결 대조 | 42.67% vs 69.96% → **역효과** |
| "딥러닝이 Naive 를 이긴다" | 부트스트랩 95% 구간 | 0 포함 → **주장 보류** |
| "누수는 성능을 좋게 만든다" | 4종 누수 실측 | 셔플 +6.8%, **레벨 look-ahead −23%** → **성능 상승이 아니라 의미 상실** |

## 누수 방지 — 검사만이 아니라 "심어서" 측정

| 시나리오 | 위반 항목 | MAE | 정상 대비 |
|---|---|---:|---:|
| 정상 | – | 3.4489 | 기준 |
| 셔플 분할 | 시간순 분할 | 3.2142 | **+6.81%** (좋아 보임) |
| 전체 구간 fit 표준화 | 전처리 fit | 3.4744 | −0.74% (나빠 보임) |
| 레벨 look-ahead | 윈도우 | 4.2429 | −23.02% (나빠 보임) |
| **delta look-ahead** | 윈도우 | **0.00039** | **+99.99%** (즉시 드러남) |
| 중심 이동평균 | 피처 시점 | 2.1333 | **+38.15%** (좋아 보임) |

정상 파이프라인은 `src/leakcheck.py` 의 4검사(시간순 분할·Train fit·과거 윈도우·인과 피처)를 통과하고,
위반 4종은 모두 `AssertionError` 로 실패한다. 자세한 근거는 [누수 리포트](reports/leakage.md).

## 게이트

| 게이트 | 통과 조건 | 이 레포에서의 판정 | 근거 |
|---|---|---|---|
| G1 누수 | 정상 PASS + 위반 4종 실패 + 심은 실측 | PASS | `tests/test_leakcheck.py`, `leakage_demo.csv` |
| G2 베이스라인 | ≥2종 · 동일 Test 구간 · 개선율 정의 | PASS (9종, +0.41%) | `baselines.csv`, `timeseries_significance.csv` |
| G3 오차 분석 | ≥30건 · 태그 · 조치 매핑 | PASS (134건, 30건 판독) | `errors.csv`, `error_action_map.csv` |
| G4 전이학습 | LP vs FT × few-shot + Scratch 대조 | PASS (측정 완료, **우열 보류**) | `fewshot.csv`, `transfer-controls.json` |

> 게이트 통과는 **측정·보고가 빠짐없이 되었다**는 뜻이지 **모델이 우수하다**는 뜻이 아니다.

## 검증

```bash
pip install -r requirements.txt
python scripts/run_timeseries.py       # 약 3~5분 (CPU)
python scripts/run_leakage_demo.py     # 수 초
python scripts/run_transfer.py         # 수십 분 (GPU 권장)
python scripts/run_errors.py
python scripts/derive_error_analysis.py
python scripts/make_gates.py
python -m pytest -q                    # 34 passed · 1 skipped (torch 미설치 시)
```

| 검사 | 무엇을 강제하는가 |
|---|---|
| `tests/test_leakcheck.py` | 누수 4종: 정상 PASS + 위반 FAIL |
| `tests/test_consistency.py` | README·리포트 숫자 = CSV 재계산, 용어 통일, 작성 이력 금지 |
| `tests/test_gates.py` | G1~G4 판정이 `reports/gates.json` 에 기록됐는지 |
| `tests/test_repo_shape.py` | README·학습맵·시드 리터럴 규칙, 덱·PPT 산출물 존재, 테스트 수 일치 |
| `tests/test_frozen_input.py` | 입력 고정(fixture 해시) — 네트워크 없이 같은 데이터 |
| `tests/test_evaluation_improvements.py` | 바깥 기준 베이스라인 인과성 (torch 있으면 체크포인트 복원) |

그림만 다시 그리기: `python scripts/plot_timeseries.py`, `plot_transfer.py`, `plot_error_gallery.py`.

## 문서

| 문서 | 내용 |
|---|---|
| [진단 리포트](reports/diagnosis.md) | 편향/분산/분포 이동 판정과 조치, 재측정 |
| [오차 분석표](reports/error_actions.md) | 134건 정본, 30건 이미지 판독, 태그→조치 |
| [베이스라인 리포트](reports/baseline_report.md) | 9종 비교, 개선율, 부트스트랩 |
| [누수 리포트](reports/leakage.md) | 4체크 대응표 + 위반 실측 |
| [재현 가이드](docs/reproduce-verification.md) | 데이터 해시, 실행 순서, 소요 시간 |
| [개선 기록](docs/evaluation-improvements.md) | 요구 대조 후 고친 것과 남은 것 |
| [학습 맵](docs/learning-map.md) | 계획 vs 실측이 달라진 지점 |
| [발표 자료](index.html) | 19장 HTML 덱 — `python scripts/build_deck.py` 로 재생성 |
| [발표 자료 (PPT)](presentation/A6-2-발표자료.pptx) | 18장 PPTX — `python scripts/build_pptx.py` 로 재생성 |

## 변경 이력 (요약)

| 시점 | 내용 |
|---|---|
| 2026-10-11 | 베이스라인 9종 · LSTM/GRU level/delta · few-shot LP/FT · 오차 134건 · 누수 4검사 |
| 2026-12 | 진단/오차/누수 리포트 재작성, 누수 위반 실측, ECE·클래스별 정확도, 갤러리 태그 그룹, README↔CSV 계약 테스트, 발표 자료 |

## 남은 것 (숨기지 않는다)

| 항목 | 현재 | 다음 |
|---|---|---|
| 딥러닝의 유의한 우위 | +0.41%, 유의하지 않음 | 거래량·환율 입력, walk-forward, 다종목 |
| LP vs FT 결론 | 시드 3개, 겹침 | 시드 5개 이상, 클래스 확대 |
| 라벨 오류 | 30건 판독, 확정 0 | 원본 해상도 재검토 |
| 이미지 해상도 | 32 → 112 업샘플 | 원본 해상도 학습 |
| 보너스 | Random Search·Attention 미수행 | – |
