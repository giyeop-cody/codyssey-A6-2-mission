# 성능 진단 리포트 (편향/분산) — 2026-12-08 개정

> 근거 그림: `figures/ts_learning_curves.png`, `figures/cnn_learning_curves.png` (X=Epoch, Y=Loss, Train·Validation 오버레이)
> 근거 수치: `reports/ts_curves.csv`, `reports/fewshot_curves.csv` (아래 표의 값은 이 CSV 에서 시드 평균으로 계산)
> 용어: Train / Validation / Test 로 통일 (미션 §7).
>
> **개정 사유**: 2026-10-11 판의 문구 일부가 그림과 맞지 않았다 (delta "격차 작음", FT "함께 감소·정체"). 곡선을 수치로 다시 읽고 고쳤다.

## 0. 판정 규칙 (미션 §4-3 표)

| 상태 | Train Loss | Validation Loss | 해결책 |
|---|---|---|---|
| High Bias | 높음 | 높음 (비슷) | 모델 복잡도↑ |
| High Variance | 낮음 | 높음 (큰 격차) | 정규화, 데이터↑ |

"높다/낮다"는 절대값이 아니라 **비교 기준**으로 판단한다. 시계열은 Naive 예측의 오차, 이미지는 같은 모델의 다른 에폭·다른 설정과 비교한다. 격차가 **처음부터 있는지**, **학습이 진행되며 벌어지는지**를 구분한다. 처음부터 있는 격차는 분포 차이, 벌어지는 격차는 과적합 신호다.

## 1. 시계열 LSTM/GRU (AAPL 일봉, lags=20, 5시드 평균)

| 표현 | 모델 | 1 에폭 Train / Validation | Validation 최저 시점 (에폭) Train / Validation | 마지막 에폭 Train / Validation |
|---|---|---|---|---|
| level | LSTM | 0.660 / 1.178 | (83) 0.0107 / 0.0123 | (108) 0.0103 / 0.0133 |
| level | GRU | 0.606 / 1.072 | (114) 0.0107 / 0.0125 | (139) 0.0105 / 0.0130 |
| delta | LSTM | 1.019 / 1.249 | (16) 1.003 / 1.240 | (41) 0.933 / 1.289 |
| delta | GRU | 1.020 / 1.252 | (11) 1.012 / 1.241 | (36) 0.974 / 1.304 |

MSE 는 Train 구간 통계로 표준화한 값이다. 각 모델은 Validation 최저 시점의 가중치를 복원해 Test 를 평가했다 (early stopping, patience 25).

### 1-1. level 표현: 편향도 분산도 아닌 **분포 이동**
- Train 0.0107, Validation 0.0123 으로 둘 다 낮고 격차도 작다. 곡선만 보면 정상 수렴이다.
- 그런데 Test MAE 는 8.36 / 9.32 로 Naive 3.20 보다 2.6~2.9배 나쁘다. 원인은 **Test 가격의 87%가 Train 최댓값(257)보다 높다**는 데 있다 (`timeseries_summary.json` 의 `test_frac_above_train_max`). 가격 수준을 예측하는 모델은 학습 범위 밖의 값을 내지 못한다. `figures/timeseries_pred.png` 아래 두 칸에서 빨간 예측선이 300 근처에서 멈추는 모습이 그 증거다.
- 조치: 가격 수준 대신 **변화량(delta) 표현**으로 바꿨다. 입력은 과거 일간 변화량, 출력은 다음 날 변화량이고, 예측 가격은 ŷ(t) = y(t−1) + Δ̂ 로 복원한다. 결과는 MAE 8.36 → 3.19 (LSTM), 9.32 → 3.19 (GRU) 이다.

### 1-2. delta 표현: **초반 High Bias, 그 뒤 High Variance**. early stopping 이 경계에서 멈춘다
- **1 에폭부터 격차가 있다** (Train 1.02 / Validation 1.25). 이건 과적합이 아니다. Validation 기간의 일간 변화량 분산이 Train 기간보다 1.24배 크기 때문이다 (표준편차 3.19 → 3.55 USD). 모델이 아무것도 배우기 전에도 이만큼 차이가 난다.
- 그 기준선에서 보면 Validation 최저 시점까지 Validation MSE 는 1.249 → 1.240 으로 **0.7%만 줄었다**. Train 도 거의 그대로다 (1.019 → 1.003). 모델이 "변화 0"(= Naive)에서 거의 벗어나지 못했다는 뜻이고, 이 구간은 **High Bias(정보 부족)** 쪽이다. 일간 변화량은 과거 변화량만으로는 거의 예측되지 않는다.
- 그 뒤로는 **Train 이 내려가고 (1.003 → 0.933) Validation 이 올라간다 (1.240 → 1.289)**. 격차가 0.24 → 0.36 으로 벌어진다. 전형적인 **High Variance(과적합)** 신호다. 모델이 Train 의 잡음을 외우기 시작한 것이다.
- 현재 조치와 근거:
  - early stopping 으로 Validation 최저 시점(평균 11~16 에폭)의 가중치를 복원한다. 과적합 구간의 가중치는 Test 에 쓰이지 않는다.
  - 결과는 Naive 대비 MAE +0.41% (LSTM), +0.27% (GRU) 개선이다. 5시드 중 LSTM 4/5, GRU 5/5 가 Naive 보다 낮다. 0.01 USD 수준이라 **실용적 우위는 주장하지 않는다**.
- 추가 실험 (보너스, `reports/bonus.md`): Random Search 로 dropout·weight decay·hidden·lags 를 함께 탐색했다. Attention 도 추가해 정규화나 구조 변경으로 Validation 이 더 내려가는지 확인했다. 결과는 그 문서에 있다.

## 2. Few-shot CNN (CIFAR-10 4클래스, ResNet18 사전학습, k=40, 3시드)

| 전략 | Validation 최저 시점 (에폭) Train / Validation | 마지막 에폭 Train / Validation |
|---|---|---|
| Linear Probing (LP) | (12) 0.201 / 0.409 | (300) 0.001 / 0.560 |
| Fine-tuning (FT) | (3) 0.162 / 0.348 | (15) 0.049 / 0.463 |

### 2-1. 판정: **High Variance (과적합)**
- FT 는 3 에폭 이후 Train loss 가 0.16 → 0.05 로 계속 내려가지만 Validation loss 는 0.35 → 0.46 으로 **33% 올라간다**. 마지막 에폭 기준 격차는 약 9배다. LP 도 같은 모양이다 (Train 0.001, Validation 0.560).
- 원인은 표본 수다. 클래스당 40장, 총 160장으로 약 1,170만 파라미터(ResNet18 전체)를 미세 조정했다. 미션이 말하는 "데이터가 적은 환경"의 전형적인 분산 문제다.
- **주의 (정직한 기록)**: `reports/fewshot.csv` 와 오차 분석에 쓴 `cnn_test_predictions.csv` 는 2026-10-10 실행 결과다. 그때 코드는 **15 에폭을 다 돈 마지막 가중치로 Test 를 평가했다** (최저 시점 복원 없음). 그래서 오차 분석 대상 모델은 과적합 구간의 모델이다.

### 2-2. 해결 전략과 실측 (`reports/transfer-controls.json`, 64px·클래스당 40장·3시드)

| 조치 | 이유 | 결과 (Test 정확도, 시드 평균±표준편차) | 채택 |
|---|---|---|---|
| Validation 최저 시점 복원 + early stopping (patience 5) | 과적합 구간 가중치 배제 | FT 69.96% ± 2.32% | 기본값으로 채택 (`src/transfer.py`) |
| 사전학습 대신 Scratch | 사전학습의 효과 분리 | 55.08% ± 2.89% (FT 대비 −14.9%p) | — (대조군) |
| 강한 정규화 (weight decay 0.005 + BN 동결) | 분산 축소 시도 | 42.67% ± 3.57% (FT 대비 −27.3%p) | 기각. 정규화를 너무 세게 걸어 High Bias 로 넘어감 |

- 이 대조 실험은 64px 설정이라 112px 의 LP/FT 표(`fewshot.csv`)와 숫자를 섞지 않는다.
- 데이터를 늘리는 방향(미션 표의 "데이터↑")은 오차 분석 결과와 연결된다. 오분류의 70.9% 가 고양이↔개 상호 혼동이므로 해당 클래스 표본 추가와 해상도 상향이 우선이다 (`reports/error_actions.md`).

## 3. 구조 문제 vs 데이터 문제 구분 (곡선 × 오차 분석 교차)

| 관찰 | 곡선 신호 | 오차 분석 신호 | 결론 |
|---|---|---|---|
| 시계열 level | 수렴 정상 | Test 가격 87%가 Train 범위 밖 | 데이터(분포) 문제 → 표현 변경 |
| 시계열 delta | 초반 정체 후 격차 확대 | Naive 와 거의 같은 예측 | 정보 부족(High Bias) + 과적합 구간 차단 |
| CNN FT | 격차 확대 (High Variance) | 고양이↔개 혼동 70.9%, 어두움·흐림 태그는 전체 오류율과 차이 작음 | 표본 수·유사 클래스 문제. 조명 증강은 우선순위 낮음 |

## 4. 한계
- 시계열은 1개 종목, 이미지는 4클래스·3시드다. 일반화 주장은 하지 않는다.
- CNN 오차 분석은 과적합 구간의 마지막 가중치 모델 1개(seed0)에 대한 것이다. 최저 시점 복원 모델로 오차 분석을 다시 하면 오류 수와 구성이 달라질 수 있다.
- 오차 원인의 최종 태그는 사람 검토(`reports/human-review/`) 결과로 확정한다 (미션 §7).
