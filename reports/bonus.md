# 보너스 과제 (미션 §5) — Random Search(Coarse-to-Fine) · Attention

실행: `python scripts/run_bonus.py` (CPU 399초) · 2026-12-08
데이터: 본 과제와 같은 AAPL 일봉, Train/Validation/Test = 7/1/2 시간순 분할, delta 표현, Train 구간 통계로만 정규화
산출: `reports/bonus_random_search.csv` (36회 전체), `reports/bonus_results.csv`, `reports/bonus_summary.json`, `figures/bonus_random_search.png`, `figures/bonus_attention.png`

## 1. Hyperparameter Tuning — Random Search, Coarse → Fine

### 설계
- **왜 Grid 가 아닌가**: 7개 파라미터를 값 3~5개씩 Grid 로 돌리면 수천 회다. Random Search 는 같은 횟수로 각 파라미터마다 더 많은 서로 다른 값을 본다. 중요한 파라미터가 소수일 때 특히 유리하다.
- **Coarse (24회)**: 넓은 범위에서 무작위로 뽑았다.
  - cell ∈ {LSTM, GRU}, hidden ∈ {8, 16, 32, 64, 128}
  - lr ∈ [1e-4, 1e-2] (log), lags ∈ {5, 10, 20, 40, 60}
  - dropout ∈ [0, 0.5], batch ∈ {16, 32, 64}, weight decay ∈ [1e-6, 1e-2] (log)
- **Fine (12회)**: Coarse 상위 3개 설정 주변에서 다시 뽑았다. lr 과 weight decay 는 ×/÷2~3, dropout 은 ±0.1, 이산값은 이웃 값까지.
- **선택 기준**: Validation MSE (시드 0) 만 쓴다. Test 는 선택에 쓰지 않는다. 최종 설정만 5시드로 다시 학습해 Test 를 한 번 평가했다.

### 결과
- Validation MSE: Coarse 중앙값 1.242 → Fine 중앙값 1.238. 전체 최저는 1.2227 (Fine 27번: GRU, hidden 128, lr 0.0097, lags 40, dropout 0.44, weight decay 0.0096).
- 36회 전체의 Validation MSE 범위는 1.223 ~ 1.255 로 **폭이 2.7% 밖에 안 된다**. 어떤 설정도 기준선(아무것도 배우지 않은 상태 ≈ 1.25)에서 크게 벗어나지 못했다.

**어떤 파라미터가 가장 큰 영향을 줬나** (Validation MSE 와의 Spearman 순위 상관, 음수 = 클수록 Validation MSE 가 낮음)

| 파라미터 | ρ | 해석 |
|---|---|---|
| hidden | −0.42 | 클수록 약간 좋음 |
| lags | −0.40 | 길수록 약간 좋음 (단, lags 10 에도 상위 설정이 있음) |
| weight decay | −0.33 | 정규화가 셀수록 약간 좋음. 진단 리포트의 "과적합 구간" 관찰과 같은 방향 |
| lr | −0.22 | 약함 |
| cell (GRU=1) | −0.20 | 약함. 중앙값 GRU 1.241 vs LSTM 1.243 |
| dropout | −0.17 | 약함 |
| batch | +0.03 | 영향 없음 |

36개 표본의 순위 상관이라 ±0.33 정도가 대략적인 유의 경계다. 확실히 말할 수 있는 건 "batch 는 상관없다"와 "용량·입력 길이·정규화가 그나마 움직인다" 정도다.

## 2. Attention 메커니즘

- 구조: LSTM 의 모든 시점 은닉 상태 h_t 에 가법 attention 을 건다.
  - 점수 = vᵀ tanh(W h_t), 가중치 α_t = softmax(점수), 문맥 벡터 = Σ α_t h_t
  - [문맥 벡터, 마지막 h_T] 를 이어 붙여 출력층에 넣는다.
- 입력 길이 lags 20 과 60 두 가지에서 같은 lags 의 일반 LSTM 과 5시드로 비교했다.
- `figures/bonus_attention.png`: Test 구간 평균 attention 가중치가 **거의 균등(1/T)** 하다. lags 20 에서는 양 끝이 0.052, 가운데가 0.049 로 아주 약간 U자를 그린다. lags 60 에서는 사실상 평평하다.
- 해석: 일간 변화량의 과거 패턴에 "특별히 중요한 시점"이 없다는 뜻이다. 모델이 고를 정보가 없으니 attention 도 고르지 않는다. 긴 시퀀스에서 중요한 정보를 고르는 효과는 **이 데이터에서는 확인되지 않았다**.

## 3. 최종 비교 (동일 Test 구간 252일, 5시드 평균 예측)

| 모델 | MAE | RMSE | MAPE % | 시드별 MAE 평균 ± 표준편차 | Naive 를 이긴 시드 | Naive 대비 개선율 |
|---|---|---|---|---|---|---|
| Naive y(t)=y(t−1) | 3.2014 | 4.5079 | 1.117 | — | — | — |
| LSTM-delta 기본 (lags 20) | 3.1885 | 4.4981 | 1.113 | 3.1959 ± 0.0120 | 3/5 | +0.40% |
| **Random Search 최종 설정** | 3.1960 | 4.4964 | 1.117 | 3.2007 ± 0.0108 | 3/5 | +0.17% |
| LSTM+Attention (lags 20) | 3.1947 | 4.5002 | 1.115 | 3.2043 ± 0.0180 | 3/5 | +0.21% |
| LSTM-delta (lags 60) | 3.1880 | 4.4993 | 1.113 | 3.1919 ± 0.0047 | 5/5 | +0.42% |
| LSTM+Attention (lags 60) | 3.1909 | 4.5014 | 1.114 | 3.1945 ± 0.0104 | 4/5 | +0.33% |

## 4. 배운 점 (정직한 결론)

1. **Validation 에서의 개선이 Test 로 옮겨가지 않았다.** 탐색 최적 설정은 5시드 평균 Validation MSE 를 기본 설정 1.2387 → 1.2261 로 1.0% 낮췄다. 하지만 Test MAE 는 오히려 기본 설정보다 0.0075 나빴다 (3.1885 → 3.1960).
   - 원인 1: 신호가 약한 데이터에서 36번 고르면, 그중 Validation 잡음에 우연히 맞은 설정이 뽑힌다. Validation 셋에 대한 과적합이다.
   - 원인 2: Validation 기간과 Test 기간의 변동성이 다르다. 일간 변화량 표준편차가 Validation 3.55, Test 4.50 이다.
   - 교훈: 탐색 횟수가 많아질수록 선택 기준이 되는 Validation 셋의 크기나 시드 수도 늘려야 한다. 이번 결과를 "튜닝이 효과 없다"로 일반화하지 않는다.
2. **Attention 은 고를 신호가 없으면 균등해진다.** 구조를 복잡하게 해도 Test 성능은 같거나 약간 나빴다. 진단 리포트의 "delta 표현은 정보 부족(High Bias) 쪽" 결론과 맞는 결과다. 다음 개선은 모델 구조가 아니라 **입력 정보**에서 찾아야 한다 (거래량, 지수·환율 같은 외부 변수, 여러 종목).
3. **5시드 평균은 모든 모델이 Naive 와 0.5% 이내로 같다.** 이 수준의 차이로는 모델 우열을 주장하지 않는다.

## 5. 재현 메모
- 기본 LSTM-delta 를 이 환경(torch 2.x CPU, Python 3.13)에서 다시 돌린 Test MAE 3.1885 는 본 과제 표(`baselines.csv`)의 3.188 과 같다.
- 다만 시드별로 Naive 를 이긴 수는 3/5 로, 이전 기록 4/5 와 다르다. 시드별 차이가 0.01 수준이라 라이브러리 버전에 따라 순위가 바뀐다.
