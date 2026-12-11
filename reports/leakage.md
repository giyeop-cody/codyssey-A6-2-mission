# 데이터 누수 방지 근거 (필수 산출물 ⑥)

> 미션 §4의 4개 체크 항목을 이 레포에서 **어떻게 지켰는지**, 그리고 **일부러 어겼을 때 성능이 어떻게
> 왜곡되는지**(실측)를 함께 적는다. 검사 코드 `src/leakcheck.py`, 테스트 `tests/test_leakcheck.py`,
> 실험 `scripts/run_leakage_demo.py`.

## 1. 체크리스트 대응표 (미션 §4)

| No | 체크 항목 | 이 레포에서 지킨 방법 | 코드/테스트 근거 | 위반 시 |
|---:|---|---|---|---|
| 1 | 시간순 분할 | 인덱스 순서로 앞에서부터 7/1/2 로 자른다. `shuffle` 인수 자체가 없다 | `src/ts_data.py:split_indices` → (0,878)(878,1003)(1003,1255); `leakcheck.check_split_order` | `[1]` AssertionError |
| 2 | 전처리 fit 구간 | 표준화 평균·표준편차를 **Train 구간에서만** 계산. 이미지도 ImageNet 고정 통계(외부 사전학습 값)만 사용 | `scripts/run_timeseries.py:run_variant` 의 `fit_vals = y[tr0:tr1]`; `leakcheck.check_scaler_fit_range` | `[2]` AssertionError |
| 3 | 윈도우 생성 | target 시점 i 의 입력은 `y[i−lags : i]` (i 미포함). delta 는 `D[i−lags : i]` | `src/ts_data.py:make_windows`, `src/ts_models.py:make_delta_windows`; `leakcheck.check_windows_no_lookahead` | `[3]` AssertionError |
| 4 | 피처 생성 시점 | 지연값·이동평균은 `shift(1)` 뒤 과거만 사용. 중심 이동평균·미래값 평균은 금지 | `leakcheck.is_causal`(미래 구간을 바꿔도 과거 피처가 같은지 검사) | `[4]` AssertionError |

**검사는 "정상 설정은 통과" + "위반 4종은 반드시 실패"** 를 함께 확인한다. 통과만 확인하면 검사기가
아무것도 안 해도 초록이 된다. `tests/test_leakcheck.py` 5건이 이 역할을 한다.
`reports/timeseries_summary.json` 의 `leakcheck` 4항목이 모두 `true` 인 것도 매 실행에서 기록한다.

## 2. 일부러 위반했을 때 성능이 얼마나 왜곡되는가 (실측)

같은 AAPL 데이터, 같은 Test 252일, 같은 모델(표준화 + ridge lag 20, λ=1.0)에서 누수만 바꿨다.
`scripts/run_leakage_demo.py` → `reports/leakage_demo.csv`.

| 시나리오 | 위반 항목 | MAE (USD) | 정상 대비 변화율 |
|---|---|---:|---:|
| **정상** (시간순 분할·Train 통계·과거 윈도우) | – | **3.4489** | 기준 |
| 셔플 분할 (미래가 Train 에 섞임) | 체크 1 | 3.2142 | **+6.81%** (겉보기 개선) |
| 전체 구간 fit 표준화 (Test 통계 유입) | 체크 2 | 3.4744 | −0.74% (악화) |
| look-ahead 윈도우 (레벨, 정답 당일 입력) | 체크 3 | 4.2429 | −23.02% (악화) |
| **delta + look-ahead (정답 Δ 포함)** | 체크 3 | **0.00039** | **+99.99%** (즉시 드러남) |
| delta 정상(참고) | – | 3.3456 | +3.0% |
| 중심 이동평균 피처 (미래 값 평균) | 체크 4 | 2.1333 | **+38.15%** (겉보기 개선) |

변화율 = (정상 MAE − 시나리오 MAE) / 정상 MAE × 100. 양수면 누수 시나리오가 **더 좋아 보인다**는 뜻.

### 읽는 법 — "누수 = 성능 상승"이라는 단순한 이야기는 틀렸다

- 셔플 분할과 중심 이동평균은 성능을 **좋아 보이게** 만든다(+6.8%, +38.2%). 보고된 숫자를 믿으면 안 되는
  대표 사례다.
- 전체 구간 표준화와 레벨 look-ahead 는 오히려 **나빠 보였다**(−0.7%, −23.0%). 누수의 위험은 "성능이
  좋아 보인다" 하나가 아니라 **"보고하는 숫자 자체가 무엇을 재는지 알 수 없게 된다"** 는 것이다.
- delta 표현에 look-ahead 를 심으면 MAE 가 0.0004 까지 떨어진다. 정답 차분이 입력에 그대로 있으므로
  당연한 결과이고, 이렇게 **비현실적으로 좋은 숫자**가 누수를 의심하는 가장 확실한 신호다.
- 검사기(`src/leakcheck.py`)는 위 4종 위반을 **모두 탐지**했다(`leakage_demo.json` 의
  `detected_by_leakcheck` 가 4개 모두 `true`).

## 3. 이미지(few-shot) 쪽의 누수 방지

- CIFAR 공식 train 안에서 few-shot 표본과 Validation 을 **겹치지 않게** 자른다
  (`src/transfer.py:splits`: 표본 `pool[:40]`, Validation `pool[40:90]`).
- k=10 ⊂ k=20 ⊂ k=40 으로 같은 풀에서 앞부분만 쓴다 → k 비교가 **같은 표본의 부분집합**에서 이루어진다.
- 공식 test 800장은 학습·모델 선택에 쓰지 않는다. Test 예측은 Validation 최저 체크포인트를 복원한 뒤 1회만 한다.
- 이미지 정규화는 ImageNet 평균·표준편차(외부 고정값)를 쓴다. CIFAR Test 분포로 통계를 추정하지 않는다.

## 4. 이 레포가 스스로 정한 추가 규칙

1. **리포트의 숫자는 산출물 파일에서 복사한다.** 손으로 옮겨 적은 숫자는 `tests/test_consistency.py` 가
   CSV 와 대조한다(README 표·오차 태그 통계·파생 통계).
2. **하이퍼파라미터는 Test 를 보지 않고 고정**했다. Validation 으로 조기 종료만 한다. Test 로 설정을 고르면
   새 Validation 구간을 분리해야 한다는 원칙을 지킨다.
3. **시각 검토 태그는 갱신하지 않는다.** 태그를 Test 정확도를 보고 고치면 라벨링 자체가 누수가 된다.
   태그를 바꿀 때는 판단 근거를 남기고, 변경 이력이 생기면 `error_actions.md` 에 적는다.

## 5. 한계

- 검사 4항목은 이 파이프라인의 경로를 덮는다. 다른 누수 경로(예: Test 를 보고 하이퍼파라미터 선택)는
  사람이 규칙으로 지켰고 자동 검사는 없다.
- 실험 §2 는 단순 모델(ridge)로 누수 효과를 보여준다. LSTM 에 같은 누수를 심었을 때의 크기는 재지 않았다.
- Test 구간이 252일 하나뿐이다. 분할 지점을 바꿨을 때 결론이 유지되는지(walk-forward)는 후속 과제다.
