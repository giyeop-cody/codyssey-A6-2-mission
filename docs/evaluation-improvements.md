# 개선 기록 — 요구사항 대조 후 고친 것

작성일: 2026-10-11 (2026-12 개정)

미션 요구사항과 제출물을 항목별로 대조하고, 부족한 곳을 **코드와 재실행 결과**로 보완한 기록이다.
성능이 낮은 대조군도 그대로 보고하고, 실측하지 않은 것을 개선으로 쓰지 않는다.

## 검증

```bash
python -m pytest -q          # 현재 수집되는 전체 테스트
```

숫자는 `reports/` 아래 파일과 `docs/` 본문에서 확인한다.

## 1. 시계열 — level 표현 실패를 delta 표현으로 교체

| 항목 | 이전 | 이후 |
|---|---|---|
| 표현 | 가격 레벨 (level) | level + **변화량(delta)** 병행 보고 |
| LSTM MAE | 8.364 (−161%) | **3.188 (+0.41%)** |
| Test 이탈 | Test 가격 87% 가 Train 범위 밖 | delta 는 기준값 y(t−1) 을 더해 복원 |

근거: [`reports/baseline_report.md`](../reports/baseline_report.md), `src/ts_models.py:make_delta_windows`,
`reports/timeseries_predictions.csv`.

## 2. 누수 — "검사만 있는 상태"에서 "위반의 효과까지 측정한 상태"로

- 기존: `src/leakcheck.py` 4종 검사 + 위반 4종이 실패하는지 테스트.
- 추가: 같은 AAPL 데이터에서 누수 4종을 **일부러 심어 MAE 변화를 실측**했다
  (`scripts/run_leakage_demo.py` → `reports/leakage_demo.csv`).
- 발견: 셔플 분할 +6.81%, 중심 이동평균 +38.15% 는 성능을 **좋아 보이게** 하고,
  delta look-ahead 는 MAE 를 0.0004 로 만든다. 반대로 전체-fit 표준화·레벨 look-ahead 는
  성능을 **나빠 보이게** 했다. 누수는 "성능 상승"이 아니라 "숫자의 의미 상실"이라는 결론.

근거: [`reports/leakage.md`](../reports/leakage.md) §2.

## 3. 오차 분석 — 요약 30건 → 전건 134건 정본 + 이미지 파일

| 항목 | 이전 | 이후 |
|---|---|---|
| 오차 분석표 | 134건 CSV + 30건 요약 | 134건 CSV 정본 + **이미지 파일명이 붙은 30건 표** |
| 검토 이미지 | 갤러리 그림 안에만 존재 | `figures/error_review_30/gallery_*.png` 개별 파일 |
| 태그 통계 | 4종 | 5종(클래스 유사성·배경/잡음·데이터 품질·객체 부분 촬영·저해상도) + 태그-오류율 대조 |
| 갤러리 | 신뢰도 순 격자(제목 겹침) | **시각 검토 태그별 그룹** 격자 |
| 신뢰도 | 없음 | ECE 0.085, 과신 8.4%p, `figures/reliability.png` |

근거: [`reports/error_actions.md`](../reports/error_actions.md), `scripts/derive_error_analysis.py`.

## 4. 전이학습 — 통제 대조군 추가

| 설정 | Test 정확도 (3시드) | 해석 |
|---|---:|---|
| Scratch (사전학습 없음) | 55.08% ± 2.89%p | 전이 없이 같은 예산 |
| FT (기본) | **69.96% ± 2.32%p** | +14.88%p |
| FT_regularized (wd 0.005 + BN 동결) | 42.67% ± 3.57%p | 정규화 강화는 **역효과** → 기각 |

- 새 결과는 64px·8 epoch 로, 기존 112px LP/FT 와 **섞지 않는다**.
- Test 는 모델 선택에 쓰지 않는다. Validation 최저 손실 체크포인트만 복원한다.
- 시드마다 예측 파일을 남기도록 고쳤다(`cnn_test_predictions_seed{0,1,2}.csv`).

근거: `reports/transfer-controls.json`, `scripts/evaluate_transfer_controls.py`.

## 5. 숫자·문서 계약을 테스트로 고정

리포트와 README 가 서로 다른 숫자를 말하는 사고를 막기 위해 `tests/test_consistency.py` 를 추가했다.

| 검사 | 대상 |
|---|---|
| README 핵심 표 = `baselines.csv`·`fewshot.csv` | 손으로 적은 숫자 |
| 오차 태그 통계 = `errors-visual-review.csv` 재계산 | 태그 표 |
| 파생 통계 = `cnn_test_predictions.csv` 재계산 | ECE·클래스 정확도 |
| 누수 4종 = 정상 PASS + 위반 4종 FAIL | `leakcheck` |
| 용어는 Train/Validation/Test 만 사용 | 문서 전체 |
| 필수 그림 7종 존재 | `figures/` |

## 6. 데이터 출처를 원본에 가깝게 하나 더 추가

HuggingFace Parquet 미러(`scripts/prepare_cifar_mirror.py`)는 그대로 두고,
공식 아카이브 `cifar-10-python.tar.gz`(md5 `c58f30108f718f92721af3b95e74349a`)를 받아 변환하는
`scripts/fetch_cifar_official.py` 를 추가했다. 두 경로 모두 `src/transfer.py` 가 같은 디렉터리를 읽는다.

## 남은 차이 (숨기지 않는다)

| 요구 | 현재 | 남은 일 |
|---|---|---|
| 딥러닝이 베이스라인을 유의하게 개선 | +0.41%, 95% 구간이 0을 포함 | 외생 입력·walk-forward·다종목 |
| LP vs FT 결론 | 3시드. 평균±표준편차 겹침 | 시드 5개 이상, 클래스 확대 |
| 라벨 오류 규명 | 30건 판독, 확정 0건 | 원본 해상도 재검토 |
| 보너스(Random Search·Attention) | 미수행 | 시간 확보 시 |
| 이미지 해상도 | 32→112 업샘플 | 원본 해상도 학습 |
