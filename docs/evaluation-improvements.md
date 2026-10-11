# A6-2 평가 항목에 맞춘 산출물 개선

작성일: 2026-10-11

기존 제출물과 evalmap을 대조한 차이를 코드·산출물·재실행 근거로 보완했다. 성능이 낮은 대조군도 보고하고, 과제 조건의 수학적 충돌이나 실기기 미검증을 성공으로 바꾸지 않는다.

## 검증

`python -m pytest -q` — 15 passed in 3.48s

실행 수치는 아래 재현 명령과 리포트에서 확인한다.

## Q2-03 — 보완 완료

**문항 Q2-03**: 베이스라인 모델 코드를 별도 모듈로 분리한 이유와 구조를 설명할 수 있는가?

**수정 후 답변**: naive/sma/ema/linear_time/linear_lag를 ts_baselines.py로 분리하고 ts_models.py 재노출로 기존 import 계약을 유지한다. 미래 target 변경이 이전 시점 예측에 영향을 주지 않는 인과성 회귀 테스트를 통과했다.

**근거**: [src/ts_baselines.py](../src/ts_baselines.py) · [src/ts_models.py](../src/ts_models.py) · [tests/test_evaluation_improvements.py](../tests/test_evaluation_improvements.py)

## Q3-02, Q4-02 — Scratch 대조 추가

**문항 Q3-02**: 직접 학습(Scratch) 대비 전이 학습(Transfer)이 Few-shot 환경에서 유리한 이유를 설명할 수 있는가?

**문항 Q4-02**: 직접 모델을 바닥부터 학습시키는 것(Scratch) 대비 전이 학습(Transfer)이 가졌던 가장 큰 이점은 무엇이었나요?

**수정 후 답변**: 동일 CIFAR 분할·3시드·클래스당40장·64px·최대8epoch·학습률 .001에서 Scratch와 FT를 실제 비교했다. 검증 손실 최소 체크포인트를 복원하고 test는 모델 선택에 사용하지 않는다. 새 결과는 112px 기존 LP/FT와 직접 혼합하지 않는다. 3시드 평균 정확도 Scratch 55.08%±2.89% / FT 69.96%±2.32%로, 이 제한된 조건에서 FT가 14.88%p 높았다. 표준편차는 시드 간 산포이며 신뢰구간이 아니다.

**근거**: [scripts/evaluate_transfer_controls.py](../scripts/evaluate_transfer_controls.py) · [reports/transfer-controls.json](../reports/transfer-controls.json) · [reports/cifar-mirror-provenance.json](../reports/cifar-mirror-provenance.json)

## Q3-01, Q4-01 — 조치 구현·대조 완료

**문항 Q3-01**: Train Loss는 낮은데 Val Loss가 높은 상황(High Variance)에서 어떤 해결책을 적용했고, 왜 그 방법을 선택했는지 설명할 수 있는가?

**문항 Q4-01**: 오차 분석을 통해 발견한 가장 치명적인 실패 패턴은 무엇이었으며, 이를 해결하기 위해 어떤 조치를 취했나요?

**수정 후 답변**: 검증 손실 기준 early stopping/최저 checkpoint 복원을 기본 FT에 반영하고, weight_decay .005+BN 동결을 별도 FT_regularized 대조로 실행했다. 강화 정규화가 실제로 더 좋은지는 결과로 판정하며 정규화 대조의 평균 정확도 42.67%±3.57%로 표준 FT보다 낮아 이 후보를 기본 설정으로 채택하지 않는다. 원인 태그만으로 데이터 문제/구조 문제를 확정하지 않는다.

**근거**: [src/transfer.py](../src/transfer.py) · [scripts/evaluate_transfer_controls.py](../scripts/evaluate_transfer_controls.py) · [reports/transfer-controls.json](../reports/transfer-controls.json) · [tests/test_evaluation_improvements.py](../tests/test_evaluation_improvements.py)

## Q4-01, Q4-06 — 수치 정정 완료

**문항 Q4-01**: 오차 분석을 통해 발견한 가장 치명적인 실패 패턴은 무엇이었으며, 이를 해결하기 위해 어떤 조치를 취했나요?

**문항 Q4-06**: 모델의 성능 저하 원인이 '모델 구조 문제'인지 '데이터 품질 문제'인지를 분리하여 진단하는 방법을 설명할 수 있는가? (예: 오차 분석 태그 분포와 학습 곡선을 교차 분석하는 방법)

**수정 후 답변**: error_actions.md와 diagnosis.md 본문을 실제 cat→dog38+dog→cat57=95건(70.9%)으로 정정했다. 정답 고양이·개 그룹의 전체 오류106건(79.1%)과 상호 혼동을 별도 지표로 표기한다.

**근거**: [reports/error_actions.md](../reports/error_actions.md) · [reports/diagnosis.md](../reports/diagnosis.md) · [reports/errors.csv](../reports/errors.csv)

## Q1-01, Q4-03 — 해석 범위 유지·대조 보강

**문항 Q1-01**: 전이 학습 모델(Linear Probing, Fine-tuning)이 정상 동작하고 성능 비교 결과가 있는가?

**문항 Q4-03**: 딥러닝 모델이 베이스라인보다 성능이 낮았다면(또는 높았다면), 그 원인을 데이터 특성과 연결해 설명할 수 있는가?

**수정 후 답변**: 기존 LP/FT 평균±표준편차 겹침과 시계열 Naive 대비 작은 개선폭은 그대로 유지한다. 새 Scratch/FT/정규화 대조는 같은 실험 안에서만 비교하고, 부정적 결과도 공개한다. 성능의 큰 실용적 우위를 보장하지 않는다.

**근거**: [reports/fewshot.csv](../reports/fewshot.csv) · [reports/transfer-controls.json](../reports/transfer-controls.json) · [reports/baselines.csv](../reports/baselines.csv)

## 새 대조 실험의 최종 결과

| 모델 | 정확도 평균 | 시드 표준편차 |
|---|---:|---:|
| Scratch | 55.08% | 2.89% |
| FT | 69.96% | 2.32% |
| FT_regularized | 42.67% | 3.57% |

BN 동결+강한 weight decay 후보가 FT보다 낮았다. 이 후보는 기본 설정에 채택하지 않는다. 기본 수정은 검증 loss 기반 최저 체크포인트 복원이다. 테스트 정확도만으로 규칙을 재선택하지 않는다.

재현: `python scripts/prepare_cifar_mirror.py` 이후 `python scripts/evaluate_transfer_controls.py --epochs 8 --image-size 64 --seeds 0 1 2 --shots 40`. 원본 112px LP/FT 실험과 새 64px 대조를 혼합하지 않는다.
