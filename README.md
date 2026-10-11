# A6-2 — 모델 진단·오차분석·누수 (미션 제출물)


<!-- codyssey-links:start -->
## 🔗 Codyssey 연결

| 항목 | 링크 |
|---|---|
| **과제** | **A6-2** — AI가 어디서 자꾸 틀리는지 찾아내서 더 똑똑하게 만들기 · 심화(Advanced) 「AI/SW 심화」 · 딥러닝 엔진·진단 · 80h |
| 미션 원문 (정의서) | [`A6-2/a6-2-description.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A6-2/a6-2-description.md) · [`A6-2-mission.jpg`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A6-2/a6-2-mission.jpg) · [`meta.json`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A6-2/meta.json) |
| 이 과제 연결 카드 | [`A6-2/links.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A6-2/links.md) |
| 전체 연결 대장 | [`LINKS.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/LINKS.md) · 진행 현황 [`PROGRESS.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/PROGRESS.md) · [원문 API URL 41개](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/codyssey-all-urls.md) |
| 과정 허브 | [codyssey-A-studylog-hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub) `missions/A6-2/` · `repos/A6-2/` 서브모듈 |
| 통합 레포 | [codyssey](https://github.com/giyeop-cody/codyssey) → `A6-2/`(제출물) · `A6-2-studylog/`(학습기록) 서브모듈 |
| A→M 연결 | [codyssey-AI-Applied](https://github.com/giyeop-cody/codyssey-AI-Applied) '다음 단계 (M 과정 연결)' |
| 같은 과제의 다른 레포 | <sub>학습기록(스터디)</sub> [giyeop-cody/codyssey-A6-2-studylog](https://github.com/giyeop-cody/codyssey-A6-2-studylog) 🔒 |
| 같은 과목 다른 과제 | [A6-1](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A6-1/links.md) |

> 🔒 = 비공개 레포. 상태·pin 커밋은 연결 카드와 `PROGRESS.md` 에 있다. 이 표는 2026-10-10 기준이며 미션 원문 3종은 원본 데이터라 진행 상태를 쓰지 않는다.
<!-- codyssey-links:end -->

## 한눈에 보기

| 요구 (미션 §2) | 산출물 | 상태 |
|---|---|---|
| 1. 전이학습 + 시계열 RNN 소스 | `src/transfer.py`, `src/ts_*.py`, `scripts/` | 구현 완료 |
| 2. 성능 진단 리포트 | `reports/diagnosis.md` | 작성 (가설 표기) |
| 3. 오차 분석표 ≥30건 | `reports/errors.csv` (134건), `reports/error_actions.md` | 완료, 라벨 의심 태그 미검증 |
| 4. 베이스라인 비교 리포트 | `reports/baselines.csv` | 완료 (딥러닝 우위 미미) |
| 5. 필수 그림 4종 | `figures/` (아래) | 완료 |
| 6. 누수 방지 근거 섹션 | `reports/leakage.md`, `src/leakcheck.py` | 완료 |

필수 그림 4종: `ts_learning_curves.png`·`cnn_learning_curves.png` (Train/Val 손실), `timeseries_pred.png` (예측 vs 실제), `baseline_bar.png` (베이스라인 막대), `error_gallery.png` (오분류 갤러리), 추가로 `fewshot_curve.png`.

## 실행

```bash
pip install -r requirements.txt
python scripts/run_timeseries.py     # 시계열 (yfinance 필요, CPU 약 2분)
python scripts/run_transfer.py       # few-shot (CIFAR-10 + ResNet18 가중치 필요, CPU 약 8분)
python scripts/run_errors.py         # 오차 분석
python scripts/make_gates.py         # 게이트 판정 → reports/gates.json
python -m pytest -q                  # 기본
MISSION_STRICT=1 python -m pytest -q # 제출 직전: skip 도 실패로 본다
```

데이터 준비: `data/cifar-10-batches-py/` (CIFAR-10 공식 아카이브 170,498,071 B 로 검증), `data/resnet18-f37072fd.pth` (torchvision 가중치, 접두어 `f37072fd` 확인). `data/` 는 git 추적 대상이 아니다.

## 결과 요약 (실측, 숫자는 reports/ 에서 복사)

**시계열 (AAPL 일봉 2021-10 ~ 2026-10, 1255 관측, 7/1/2 시간순)**

| 모델 | MAE | RMSE | MAPE % | 개선율 vs Naive |
|---|---|---|---|---|
| Naive (최강 베이스라인) | 3.201 | 4.508 | 1.12 | — |
| EMA(α=0.5) | 3.832 | 5.296 | 1.34 | −19.7% |
| 선형회귀(lag 20) | 3.405 | 4.687 | 1.19 | −6.4% |
| LSTM-delta (5시드 평균) | 3.188 | 4.496 | 1.113 | **+0.41%** |
| GRU-delta (5시드 평균) | 3.193 | 4.498 | 1.114 | +0.27% |
| LSTM-level | 8.364 | 11.975 | 2.71 | −161% |
| GRU-level | 9.315 | 12.692 | 3.04 | −191% |

- 레벨 표현 실패 원인: Test 가격의 87%가 Train 최댓값(257) 초과 → 분포 이동 (`figures/timeseries_pred.png` 점선).
- 델타 표현: 5시드 중 LSTM 4/5, GRU 5/5가 Naive보다 낮음. 표준편차 0.004~0.007 → 일관되지만 **0.01 USD 수준으로 실용적 우위는 아님**. 주가 변화량은 거의 예측 불가능하다는 사실과 맞는 결과로 해석한다.

**Few-shot (CIFAR-10 4클래스 airplane·cat·dog·truck, ResNet18 사전학습, 3시드, Test 800장)**

| k (클래스당) | LP (헤드만) | FT (전체) |
|---|---|---|
| 10 | 0.811 ± 0.024 | 0.775 ± 0.042 |
| 20 | 0.830 ± 0.005 | 0.823 ± 0.008 |
| 40 | 0.839 ± 0.007 | 0.838 ± 0.014 |

- 전 구간 평균±표준편차가 겹쳐 **LP/FT 우열을 주장하지 않는다**. 기존 학습기록 E5(digits, 단일 시드)의 "FT +4.2%p" 는 이번 설정에서 재현되지 않았다.

**오차 분석**: 오분류 134건, 그중 고양이↔개 관련 106건(79%). 어두움·흐림·저대비 태그는 전체 오류율과 차이가 작음 → 데이터 품질 가설은 약함. 자세한 내용은 `reports/error_actions.md`.

## 게이트 (reports/gates.json, 이 레포가 실측으로 판정)

| 게이트 | 통과 조건 | 결과 |
|---|---|---|
| G1 누수 | 정상 PASS + 위반 심으면 실패 | PASS (위반 4종 모두 실패 확인) |
| G2 베이스라인 | ≥2종 + 개선율 정의 | PASS (9종, 개선율 +0.41%) |
| G3 오차분석 | 태그 ≥30건 + 조치 매핑 | PASS (134건, 매핑 4행) |
| G4 전이 | LP vs FT × few-shot 곡선 (k<50) | PASS (3 k × 3 시드) — 우열은 미결 |

게이트 통과 ≠ 모델 우수. 게이트는 **측정과 보고가 빠짐없이 되었는지**를 판정한다.

## 갭 표 (명세 요구 vs 현재)

| 요구 | 현재 | 부족분 | 계획 |
|---|---|---|---|
| 시계열 LSTM/GRU 가 베이스라인을 **유의하게** 이김 | 델타 +0.4%, 실용적 차이 없음 | 모델 개선 여지 또는 데이터 한계 | 특성 추가(거래량·환율), 다종목 검증 |
| Few-shot LP vs FT 비교 결론 | 3시드, 겹침 | 시드·클래스 수 부족 | 시드 5개 이상, 클래스 수 확대 |
| 오차 태그 정확도 | 규칙 기반, 라벨 의심 육안 검증 실패 | 태그 검증 샘플 부족 | 샘플 30장 이상 육안 라벨링 |
| 필수 그림 "오분류 이미지 갤러리" | 생성됨, 제목 텍스트 겹침 | 가독성 | 제목 단순화 |
| 전이학습 이미지 입력 | 32px → 112px 업샘플 (CPU·RAM 제약) | 원해상도 학습 미수행 | 제약 해소 시 재실행 |
| 보너스 (Random Search, Attention) | 미수행 | 전체 | 시간 여유 시 |
| 시계열 입력 Torch 외 모델 | 없음 | — | — |

## 기록

- 학습·트러블슈팅·정정: 스터디로그 `docs/08-execution-plan.md`, `docs/09-troubleshooting.md`
- 기존 실험 E3 의 기울기 버그 정정: `experiments/e3_gradient_check.py` (스터디로그)


## 평가 대조 후 수치 정의 정정

`reports/errors.csv` 기준 고양이→개 38건, 개→고양이 57건으로 상호 혼동은 95/134건(70.9%)이다. 106/134건(79.1%)은 정답이 고양이 또는 개인 모든 오류이며 상호 혼동과 다른 집계다. 조치 제안은 대조 실험을 실행하기 전까지 개선 실측으로 해석하지 않는다.


## 평가 항목 대조 후 개선 (2026-10-11)

구현 보완과 재실행 결과는 [개선 기록](docs/evaluation-improvements.md)에 정리한다. 과제 문항별 답변과 검증 범위를 함께 표시하며, 관측 한계를 성공 수치로 바꾸지 않는다.

## 2026-10-11 원문 재검증

[독립 재검증 기록](docs/independent-reverification.md). 미검증/원문 충돌이 남아 전체 충족 판정과 커밋·푸시는 보류했다.
