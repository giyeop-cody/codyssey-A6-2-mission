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

## 한눈에 보기 (미션 원문 2026-12-08 갱신본 기준)

| 요구 (미션 §2) | 산출물 | 상태 |
|---|---|---|
| 1. 전이학습 + 시계열 RNN 소스 | `src/transfer.py`, `src/ts_*.py`, `scripts/` | 구현 완료 |
| 2. 성능 진단 리포트 | [`reports/diagnosis.md`](reports/diagnosis.md) | 완료. 2026-12-08 곡선 수치로 다시 판정 |
| 3. 오차 분석표 ≥30건 | [`reports/error_actions.md`](reports/error_actions.md), `reports/errors.csv` (134건, §4-5 카테고리 자동 후보) | 자동 후보 완료 · **사람 검토 대기** (`reports/human-review/`, 아래) |
| 4. 베이스라인 비교 리포트 | `reports/baselines.csv` (아래 표) | 완료 (딥러닝 우위 미미) |
| 5. 필수 시각화 4종 | `figures/` (아래) | 완료. §8 가이드 반영 |
| 6. 누수 방지 근거 섹션 | [`reports/leakage.md`](reports/leakage.md), `src/leakcheck.py` | 완료. 체크 4(피처 생성 시점) 근거 보강 |
| 보너스 (§5) | [`reports/bonus.md`](reports/bonus.md) | 완료: Random Search Coarse→Fine 36회 + LSTM Attention |

**제약 사항 (§7) 대응**

| 제약 | 대응 |
|---|---|
| Python 3.10 이상, PyTorch/TensorFlow | Python 3.12·3.13, PyTorch (`requirements.txt`) |
| 오차 분석은 사람이 직접 확인 | `reports/human-review/` 에 검토표와 확대 이미지 134장을 준비. 학습자 검토 30건 이상 → `apply_human_review.py` → 게이트 G5. **AI 관찰 기록(`errors-visual-review.csv`)은 최종 태그로 쓰지 않음** |
| Data Leakage 방지 | 누수 4종 자동 검사 (일부러 위반을 심으면 실패해야 통과) + `leakage.md` |
| 베이스라인을 먼저 구현·측정 | `run_timeseries.py` 순서: 누수 검사 → 베이스라인 9종 → LSTM/GRU |
| Train/Validation/Test 용어 통일 | 보고서·그림·CSV 열 이름(`validation_mse`, `validation_loss`)을 Validation 으로 통일. 평가 문항 인용문만 원문 표기 유지 |

**필수 시각화 4종 (§8 가이드)** — 모두 저장된 실측 CSV 에서 `scripts/make_figures.py` 로 그린다

| 가이드 | 파일 |
|---|---|
| 1. Train/Validation Loss 곡선 (X=Epoch, Y=Loss, 오버레이) | `figures/ts_learning_curves.png` (시계열 4모델×5시드), `figures/cnn_learning_curves.png` (LP·FT×3시드). Validation 최저 시점 표시 |
| 2. 예측 vs 실제 (X=시간, 실제=파란선, 예측=빨간선) | `figures/timeseries_pred.png` (LSTM/GRU × delta/level 4칸) |
| 3. 베이스라인 비교 막대그래프 (X=모델명, Y=MAE/RMSE) | `figures/baseline_bar.png` |
| 4. 오분류 이미지 갤러리 (태그별 그룹) | `figures/error_gallery.png` (사람 검토 반영 후 사람 태그 기준으로 다시 그림) |

보조: `figures/fewshot_curve.png`, `figures/bonus_random_search.png`, `figures/bonus_attention.png`

## 실행

```bash
pip install -r requirements.txt
python scripts/run_timeseries.py       # 시계열 (고정 AAPL 스냅샷 fixtures/ 사용, CPU 약 2분)
python scripts/run_transfer.py         # few-shot (CIFAR-10 + ResNet18 가중치 필요, CPU 약 8분)
python scripts/run_errors.py           # 오차 분석 자동 후보 태그 + 갤러리
python scripts/prepare_human_review.py # 사람 검토표·확대 이미지 (이미 적은 값은 보존)
python scripts/apply_human_review.py   # 사람 검토 30건 이상 → 확정 오차 분석표·통계·갤러리
python scripts/run_bonus.py            # 보너스 (CPU 약 7분)
python scripts/make_figures.py         # 그림만 다시 그리기 (재학습 없음)
python scripts/make_gates.py           # 게이트 판정 → reports/gates.json
python -m pytest -q                    # 기본 (G5 는 사람 검토 전이면 skip)
MISSION_STRICT=1 python -m pytest -q   # 제출 직전: skip 도 실패로 본다
```

데이터 준비: `python scripts/fetch_verification_inputs.py` 후 `python scripts/prepare_cifar_mirror.py`. CIFAR-10 parquet 와 ResNet18 가중치를 내려받고 SHA-256 을 확인한 뒤 `data/cifar-10-batches-py/` 를 만든다. `data/` 는 git 추적 대상이 아니다.

## 결과 요약 (실측, 숫자는 reports/ 에서 복사)

**시계열 (AAPL 일봉 2021-10 ~ 2026-10, 1255 관측, Train/Validation/Test = 7/1/2 시간순)**

| 모델 | MAE | RMSE | MAPE % | 개선율 vs Naive |
|---|---|---|---|---|
| Naive (최강 베이스라인) | 3.201 | 4.508 | 1.12 | — |
| EMA(α=0.5) | 3.832 | 5.296 | 1.34 | −19.7% |
| 선형회귀(lag 20) | 3.405 | 4.687 | 1.19 | −6.4% |
| LSTM-delta (5시드 평균) | 3.188 | 4.496 | 1.113 | **+0.41%** |
| GRU-delta (5시드 평균) | 3.193 | 4.498 | 1.114 | +0.27% |
| LSTM-level | 8.364 | 11.975 | 2.71 | −161% |
| GRU-level | 9.315 | 12.692 | 3.04 | −191% |

- **level 표현 실패 원인**: Test 가격의 87%가 Train 최댓값(257)보다 높다. 분포 이동이다.
- **delta 표현**: 5시드 중 LSTM 4/5, GRU 5/5 가 Naive 보다 낮다. 차이는 0.01 USD 수준이라 **실용적 우위는 주장하지 않는다**.
- **곡선 진단** (`diagnosis.md`): delta 는 초반 Validation 개선 0.7% 로 정보 부족(High Bias) 쪽이다. 그 뒤 Train↓·Validation↑ 로 과적합이 시작되고, early stopping 이 Validation 최저 시점에서 멈춘다.

**Few-shot (CIFAR-10 4클래스 airplane·cat·dog·truck, ResNet18 사전학습, 3시드, Test 800장)**

| k (클래스당) | LP (헤드만) | FT (전체) |
|---|---|---|
| 10 | 0.811 ± 0.024 | 0.775 ± 0.042 |
| 20 | 0.830 ± 0.005 | 0.823 ± 0.008 |
| 40 | 0.839 ± 0.007 | 0.838 ± 0.014 |

- 전 구간에서 평균±표준편차가 겹쳐 **LP/FT 우열을 주장하지 않는다**.
- 곡선 진단: FT 는 3 에폭 이후 Train 0.16→0.05, Validation 0.35→0.46 으로 **High Variance** 다. 이 표는 마지막 에폭 가중치 결과다.
- 해결책 실측 (64px 대조): Validation 최저 시점 복원 FT 69.96%, Scratch 55.08%, 강한 정규화 42.67% (`transfer-controls.json`).

**오차 분석**: 오분류 134건 중 고양이↔개 상호 혼동이 95건(70.9%)이다. 어두움·흐림·저대비 이미지의 오류율은 전체 오류율과 차이가 작아 데이터 품질 가설은 약하다. 확정 태그는 사람 검토 후에 정한다.

**보너스**: Random Search 최적 설정은 Validation MSE 를 1.0% 낮췄지만 Test MAE 는 기본 설정보다 나빴다 (3.196 vs 3.189). Attention 가중치는 거의 균등했다. 결론은 모델 구조보다 입력 정보가 병목이라는 것이다 (`reports/bonus.md`).

## 게이트 (reports/gates.json, 이 레포가 실측으로 판정)

| 게이트 | 통과 조건 | 결과 |
|---|---|---|
| G1 누수 | 정상 PASS + 위반을 심으면 실패 | PASS (위반 4종 모두 실패 확인) |
| G2 베이스라인 | ≥2종 + 개선율 정의 | PASS (9종, 개선율 +0.41%) |
| G3 오차분석 | 오분류 ≥30건 + §4-5 카테고리 + 조치 매핑 | PASS (134건, 매핑 5행) |
| G4 전이 | LP vs FT × few-shot 곡선 (k<50) | PASS (3 k × 3 시드). 우열은 미결 |
| G5 사람 검토 | 학습자가 직접 본 오분류 ≥30건 (§7) | **대기**: 학습자 작업 필요 |
| BONUS | Random Search + Attention 수행·분석 | PASS |

게이트 통과 ≠ 모델 우수. 게이트는 **측정과 보고가 빠짐없이 되었는지**를 판정한다.

## 갭 표 (명세 요구 vs 현재)

| 요구 | 현재 | 남은 일 |
|---|---|---|
| 오차 분석 사람 직접 확인 (§7) | 검토표·이미지 준비 완료 | **학습자가 30건 이상 채우고 `apply_human_review.py` 실행** |
| LSTM/GRU 가 베이스라인을 의미 있게 이김 | delta +0.4%, 튜닝·Attention 으로도 개선 없음 | 외부 변수(거래량·지수·환율), 여러 종목 |
| LP vs FT 결론 | 3시드, 겹침 | 시드 5개 이상, 클래스 수 확대 |
| 오차 분석 대상 모델 | 과적합 구간의 마지막 에폭 가중치 | 최저 시점 복원 모델로 오차 분석 재실행 |
| 전이학습 입력 해상도 | 32px → 112px 업샘플 (CPU·RAM 제약) | 원해상도 데이터셋으로 재실행 |

## 기록

- 2026-12-08 미션 갱신 대응: 스터디로그 `docs/16-mission-update-2026-12-08.md`
- 평가 항목 대조와 개선: [docs/evaluation-improvements.md](docs/evaluation-improvements.md), [docs/independent-reverification.md](docs/independent-reverification.md)
- 검증 자료 출처와 재현: [docs/reproduce-verification.md](docs/reproduce-verification.md)
- 학습·트러블슈팅·정정: 스터디로그 `docs/08-execution-plan.md`, `docs/09-troubleshooting.md`
