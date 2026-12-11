# 재현 가이드 — 데이터 출처·해시·실행 순서

이 문서는 **이 레포(A6-2) 안에서 실제로 쓰는 자료**만 다룬다. 실행 순서와 소요 시간, 그리고 산출물이
어디에 남는지를 적는다. 모든 경로는 레포 루트(`codyssey-A6-2-mission/`) 기준이다.

## 1. 환경

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt          # Python 3.10 이상
```

- OS/CPU/라이브러리 버전에 따라 **부동소수점 연산 순서가 달라져 마지막 자리 수**가 달라질 수 있다.
  숫자 비교는 표에 적힌 소수 자릿수(시계열 3자리, 정확도 3자리)에서 비교한다.
- 그림(figure)은 폰트와 렌더러에 따라 파일 바이트가 달라진다. 숫자는 CSV/JSON 으로만 비교한다.

## 2. 데이터 출처와 해시

`python scripts/fetch_verification_inputs.py` 는 아래 3개 파일을 내려받고 SHA-256 을 검사한다.
`--check` 는 네트워크 없이 존재·해시만 확인한다. 정의는 `reports/verification-inputs.json` 에 있다.

| 파일 | 출처 | SHA-256 (앞 16자리) | 크기 |
|---|---|---|---|
| `data/cifar-train.parquet` | HuggingFace `uoft-cs/cifar10` rev `0b27149…` | `8428b53a88a11ac3` | 119,705,255 B |
| `data/cifar-test.parquet` | 동일 | `841389e6f2d64f28` | 23,940,850 B |
| `data/resnet18-f37072fd.pth` | `download.pytorch.org` | `f37072fd47e89c5e` | 46,830,571 B |

Parquet → CIFAR 배치 변환은 `python scripts/prepare_cifar_mirror.py` 이다.
공식 아카이브를 쓰려면 `python scripts/fetch_cifar_official.py` — `cifar-10-python.tar.gz` 의
md5 `c58f30108f718f92721af3b95e74349a` 를 검사하고 같은 디렉터리를 만든다.
**두 경로 모두 결과물은 `data/cifar-10-batches-py/` 이고, 학습 코드는 이 디렉터리만 읽는다.**

| 자료 | 출처 | 사용 범위 | 재현 |
|---|---|---|---|
| AAPL 일봉 | yfinance, `auto_adjust=True` | 2021-10-11 ~ 2026-10-09, 1255행. Train 878 / Validation 125 / Test 252 | `fixtures/aapl_daily.csv` 고정 스냅샷을 기본 사용(SHA-256 `65617e7a9800a8e7…`). `python scripts/run_timeseries.py` |
| CIFAR-10 | 위 미러 또는 공식 아카이브 | airplane·cat·dog·truck 4클래스, 32×32 원본 | `python scripts/run_transfer.py` |
| ResNet18 | torchvision `resnet18-f37072fd` | ImageNet 사전학습 백본 | 자동 확인 후 로드 |

- 실시간 yfinance 값은 조정주가로 인해 나중에 바뀔 수 있다. 기본 경로는 **fixture 스냅샷**을 쓰고,
  새로 받으려면 `ts_data.fetch(force=True)` 를 직접 호출한다.
- 대용량 원본은 Git 에 넣지 않는다(`.gitignore` 의 `data/`). 공개 데이터의 이용 조건은 원 출처를 따른다.

## 3. 실행 순서와 소요 시간 (CPU 2코어 기준)

| 순서 | 명령 | 시간 | 산출 |
|---:|---|---|---|
| 1 | `python scripts/run_timeseries.py` | 약 3~5분 | `reports/baselines.csv`, `rnn_seeds.csv`, `ts_curves.csv`, `timeseries_predictions.csv`, `timeseries_summary.json`, `timeseries_significance.csv` |
| 2 | `python scripts/run_leakage_demo.py` | 수 초 | `reports/leakage_demo.csv`·`.json` |
| 3 | `python scripts/run_transfer.py` | 수십 분 | `reports/fewshot.csv`, `fewshot_curves.csv`, `cnn_test_predictions*.csv` |
| 4 | `python scripts/run_errors.py` | 1분 | `reports/errors.csv`, `error_tag_stats.csv`, `figures/error_gallery.png` |
| 5 | `python scripts/evaluate_transfer_controls.py --epochs 8 --image-size 64 --seeds 0 1 2 --shots 40` | 수십 분 | `reports/transfer-controls.json` |
| 6 | `python scripts/derive_error_analysis.py` | 수 초 | `error_derived.json`, `reliability_bins.csv`, `class_metrics.csv`, `figures/reliability.png` |
| 7 | `python scripts/make_gates.py` | 1분 | `reports/gates.json` |
| 8 | `python scripts/build_deck.py` · `build_pptx.py` | 수 초 | `index.html`, `presentation/A6-2-발표자료.pptx` |

**그림만 다시 그리기** (학습 불필요, 저장된 CSV 로만):

```bash
python scripts/plot_timeseries.py     # ts_learning_curves / timeseries_pred / baseline_bar
python scripts/plot_transfer.py       # fewshot_curve / cnn_learning_curves
python scripts/plot_error_gallery.py  # error_gallery (태그별 그룹) + figures/error_review_30/
```

**검증**:

```bash
python -m pytest -q                    # 34 passed · 1 skipped (torch 미설치 시)
MISSION_STRICT=1 python -m pytest -q   # 제출 직전: skip 을 실패로 본다 (torch 필요)
python scripts/build_deck.py           # index.html 발표 자료 재생성
python scripts/build_pptx.py           # presentation/A6-2-발표자료.pptx 재생성
```

## 4. 이 레포가 산출물로 남기는 것

| 파일 | 역할 |
|---|---|
| `reports/gates.json` | G1~G4 판정 (측정값 포함, `scripts/make_gates.py` 가 계산) |
| `reports/errors.csv` · `errors-visual-review.csv` | 오차 분석 정본(134건) + 시각 검토 30건 |
| `reports/leakage_demo.csv` | 누수 4종을 심었을 때의 MAE 변화 (실측) |
| `reports/timeseries_significance.csv` | 개선율의 부트스트랩 95% 구간 |
| `tests/test_consistency.py` | 문서 숫자 ↔ CSV 계약, 작성 이력·용어 검사 |

## 5. 판정 범위

- 테스트가 통과한다는 것은 **산출물이 서로 모순되지 않는다**는 뜻이지, 모델이 업계 최고 수준이라는 뜻이 아니다.
- CNN 학습은 CPU 에서 수십 분 걸린다. 이 레포에 들어 있는 `reports/cnn_test_predictions.csv` 는
  그 실행의 결과이고, 재실행하면 시드·연산 순서에 따라 마지막 소수 자리가 달라질 수 있다.
