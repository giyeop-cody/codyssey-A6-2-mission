# 오차 분석표 · 태그 · 조치 매핑 (필수 산출물 ③)

- 대상 모델: FT (전체 미세 조정), ResNet18 사전학습, k=40, seed 0
- Test: CIFAR-10 4클래스(airplane·cat·dog·truck) 각 200장 = **800장**
- 오분류: **134건** (정확도 83.25%)
- 표(정본): [`errors.csv`](errors.csv) — 134건 전부, 파일(이미지) 식별자·정답·예측·신뢰도·태그 포함
- 시각 검토 30건: [`errors-visual-review.csv`](errors-visual-review.csv) · 이미지 원본(32×32 확대):
  [`figures/error_review_30/`](../figures/error_review_30/) · 이미지 ID 포함 JSON: `errors-visual-review.json`
- 파생 통계: [`error_derived.json`](error_derived.json), [`error_tag_stats.csv`](error_tag_stats.csv),
  [`class_metrics.csv`](class_metrics.csv), [`visual_tag_stats.csv`](visual_tag_stats.csv),
  [`visual_tag_vs_error.csv`](visual_tag_vs_error.csv)
- 갤러리: [`figures/error_gallery.png`](../figures/error_gallery.png) (태그별 그룹)

---

## 1. 오차 분석표 (요약 — 전건은 CSV)

| 번호 | 이미지 파일 | 실제 → 예측 | 신뢰도 | 실패 원인 태그 (자동) | 시각 검토 태그 | 관찰 |
|---:|---|---|---:|---|---|---|
| 1 | [gallery_218.png](../figures/error_review_30/gallery_218.png) | dog → cat | 1.00 | 고양이·개(유사클래스), 확신하고 틀림 | 클래스 유사성 | 갈색·검은 털, 뾰족한 귀, 정면 얼굴 |
| 2 | [gallery_264.png](../figures/error_review_30/gallery_264.png) | dog → cat | 1.00 | 고양이·개, 확신하고 틀림 | 배경/잡음; 데이터 품질 | 검은 개와 아스팔트가 한 덩어리 |
| 3 | [gallery_3581.png](../figures/error_review_30/gallery_3581.png) | cat → dog | 1.00 | 고양이·개, 확신하고 틀림 | 클래스 유사성; 배경/잡음 | 긴 목·다리의 흰 고양이, 풀밭 |
| 4 | [gallery_925.png](../figures/error_review_30/gallery_925.png) | dog → cat | 1.00 | 고양이·개, 확신하고 틀림 | 클래스 유사성 | 큰 귀·좁은 얼굴 |
| 5 | [gallery_2713.png](../figures/error_review_30/gallery_2713.png) | cat → truck | 1.00 | 확신하고 틀림 | 배경/잡음 | 난간 선과 몸 윤곽이 겹침 |
| 6 | [gallery_590.png](../figures/error_review_30/gallery_590.png) | dog → cat | 1.00 | 고양이·개, 확신하고 틀림 | 클래스 유사성 | 실내 문가의 검은 개 |
| 7 | [gallery_2446.png](../figures/error_review_30/gallery_2446.png) | dog → cat | 1.00 | 고양이·개, 확신하고 틀림 | 데이터 품질; 클래스 유사성 | 어두운 털, 얼굴 세부 없음 |
| 8 | [gallery_1203.png](../figures/error_review_30/gallery_1203.png) | cat → dog | 1.00 | 고양이·개, 확신하고 틀림 | 클래스 유사성 | 들고 있는 동작으로 몸이 끊김 |
| 9 | [gallery_2156.png](../figures/error_review_30/gallery_2156.png) | dog → cat | 1.00 | 고양이·개, 확신하고 틀림 | 클래스 유사성 | 흰 가슴·갈색 머리 정면 |
| 10 | [gallery_3477.png](../figures/error_review_30/gallery_3477.png) | cat → dog | 1.00 | 고양이·개, 확신하고 틀림 | 객체 부분 촬영; 클래스 유사성 | 얼굴만 화면 가득 |
| 11 | [gallery_373.png](../figures/error_review_30/gallery_373.png) | dog → cat | 1.00 | 고양이·개, 확신하고 틀림 | 클래스 유사성; 배경/잡음 | 크림색 개, 상단 작은 형체 |
| 12 | [gallery_1566.png](../figures/error_review_30/gallery_1566.png) | truck → airplane | 1.00 | 확신하고 틀림 | 배경/잡음; 저해상도 | 하늘 비중이 큰 원경 트럭 |
| 13 | [gallery_3481.png](../figures/error_review_30/gallery_3481.png) | truck → airplane | 1.00 | 확신하고 틀림 | 데이터 품질; 저해상도 | 회색 트럭과 지면 저대비 |
| 14 | [gallery_2176.png](../figures/error_review_30/gallery_2176.png) | dog → cat | 1.00 | 고양이·개, 확신하고 틀림 | 배경/잡음; 데이터 품질 | 어두운 방, 윤곽 소실 |
| 15 | [gallery_1405.png](../figures/error_review_30/gallery_1405.png) | dog → cat | 1.00 | 고양이·개, 확신하고 틀림 | 클래스 유사성 | 흰 개 + 빨간 옷 |
| 16 | [gallery_2300.png](../figures/error_review_30/gallery_2300.png) | dog → cat | 1.00 | 고양이·개, 확신하고 틀림 | 객체 부분 촬영; 클래스 유사성 | 붉은 배경, 세로로 잘린 얼굴 |
| 17 | [gallery_803.png](../figures/error_review_30/gallery_803.png) | cat → dog | 0.99 | 고양이·개, 확신하고 틀림 | 클래스 유사성 | 가구 위 흰 고양이 |
| 18 | [gallery_2886.png](../figures/error_review_30/gallery_2886.png) | cat → dog | 0.99 | 고양이·개, 확신하고 틀림 | 데이터 품질; 클래스 유사성 | 얼굴 흐림, 귀 판독 불가 |
| 19 | [gallery_1799.png](../figures/error_review_30/gallery_1799.png) | dog → cat | 0.99 | 고양이·개 | 객체 부분 촬영; 클래스 유사성 | 풀 위를 걷는 몸통만 보임 |
| 20 | [gallery_3344.png](../figures/error_review_30/gallery_3344.png) | cat → dog | 0.99 | 고양이·개, 확신하고 틀림 | 데이터 품질; 클래스 유사성 | 이불 위 작은 얼굴 |
| 21 | [gallery_3652.png](../figures/error_review_30/gallery_3652.png) | cat → dog | 0.98 | 고양이·개, 확신하고 틀림 | 객체 부분 촬영; 클래스 유사성 | 코·눈만 보이는 근접 |
| 22 | [gallery_1622.png](../figures/error_review_30/gallery_1622.png) | dog → cat | 0.98 | 고양이·개 | 클래스 유사성 | 옆모습, 목줄 |
| 23 | [gallery_1597.png](../figures/error_review_30/gallery_1597.png) | dog → cat | 0.98 | 고양이·개, 확신하고 틀림 | 클래스 유사성 | 원형 얼굴, 초록 배경 |
| 24 | [gallery_518.png](../figures/error_review_30/gallery_518.png) | dog → cat | 0.98 | 고양이·개 | 클래스 유사성 | 가는 몸통, 긴 꼬리 |
| 25 | [gallery_2556.png](../figures/error_review_30/gallery_2556.png) | dog → cat | 0.98 | 고양이·개 | 배경/잡음; 클래스 유사성 | 가구 뒤에서 얼굴만 |
| 26 | [gallery_176.png](../figures/error_review_30/gallery_176.png) | airplane → dog | 0.98 | 확신하고 틀림 | 배경/잡음; 객체 부분 촬영 | 나무와 겹친 꼬리 날개 |
| 27 | [gallery_2983.png](../figures/error_review_30/gallery_2983.png) | airplane → truck | 0.98 | 확신하고 틀림 | 배경/잡음; 클래스 유사성 | 기체·사람 혼재 **판독 불가** |
| 28 | [gallery_2458.png](../figures/error_review_30/gallery_2458.png) | dog → cat | 0.98 | 고양이·개 | 데이터 품질; 배경/잡음 | 어두운 방, 큰 그림자 |
| 29 | [gallery_2051.png](../figures/error_review_30/gallery_2051.png) | dog → cat | 0.97 | 고양이·개 | 클래스 유사성 | 짧은 귀, 둥근 머리 |
| 30 | [gallery_2840.png](../figures/error_review_30/gallery_2840.png) | truck → airplane | 0.97 | 확신하고 틀림 | 저해상도; 객체 부분 촬영 | 젖은 활주로 위 소방차 |

정답률·신뢰도·태그의 원천은 `errors.csv` 의 `p_pred`, `p_true`, `tag_*`, `cause_*` 열이고,
관찰·시각 태그·판독 결과의 원천은 `errors-visual-review.csv` 다. 이미지 파일은 그 CSV 의 `image_file` 열과
같은 이름으로 `figures/error_review_30/` 에 있다(32×32 원본을 4배로 확대). 위 표의 숫자는 CSV 와 같다.
`tests/test_consistency.py` 가 이 문서의 태그 통계가 CSV 재계산 값과 일치하는지 검사한다.

---

## 2. 태그 체계

미션 §5의 권장 카테고리를 그대로 열로 둔다. 자동 태그는 **규칙 기반 가설**이고, 시각 검토 태그는
사람이 30장을 직접 보고 적은 관찰이다. 두 열이 서로 다른 근거라는 점을 표에서 분리했다.

| 태그 카테고리 | 이 레포에서의 정의 | 생성 방법 |
|---|---|---|
| 데이터 품질 | 밝기·선명도·대비 하위 25% (어두움·흐림·저대비) | 이미지 통계 규칙 |
| 배경/잡음 | 시각 검토에서 객체와 배경이 붙어 보이는 사례 | 사람 검토 |
| 클래스 유사성 | 정답이 고양이/개(형태 유사), 또는 시각 검토에서 유사 판정 | 라벨 규칙 + 사람 검토 |
| 라벨 오류 | 정답 확률 ≤0.05 이면서 예측 확신 ≥0.9 (의심 후보) | 규칙 (확정 아님) |
| 모델 한계 | 예측 확신 ≥0.9 인데 오분류 ("확신하고 틀림") | 규칙 |

---

## 3. 태그별 통계

### 3.1 자동 태그 (테스트 800장 전체)

| 구분 | 태그 | 이미지 수 | 오류 수 | 지표 |
|---|---|---:|---:|---:|
| 이미지 속성 | 어두움 (하위 25%) | 200 | 43 | 오류율 21.5% |
| 이미지 속성 | 흐림 (하위 25%) | 200 | 36 | 오류율 18.0% |
| 이미지 속성 | 저대비 (하위 25%) | 200 | 34 | 오류율 17.0% |
| 이미지 속성 | 고양이·개 (정답 라벨) | 400 | 106 | 오류율 26.5% |
| 오류 원인 | 확신하고 틀림 (≥0.9) | – | 51 | 오류 중 38.1% |
| 오류 원인 | 라벨 의심 후보 | – | 40 | 오류 중 29.9% |
| 전체 | | 800 | 134 | 오류율 16.8% |

### 3.2 클래스별 정확도

| 클래스 | 정확도 | 오분류 수 | 가장 많이 헷갈린 대상 |
|---|---:|---:|---|
| airplane | 92.0% | 16 | cat 7, dog 5, truck 4 |
| cat | 76.0% | 48 | **dog 38** |
| dog | 71.0% | 58 | **cat 57** |
| truck | 94.0% | 12 | airplane 11 |

출처: `reports/class_metrics.csv`, `reports/errors.csv`.

### 3.3 시각 검토 태그 (30건)

![신뢰도 곡선과 클래스별 정확도](../figures/reliability.png)

| 시각 검토 태그 | 30건 중 | 비율 | 같은 속성의 자동 태그 오류율 | 판정 |
|---|---:|---:|---:|---|
| 클래스 유사성 | 22 | 73.3% | – (클래스 요인) | **지배적 패턴** |
| 배경/잡음 | 10 | 33.3% | – (구도 요인) | 두 번째 패턴 |
| 데이터 품질 | 7 | 23.3% | 18.8% (어두움·흐림·저대비 평균) | **가설 약함** |
| 객체 부분 촬영 | 6 | 20.0% | – (구도 요인) | 보조 패턴 |
| 저해상도 | 3 | 10.0% | 18.0% (흐림 기준) | **가설 약함** |

출처: `reports/visual_tag_stats.csv`, `reports/visual_tag_vs_error.csv` (`scripts/derive_error_analysis.py`).

**붕괴 규칙(가설 반증)**: "어두워서 틀린다"가 맞다면 어두운 이미지의 오류율이 전체(16.8%)보다 확실히
높아야 한다. 실제로는 21.5% 로 1.3배 차이에 그쳤고, 검토 30건에서도 데이터 품질 태그는 7건(23.3%)이다.
따라서 **데이터 품질 증강을 최우선 조치로 두지 않는다.** 22/30 이 클래스 유사성이라는 관찰과
§3.2의 클래스별 정확도(cat 76%, dog 71%)가 같은 방향을 가리킨다.

### 3.4 라벨 오류 판독 결과

30건의 원본 라벨을 이미지와 대조했다. **29건은 원본 라벨과 일치**했고, 1건(#2983)은 32×32 해상도로
판독이 불가능했다. 자동 규칙이 "라벨 의심"으로 표시한 40건 중 검토 표본에서는 **확정된 라벨 오류가
0건**이다. 따라서 "라벨 오류가 오류의 큰 원인"이라는 결론은 **버린다**. 이 판독은 32×32 원본 기준이므로,
원본 해상도에서 재검토할 여지는 남는다.

### 3.5 과신(overconfidence)

| 지표 | 값 | 의미 |
|---|---:|---|
| 평균 신뢰도 | 0.917 | 모델이 주는 확률의 평균 |
| 실제 정확도 | 0.833 | 맞힌 비율 |
| ECE (10구간) | 0.085 | 신뢰도−정확도 차이의 가중 평균 |
| 최악 구간 | 0.8–0.9 (신뢰 0.853 vs 정확 0.649) | 이 구간에서만 20%p 과신 |

출처: `reports/reliability_bins.csv`. 운영에서 확률을 그대로 임계값으로 쓰면 안 된다는 근거다.

---

## 4. 조치 매핑 (태그 → 개선 방향 → 실행 여부)

| 우선순위 | 태그 | 조치 | 근거 강도 | 실행 여부 |
|---:|---|---|---|---|
| 1 | 클래스 유사성 (고양이·개) | 해당 클래스 표본 추가, 해상도 확보(32→224), 미세 조정 범위 확대 | 강함 (오류 79.1%, 검토 73.3%) | 일부 실행 (112px 업샘플, FT), 표본 추가는 미실행 |
| 2 | 모델 한계 (확신하고 틀림 51건) | 백본 교체·신뢰도 보정(온도 스케일링) | 중간 (ECE 0.085) | 미실행 (후보) |
| 3 | 배경/잡음 | 배경 제거 또는 크롭 증강 | 중간 (검토 10건) | 미실행 |
| 4 | 라벨 오류 의심 40건 | 원본 라벨 대조 | **약함** (검토 30건에서 확정 0건, 1건 판독 불가) | 미실행 (후보 목록으로만 유지) |
| 5 | 데이터 품질 (어두움·흐림·저대비) | 밝기·대비 증강 | 약함 (오류율 차이 작음) | 미실행 |

조치를 실행한 것은 **검증 손실 기준 체크포인트 복원(early stopping)** 과 **delta 표현 전환** 두 가지다.
실행하지 않은 조치는 "개선 예정"이 아니라 **후보**이며, 성능 개선 수치로 쓰지 않는다.

---

## 5. 한계

- 시각 검토는 30건이다. 나머지 104건은 자동 태그만 있어 원인을 직접 확인하지 않았다.
- 32×32 원본을 4배로 확대해 판독했다. 미세한 형태 단서는 원본 해상도보다 적다.
- 태그 임계값(하위 25%)은 Test 분포 사분위로 정했다. 다른 분할에서는 임계값이 달라진다.
- seed 1개의 예측만 분석했다. 시드 간 오류 집합의 안정성은 확인하지 않았다.
