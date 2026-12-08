# 사람 검토 (Human-in-the-loop) 작업 안내

미션 §7: "오차 분석은 반드시 모델이 틀린 실제 데이터를 사람이 직접 확인하고 작성해야 한다."
이 폴더는 **학습자 본인이 직접 채우는 곳**이다. AI가 채운 값은 `apply_human_review.py` 가 거부한다.

## 파일
- `review_sheet.csv`: 오분류 134건. 신뢰도 높은 순(`review_order`)으로 정렬돼 있다. 엑셀이나 Numbers 에서 열면 한글이 보인다 (UTF-8 BOM).
- `images/NNN_rowXXXX_<실제>_as_<예측>.png`: 32px 원본을 4배로 키운 이미지 (최근접 확대라 새 정보를 만들지 않음). `NNN` = `review_order`.

## 채우는 칸 (위에서부터 **최소 30행**, 시간이 되면 전부)

| 칸 | 쓰는 법 |
|---|---|
| `human_category` | 대표 원인 **1개**: `데이터 품질` / `배경/잡음` / `클래스 유사성` / `라벨 오류` / `모델 한계` |
| `human_secondary` | 추가 원인 (선택, 여러 개면 `;` 로 구분) |
| `human_observation` | 눈으로 본 근거 한 줄. 예: "귀가 뾰족하고 얼굴만 크게 잘림", "배경 풀숲에 몸이 섞임" |
| `label_correct` | 원본 라벨이 맞으면 `Y`, 틀리면 `N`, 모르겠으면 `?` |
| `reviewer` | 본인 이름 |
| `reviewed_at` | 날짜 (예: 2026-12-09) |

`auto_primary`, `auto_categories` 는 규칙이 붙인 후보다. 참고만 하고 그대로 베끼지 않는다. 자동 후보와 사람 판단이 다른 경우가 오차 분석의 핵심 발견이다.

## 다 채운 뒤
```bash
python scripts/apply_human_review.py   # 검증 → reports/error_analysis_human.md, error_human_stats.csv, figures/error_gallery.png
python scripts/make_gates.py           # G5 (사람 검토 ≥30건) PASS 확인
MISSION_STRICT=1 python -m pytest -q
```
