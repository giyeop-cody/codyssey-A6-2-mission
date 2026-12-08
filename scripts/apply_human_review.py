"""사람 검토표(reports/human-review/review_sheet.csv)를 검증하고 오차 분석표·통계·갤러리를 갱신한다.

판정 (미션 §2-3, §7):
  - 사람이 직접 본 행이 30건 이상
  - 대표 원인(human_category)은 미션 §4-5 의 5개 카테고리 중 1개
  - 검토자는 사람 이름 (AI·자동 표기는 거부), 관찰 근거(human_observation) 필수
산출: reports/error_human_stats.csv, reports/error_analysis_human.md, figures/error_gallery.png (사람 태그 기준)
기준 미달이면 종료코드 1 과 함께 남은 건수를 알려 준다.
"""
import datetime as dt
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import error_tags as et  # noqa: E402


def main() -> int:
    sheet = et.load_review()
    if sheet.empty:
        print("검토표가 없다: python scripts/prepare_human_review.py 를 먼저 실행")
        return 1
    done = et.completed_reviews(sheet)
    problems = et.validate(sheet)
    if problems:
        print("검토표 형식 오류:\n  " + "\n  ".join(problems))
        return 1
    if len(done) < et.MIN_HUMAN_REVIEWS:
        print(f"사람 검토 {len(done)}건 / 최소 {et.MIN_HUMAN_REVIEWS}건 — {et.MIN_HUMAN_REVIEWS - len(done)}건 남음")
        return 1

    n = len(done)
    rows = []
    for c in et.CATEGORIES:
        primary = int((done.human_category == c).sum())
        any_ = int(done.apply(lambda r: c in [r.human_category] + r.human_secondary.split(";"), axis=1).sum())
        rows.append({"카테고리": c, "대표 원인 건수": primary, "대표 원인 비율_%": round(100 * primary / n, 1),
                     "보조 포함 건수": any_, "개선 방향": et.ACTIONS[c]})
    stats = pd.DataFrame(rows)
    stats.to_csv(et.REPORTS / "error_human_stats.csv", index=False, encoding="utf-8")

    agree = (done.human_category == done.auto_primary).mean() * 100
    label_bad = int((done.label_correct.str.upper() == "N").sum())
    pair = done.groupby(["true_label", "pred_label"]).size().sort_values(ascending=False).head(5)
    reviewers = sorted(set(done.reviewer.str.strip()))
    top = stats.sort_values("대표 원인 건수", ascending=False).iloc[0]

    table = done.sort_values("review_order")[
        ["review_order", "image_file", "true_label", "pred_label", "confidence", "human_category",
         "human_secondary", "label_correct", "human_observation"]]
    table.columns = ["번호", "파일명", "실제", "예측", "신뢰도", "실패 원인 태그", "보조 태그", "라벨 맞음", "눈으로 본 근거"]
    md = [
        "# 오차 분석표 — 사람 검토 (Human-in-the-loop)",
        "",
        f"생성: `python scripts/apply_human_review.py` · {dt.date.today()} · 검토자: {', '.join(reviewers)}",
        f"대상: FT k=40 seed0 의 Test 오분류 {len(sheet)}건 중 신뢰도 높은 순으로 **사람이 직접 본 {n}건**.",
        "",
        "## 1. 태그 통계 (미션 §4-5 카테고리)",
        "",
        et.md_table(stats),
        "",
        f"- 가장 많은 실패 원인: **{top['카테고리']}** {top['대표 원인 건수']}건 ({top['대표 원인 비율_%']}%) → 개선 방향: {top['개선 방향']}",
        f"- 사람이 라벨이 틀렸다고 판단(N)한 건: {label_bad}건",
        f"- 자동 대표 카테고리와 사람 대표 카테고리 일치율: {agree:.1f}% (자동 규칙은 검토 순서용 보조 신호)",
        "- 가장 잦은 (실제→예측) 쌍: " + ", ".join(f"{a}→{b} {v}건" for (a, b), v in pair.items()),
        "",
        "## 2. 오차 분석표 (사람 검토 행 전체)",
        "",
        et.md_table(table),
        "",
    ]
    (et.REPORTS / "error_analysis_human.md").write_text("\n".join(md), encoding="utf-8")

    import make_figures
    make_figures.main("gallery")
    print(f"사람 검토 {n}건 반영 완료 → reports/error_analysis_human.md, reports/error_human_stats.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
