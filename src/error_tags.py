"""오차 분석 태그 체계 (미션 §4-5 권장 5개 카테고리) 와 사람 검토(Human-in-the-loop) 결과 결합.

- 자동 태그(run_errors.py 의 규칙)는 **검토 순서를 정하는 보조 신호**일 뿐이다.
- 최종 실패 원인 태그는 사람이 이미지를 직접 보고 reports/human-review/review_sheet.csv 에 적은 값이다 (미션 §7).
- 사람이 아직 검토하지 않은 행은 자동 카테고리를 쓰되, 출처를 '자동(검토 전)'으로 표시한다.
"""
from __future__ import annotations

import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REVIEW_DIR = REPORTS / "human-review"
SHEET = REVIEW_DIR / "review_sheet.csv"

# 미션 §4-5 표의 태그 카테고리와 개선 방향 (원문 그대로)
CATEGORIES = ["데이터 품질", "배경/잡음", "클래스 유사성", "라벨 오류", "모델 한계"]
ACTIONS = {
    "데이터 품질": "데이터 증강",
    "배경/잡음": "배경 제거/증강",
    "클래스 유사성": "특징 학습 강화",
    "라벨 오류": "데이터 정제",
    "모델 한계": "모델 구조 변경",
}
UNCLASSIFIED = "미분류(사람 검토 필요)"
MIN_HUMAN_REVIEWS = 30
AI_REVIEWER_MARKERS = ("codex", "claude", "gpt", "copilot", "gemini", "auto", "자동")
CAT_DOG = {"cat", "dog"}


def auto_categories(row) -> list[str]:
    """자동 규칙 → 권장 카테고리 후보 목록 (여러 개 가능, 우선순위 순)."""
    cats = []
    if {row["true_name"], row["pred_name"]} == CAT_DOG:
        cats.append("클래스 유사성")
    if row["tag_어두움"] or row["tag_흐림"] or row["tag_저대비"]:
        cats.append("데이터 품질")
    if row["cause_확신하고틀림"]:
        cats.append("모델 한계")
    if row["cause_라벨의심"]:
        cats.append("라벨 오류")      # 후보일 뿐: 사람이 확인하기 전에는 확정하지 않는다
    return cats


def add_auto_columns(errs: pd.DataFrame) -> pd.DataFrame:
    errs = errs.copy()
    cats = errs.apply(auto_categories, axis=1)
    errs["auto_categories"] = cats.map(lambda c: ";".join(c))
    errs["auto_primary"] = cats.map(lambda c: c[0] if c else UNCLASSIFIED)
    return errs


def load_review() -> pd.DataFrame:
    if not SHEET.exists():
        return pd.DataFrame()
    return pd.read_csv(SHEET, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def completed_reviews(sheet: pd.DataFrame | None = None) -> pd.DataFrame:
    """사람 카테고리와 검토자가 모두 적힌 행만."""
    sheet = load_review() if sheet is None else sheet
    if sheet.empty:
        return sheet
    done = sheet[(sheet.human_category.str.strip() != "") & (sheet.reviewer.str.strip() != "")]
    return done


def validate(sheet: pd.DataFrame | None = None) -> list[str]:
    """검토표 형식 오류 목록 (빈 목록이면 형식 OK). 30건 기준 충족 여부는 따로 본다."""
    done = completed_reviews(sheet)
    problems = []
    for _, r in done.iterrows():
        for col in ("human_category", "human_secondary"):
            for c in [v.strip() for v in r[col].split(";") if v.strip()]:
                if c not in CATEGORIES:
                    problems.append(f"row {r.test_row}: {col} '{c}' 는 5개 카테고리({', '.join(CATEGORIES)}) 밖")
        if len([v for v in r.human_category.split(";") if v.strip()]) != 1:
            problems.append(f"row {r.test_row}: human_category 는 대표 원인 1개만 (추가 원인은 human_secondary)")
        if any(m in r.reviewer.lower() for m in AI_REVIEWER_MARKERS):
            problems.append(f"row {r.test_row}: reviewer '{r.reviewer}' — 사람 검토자 이름이어야 한다 (미션 §7)")
        if r.label_correct.strip().upper() not in ("Y", "N", "?"):
            problems.append(f"row {r.test_row}: label_correct 는 Y / N / ? 중 하나")
        if not r.human_observation.strip():
            problems.append(f"row {r.test_row}: human_observation(눈으로 본 근거)이 비어 있다")
    return problems


def final_categories() -> tuple[pd.DataFrame, str]:
    """갤러리·통계용: 사람 태그가 있으면 사람 태그, 없으면 자동 대표 카테고리."""
    errs = add_auto_columns(pd.read_csv(REPORTS / "errors.csv"))
    done = completed_reviews()
    errs["category"] = errs["auto_primary"]
    errs["category_source"] = "자동(검토 전)"
    if not done.empty:
        m = dict(zip(done.test_row.astype(int), done.human_category.str.strip()))
        hit = errs.test_row.isin(m)
        errs.loc[hit, "category"] = errs.loc[hit, "test_row"].map(m)
        errs.loc[hit, "category_source"] = "사람 검토"
    n_h = int((errs.category_source == "사람 검토").sum())
    if n_h == 0:
        source = "자동 규칙(사람 검토 전)"
    elif n_h == len(errs):
        source = f"사람 검토 {n_h}건"
    else:
        source = f"사람 검토 {n_h}건 + 자동 {len(errs) - n_h}건"
    return errs, source


def md_table(df: pd.DataFrame) -> str:
    """의존성 없이 DataFrame → Markdown 표."""
    def cell(v):
        return str(v).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(map(cell, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)
