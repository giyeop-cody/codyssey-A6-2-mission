"""R2 실행: 오차 분석 — 오분류 추출, 실패 원인 태깅, 태그별 오류율, 조치 매핑.

입력: reports/cnn_test_predictions.csv (run_transfer.py 가 만든 FT k=40 seed0 테스트 예측)
산출: reports/errors.csv (오분류 전체 + 태그), reports/error_tag_stats.csv,
      reports/error_action_map.csv, figures/error_gallery.png

여기서 만드는 태그는 **규칙 기반 자동 태그(가설)** 이며 사람 검토 순서를 정하는 보조 신호다.
최종 실패 원인 태그는 사람이 이미지를 직접 보고 붙인다 (미션 §7 Human-in-the-loop):
  python scripts/prepare_human_review.py  → reports/human-review/ (검토표 + 확대 이미지)
  python scripts/apply_human_review.py    → 사람 태그 통계·갤러리·리포트
"""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import transfer as tr  # noqa: E402
import error_tags as et  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))

REPORTS = ROOT / "reports"
FIGS = ROOT / "figures"
CAT, DOG = 1, 2          # transfer.CLASSES 순서: airplane0 cat1 dog2 truck3
CONF_HIGH = 0.9          # '확신하고 틀림' 기준
CONF_LABEL = 0.05        # 정답 확률이 이 값 이하 + 예측 확신 높음 → 라벨 의심


def gray_stats(X):
    """이미지별 (밝기, 대비, 선명도). 선명도 = 라플라시안 분산(gray 32px)."""
    g = X.astype(float).mean(-1) / 255.0                       # N×32×32
    lap = (np.roll(g, 1, 1) + np.roll(g, -1, 1) + np.roll(g, 1, 2) + np.roll(g, -1, 2) - 4 * g)
    return g.mean((1, 2)), g.std((1, 2)), lap.var((1, 2))


def main():
    (Xtr, ytr), (Xte, yte) = tr.load_cifar()
    pred = pd.read_csv(REPORTS / "cnn_test_predictions.csv")
    rows = pred.test_row.to_numpy()
    X = Xte[rows]
    bright, contrast, sharp = gray_stats(X)
    df = pred.copy()
    df["brightness"], df["contrast"], df["sharpness"] = bright, contrast, sharp
    df["true_name"] = df.true_label.map(lambda i: list(tr.CLASSES.values())[i])
    df["pred_name"] = df.pred_label.map(lambda i: list(tr.CLASSES.values())[i])
    wrong = df.true_label != df.pred_label

    # ----- 태그 규칙 (임계값은 전체 테스트 분포의 사분위로 정함: 임의 숫자 아님) -----
    q_dark = np.quantile(bright, 0.25)
    q_blur = np.quantile(sharp, 0.25)
    q_low_contrast = np.quantile(contrast, 0.25)
    df["tag_어두움"] = bright <= q_dark
    df["tag_흐림"] = sharp <= q_blur
    df["tag_저대비"] = contrast <= q_low_contrast
    # 클래스 유사성은 '이미지 속성'(정답이 고양이/개) 으로 정의한다. 오분류 쌍으로 정의하면 순환이다.
    df["tag_고양이개(유사클래스)"] = df.true_label.isin([CAT, DOG])
    # 아래 둘은 오류의 '분류'이지 이미지 속성이 아니다 (순환 방지: 오류율이 아니라 오류 중 비율로 보고).
    df["cause_확신하고틀림"] = wrong & (df.p_pred >= CONF_HIGH)
    df["cause_라벨의심"] = wrong & (df.p_true <= CONF_LABEL) & (df.p_pred >= CONF_HIGH)

    attr_cols = ["tag_어두움", "tag_흐림", "tag_저대비", "tag_고양이개(유사클래스)"]
    cause_cols = ["cause_확신하고틀림", "cause_라벨의심"]
    stats = []
    for c in attr_cols:
        m = df[c]
        stats.append({"구분": "이미지 속성", "tag": c[4:], "이미지수": int(m.sum()),
                      "보유 이미지 중 오류수": int((m & wrong).sum()),
                      "오류율_%": round(100 * (m & wrong).sum() / max(m.sum(), 1), 1)})
    for c in cause_cols:
        stats.append({"구분": "오류 원인 분류", "tag": c[6:], "이미지수": np.nan,
                      "보유 이미지 중 오류수": int(df[c].sum()),
                      "오류율_%": round(100 * df[c].sum() / max(wrong.sum(), 1), 1)})  # = 전체 오류 중 비율
    stats.append({"구분": "전체", "tag": "전체", "이미지수": len(df), "보유 이미지 중 오류수": int(wrong.sum()),
                  "오류율_%": round(100 * wrong.mean(), 1)})
    stats = pd.DataFrame(stats)
    stats.to_csv(REPORTS / "error_tag_stats.csv", index=False, encoding="utf-8")

    tag_cols = attr_cols + cause_cols
    errs = df[wrong].copy()
    errs["tags"] = errs.apply(lambda r: ",".join(c.split("_", 1)[1] for c in tag_cols if r[c]), axis=1)
    # 미션 §4-5 권장 5개 카테고리로 옮긴 자동 후보 (사람 검토 전의 보조 신호)
    errs = et.add_auto_columns(errs)
    errs.to_csv(REPORTS / "errors.csv", index=False, encoding="utf-8")

    # ----- 조치 매핑 (미션 §4-5 카테고리 → 개선 방향 + 이 레포의 자동 근거) -----
    rule = {
        "데이터 품질": "어두움/흐림/저대비 (밝기·대비·선명도 하위 25%)",
        "배경/잡음": "자동 규칙 없음 — 사람 검토로만 판정",
        "클래스 유사성": "고양이↔개 상호 오분류",
        "라벨 오류": "정답 확률 ≤0.05 & 예측 확신 ≥0.9 (후보일 뿐, 사람 확인 전 확정 금지)",
        "모델 한계": "예측 확신 ≥0.9 인데 틀림",
    }
    actions = pd.DataFrame([(c, et.ACTIONS[c], rule[c]) for c in et.CATEGORIES],
                           columns=["태그 카테고리", "개선 방향(미션 §4-5)", "자동 후보 규칙"])
    actions.to_csv(REPORTS / "error_action_map.csv", index=False, encoding="utf-8")

    # ----- 갤러리 (태그별 그룹) 는 make_figures 가 그린다 -----
    import make_figures
    make_figures.main("gallery")
    print(stats.to_string())
    print(f"errors: {int(wrong.sum())} / {len(df)}  (>=30 required)")
    print("thresholds: dark<=%.3f blur<=%.5f lowcontrast<=%.3f" % (q_dark, q_blur, q_low_contrast))


if __name__ == "__main__":
    main()
