"""사람 검토(Human-in-the-loop)용 검토표와 확대 이미지를 만든다 (미션 §7).

산출: reports/human-review/review_sheet.csv   — 오분류 134건, 신뢰도 높은 순 (위에서부터 최소 30건 검토)
      reports/human-review/images/*.png       — 32px 원본을 4배 최근접 확대 (보간으로 정보를 만들지 않음)

이미 사람이 적은 칸은 **절대 덮어쓰지 않는다** (test_row 기준으로 기존 값 보존).
필요: data/cifar-10-batches-py (README '데이터 준비').
"""
import pathlib
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import error_tags as et  # noqa: E402
import transfer as tr  # noqa: E402

HUMAN_COLS = ["human_category", "human_secondary", "human_observation", "label_correct", "reviewer", "reviewed_at"]
SCALE = 4


def main():
    (_, _), (Xte, _) = tr.load_cifar()
    errs = et.add_auto_columns(pd.read_csv(et.REPORTS / "errors.csv"))
    errs = errs.sort_values("p_pred", ascending=False).reset_index(drop=True)
    img_dir = et.REVIEW_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for rank, r in errs.iterrows():
        name = f"{rank + 1:03d}_row{int(r.test_row)}_{r.true_name}_as_{r.pred_name}.png"
        im = Image.fromarray(Xte[int(r.test_row)]).resize((32 * SCALE, 32 * SCALE), Image.NEAREST)
        im.save(img_dir / name, optimize=True)
        rows.append({"review_order": rank + 1, "test_row": int(r.test_row), "image_file": f"images/{name}",
                     "true_label": r.true_name, "pred_label": r.pred_name, "confidence": round(float(r.p_pred), 4),
                     "p_true": round(float(r.p_true), 4), "auto_primary": r.auto_primary,
                     "auto_categories": r.auto_categories, **{c: "" for c in HUMAN_COLS}})
    sheet = pd.DataFrame(rows)
    old = et.load_review()
    if not old.empty:
        keep = old.set_index(old.test_row.astype(int))[HUMAN_COLS]
        for c in HUMAN_COLS:
            sheet[c] = sheet.test_row.map(keep[c]).fillna("")
    sheet.to_csv(et.SHEET, index=False, encoding="utf-8-sig")   # utf-8-sig: 엑셀에서 한글이 깨지지 않게
    print(f"{len(sheet)} rows → {et.SHEET.relative_to(ROOT)}; images → {img_dir.relative_to(ROOT)}; "
          f"기존 사람 검토 {len(et.completed_reviews(sheet))}건 보존")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
