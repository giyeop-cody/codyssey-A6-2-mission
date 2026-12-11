"""R2 그림 재생성: 오분류 갤러리를 시각 검토 태그별로 묶어 다시 그린다.

`scripts/run_errors.py` 는 CIFAR 원본 이미지를 다시 읽어 갤러리를 그린다. 이 스크립트는
이미 저장된 `figures/error_gallery.png`(상위 30장 격자)에서 이미지 칸만 잘라내고,
`reports/errors-visual-review.csv` 의 이미지별 태그로 그룹을 나눠 새로 배치하고,
검토한 30장을 `figures/error_review_30/` 에 개별 파일로 다시 저장한다.
따라서 원본 이미지·torch 없이 돌아가고, 어떤 이미지를 어느 그룹에 넣었는지는
CSV 에 이미 적혀 있다.

산출: figures/error_gallery.png (태그별 그룹 갤러리), reports/error_gallery_groups.csv
실행: python scripts/plot_error_gallery.py
"""
import pathlib

import numpy as np
import pandas as pd
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGS = ROOT / "figures"
SRC = FIGS / "error_gallery.png"

import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "src"))
from visuals import grouped_gallery, primary_group  # noqa: E402


def _segments(flags):
    out, s = [], None
    for i, on in enumerate(flags):
        if on and s is None:
            s = i
        elif not on and s is not None:
            out.append((s, i))
            s = None
    if s is not None:
        out.append((s, len(flags)))
    return out


def crop_cells(img):
    """격자 그림에서 이미지 칸(큰 흰 배경 위의 사진 블록)을 찾아 (행, 열) 순서로 잘라낸다."""
    a = np.asarray(img.convert("RGB"))
    nonwhite = ~(a > 245).all(axis=2)
    rows = _segments(nonwhite.sum(axis=1) > a.shape[1] * 0.6)
    cols = _segments(nonwhite.sum(axis=0) > a.shape[0] * 0.25)
    cols = [c for c in cols if 120 < c[1] - c[0] < 260]
    cells = []
    for (r0, r1) in rows:
        for c0, c1 in cols:
            cells.append(img.crop((c0, r0, c1, r1)))
    return cells


def main():
    vis = pd.read_csv(REPORTS / "errors-visual-review.csv")
    cells = crop_cells(Image.open(SRC))
    if len(cells) != len(vis):
        raise SystemExit(f"칸 수({len(cells)})와 검토 행 수({len(vis)})가 다르다 — 격자를 확인하라.")

    vis["그룹"] = vis.visual_tags.map(primary_group)
    vis["칸_순서"] = np.arange(len(vis))
    vis[["gallery_rank", "test_row", "true_label", "prediction", "그룹"]].to_csv(
        REPORTS / "error_gallery_groups.csv", index=False, encoding="utf-8")

    items = [{"image": cells[int(row["칸_순서"])].resize((128, 128), Image.LANCZOS),
              "title": f"#{int(row.test_row)}  {row.true_label} → {row.prediction}",
              "group": row["그룹"]} for _, row in vis.iterrows()]
    counts = grouped_gallery(
        items, FIGS / "error_gallery.png",
        "오분류 이미지 갤러리 — 시각 검토 태그별 그룹 (FT k=40, seed 0, 신뢰도 상위 30장)")

    # 검토한 이미지를 개별 파일로도 남긴다 (CSV의 image_file 열과 같은 이름).
    out_dir = FIGS / "error_review_30"
    out_dir.mkdir(exist_ok=True)
    for (_, row), cell in zip(vis.iterrows(), cells):
        cell.resize((128, 128), Image.NEAREST).save(out_dir / row.image_file)
    print(counts)
    print("saved", FIGS / "error_gallery.png")


if __name__ == "__main__":
    main()
