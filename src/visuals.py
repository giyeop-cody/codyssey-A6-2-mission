"""시각화 공용 모듈 — 태그별 오분류 갤러리.

`scripts/run_errors.py`(원본 CIFAR 이미지로 그리기)와 `scripts/plot_error_gallery.py`
(이미 저장된 갤러리에서 칸만 잘라 다시 배치)가 **같은 배치 코드**를 쓰도록 분리했다.
두 경로의 그림이 달라지면 리포트와 그림이 어긋나기 때문이다.
"""
from __future__ import annotations

import pathlib

import numpy as np

import matplotlib
matplotlib.use("Agg")
try:
    import koreanize_matplotlib  # noqa: F401  (한글 글꼴 등록)
except ModuleNotFoundError:          # 글꼴 패키지가 없으면 기본 글꼴로 그린다 (한글은 깨질 수 있음)
    pass
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["axes.unicode_minus"] = False

GROUPS = ["데이터 품질", "배경/잡음", "객체 부분 촬영", "클래스 유사성"]
GROUP_COLORS = {"데이터 품질": "#f0883e", "배경/잡음": "#a371f7",
                "객체 부분 촬영": "#3fb950", "클래스 유사성": "#58a6ff"}


def primary_group(tags) -> str:
    """태그 목록에서 갤러리 그룹 하나를 고른다 (GROUPS 우선순위)."""
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(";")]
    for g in GROUPS:
        if g in tags:
            return g
    return "기타"


def grouped_gallery(items, out_path, title, per_row=6):
    """items: [{"image": ndarray|PIL, "title": str, "group": str}, ...]

    그룹 순서대로 머리글 + 이미지 격자를 그리고 저장한다.
    """
    order = [g for g in GROUPS if any(it["group"] == g for it in items)]
    order += [g for g in {it["group"] for it in items} if g not in order]
    head_u, row_u = 0.55, 1.55
    y, plan = 0.0, []
    for g in order:
        n = sum(1 for it in items if it["group"] == g)
        n_rows = int(np.ceil(n / per_row))
        plan.append((g, y, n, n_rows))
        y += head_u + n_rows * row_u
    total_u = y + 0.15
    fig_w = 12.0
    fig = plt.figure(figsize=(fig_w, fig_w * total_u / per_row * 1.02))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.005, 0.005, 0.99, 0.97])
    ax.set_xlim(0, per_row); ax.set_ylim(total_u, 0); ax.axis("off")
    total = len(items)
    for g, y0, n, _ in plan:
        color = GROUP_COLORS.get(g, "#333")
        ax.text(0.02, y0 + head_u * 0.55, f"■ {g}", color=color, fontsize=15,
                fontweight="bold", va="center")
        ax.text(0.90, y0 + head_u * 0.55, f"{n}/{total}건", color="#444", fontsize=13, va="center")
        ax.plot([0, per_row], [y0 + head_u - 0.03] * 2, color=color, lw=1.5, clip_on=False)
        sub = [it for it in items if it["group"] == g]
        for i, it in enumerate(sub):
            r, c = divmod(i, per_row)
            top = y0 + head_u + r * row_u
            ax.text(c + 0.5, top + 0.13, it["title"], ha="center", va="center", fontsize=9)
            ax.imshow(it["image"], extent=(c + 0.07, c + 0.93, top + row_u - 0.03, top + 0.25),
                      aspect="auto")
    ax.text(per_row / 2, -0.02, title, ha="center", va="bottom", fontsize=14.5, fontweight="bold")
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=125, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return {g: sum(1 for it in items if it["group"] == g) for g in order}
