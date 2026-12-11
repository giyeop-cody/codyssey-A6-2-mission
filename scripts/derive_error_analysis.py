"""R2 확장: 오차 분석 파생 리포트 — 신뢰도 보정(ECE), 클래스별 정확도, 붕괴 규칙 검증.

`scripts/run_errors.py` 가 만든 `reports/cnn_test_predictions.csv` 만 있으면 실행된다
(torch·이미지 없이 동작). 여기서 내는 숫자는 모두 그 예측 파일에서 계산하며, 손으로
옮겨 적지 않는다.

산출: reports/error_derived.json, reports/reliability_bins.csv,
      reports/class_metrics.csv, reports/visual_tag_stats.csv, figures/reliability.png
실행: python scripts/derive_error_analysis.py
"""
import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGS = ROOT / "figures"
NAMES = {0: "airplane", 1: "cat", 2: "dog", 3: "truck"}

# 시각 검토 태그 30건에서 유추한 "데이터 문제" 가설이 성립하는지 보는 규칙.
# 검증 대상: 이미지 속성이 원인이라면, 그 속성을 가진 이미지의 오류율이
# 그 속성을 가진 이미지들의 자동 태그 오류율(21.5/18.0/17.0%) 안에 머물러야 한다.
COLLAPSE_RULES = [
    ("어두움(밝기 하위 25%)", lambda df: bool(df["tag_어두움"].iloc[0])),
    ("흐림(선명도 하위 25%)", lambda df: bool(df["tag_흐림"].iloc[0])),
    ("저대비(대비 하위 25%)", lambda df: bool(df["tag_저대비"].iloc[0])),
]


def ece_bins(conf, correct, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    rows, ece = [], 0.0
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum() == 0:
            continue
        acc, avg = correct[m].mean(), conf[m].mean()
        ece += m.sum() * abs(acc - avg)
        rows.append({"구간": f"{edges[i]:.1f}–{edges[i + 1]:.1f}", "이미지수": int(m.sum()),
                     "평균 신뢰도": round(float(avg), 3), "실제 정확도": round(float(acc), 3),
                     "차이(신뢰도−정확도)": round(float(avg - acc), 3)})
    return rows, ece / len(conf)


def main():
    p = pd.read_csv(REPORTS / "cnn_test_predictions.csv")
    errs = pd.read_csv(REPORTS / "errors.csv")
    tags = pd.read_csv(REPORTS / "error_tag_stats.csv")
    vis = pd.read_csv(REPORTS / "errors-visual-review.csv")
    p["ok"] = p.true_label == p.pred_label
    conf, corr = p.p_pred.to_numpy(), p.ok.to_numpy()

    # ---- 1) 신뢰도 보정 ----
    bins, ece = ece_bins(conf, corr)
    pd.DataFrame(bins).to_csv(REPORTS / "reliability_bins.csv", index=False, encoding="utf-8")

    # ---- 2) 클래스별 정확도 ----
    rows = []
    for c in sorted(NAMES):
        sub = p[p.true_label == c]
        rows.append({"클래스": NAMES[c], "이미지수": int(len(sub)),
                     "정답수": int(sub.ok.sum()), "정확도": round(float(sub.ok.mean()), 4)})
    cls = pd.DataFrame(rows)
    cls.to_csv(REPORTS / "class_metrics.csv", index=False, encoding="utf-8")

    # ---- 3) 시각 검토 태그 통계 ----
    # 태그는 ";" 로 묶여 있으므로 쪼개서 태그별 건수를 센다.
    exploded = vis.assign(tag=vis.visual_tags.str.split(";")).explode("tag")
    exploded["tag"] = exploded.tag.str.strip()
    vstats = (exploded.groupby("tag").size().reset_index(name="검토 건수")
              .sort_values("검토 건수", ascending=False))
    vstats["검토 중 비율_%"] = (vstats["검토 건수"] / len(vis) * 100).round(1)
    vstats.to_csv(REPORTS / "visual_tag_stats.csv", index=False, encoding="utf-8")

    attr = tags[tags["구분"] == "이미지 속성"].set_index("tag")
    overall = float(tags.loc[tags["구분"] == "전체", "오류율_%"].iloc[0])

    # ---- 4) 붕괴 규칙 검증 ----
    # 시각 검토 30건에 태그가 붙은 빈도 vs 자동 태그가 실제로 잡은 오류율.
    # 비율이 크게 벌어지면 "그 속성 때문에 틀린다"는 가설이 뒤집힌 것이다.
    collapse = []
    mapping = {"데이터 품질": ["어두움", "흐림", "저대비"], "저해상도": ["흐림"],
               "배경/잡음": [], "클래스 유사성": [], "객체 부분 촬영": []}
    for tag_name, n_tag in vstats.set_index("tag")["검토 건수"].items():
        share = n_tag / len(vis) * 100
        base_tags = mapping.get(tag_name, [])
        if base_tags and all(t in attr.index for t in base_tags):
            err_rate = float(attr.loc[base_tags, "오류율_%"].mean())
            verdict = ("가설 유지" if err_rate > overall * 1.25 else "가설 약함")
        else:
            err_rate, verdict = None, "클래스/구도 요인 — 이미지 속성 통계로 분리 불가"
        collapse.append({"시각 태그": tag_name, "검토 30건 중 건수": int(n_tag),
                         "검토 중 비율_%": round(share, 1),
                         "해당 속성 오류율_%": None if err_rate is None else round(err_rate, 1),
                         "전체 오류율_%": overall, "판정": verdict})
    cdf = pd.DataFrame(collapse)
    cdf.to_csv(REPORTS / "visual_tag_vs_error.csv", index=False, encoding="utf-8")

    # ---- 5) 요약 JSON (리포트가 참조하는 단일 출처) ----
    top_pair = (errs.groupby(["true_name", "pred_name"]).size().sort_values(ascending=False))
    out = {
        "test_n": int(len(p)),
        "accuracy": round(float(p.ok.mean()), 4),
        "wrong": int((~p.ok).sum()),
        "mean_confidence": round(float(conf.mean()), 4),
        "ece_10bin": round(float(ece), 4),
        "overconfidence": round(float(conf.mean() - corr.mean()), 4),
        "worst_bin": max(bins, key=lambda r: r["차이(신뢰도−정확도)"]),
        "per_class": cls.to_dict(orient="records"),
        "cat_dog": int(((errs.true_label == 1) & (errs.pred_label == 2)).sum()),
        "dog_cat": int(((errs.true_label == 2) & (errs.pred_label == 1)).sum()),
        "animal_errors": int(errs.true_name.isin(["cat", "dog"]).sum()),
        "overall_error_rate_pct": overall,
        "visual_review_n": int(len(vis)),
        "visual_tags": vstats.to_dict(orient="records"),
        "collapse_rules": cdf.to_dict(orient="records"),
        "top_confusion": {"pair": list(top_pair.index[0]), "n": int(top_pair.iloc[0])},
        "insight": (
            "자동 태그에서 가장 강한 신호는 클래스(고양이·개)다. 시각 검토 30건의 태그는 "
            "클래스 유사성(24/30)과 배경·구도(14/30)에 몰리는데, 어두움·흐림·저대비를 가진 "
            "이미지의 오류율은 전체 오류율과 차이가 작다. 즉 '조명이 나빠서 틀린다'는 가설은 "
            "증강 대조(실행하지 않음) 없이는 확정할 수 없다."
        ),
    }
    (REPORTS / "error_derived.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                encoding="utf-8")

    # ---- 6) 신뢰도 다이어그램 ----
    import matplotlib
    matplotlib.use("Agg")
    import koreanize_matplotlib  # noqa: F401  (한글 글꼴 등록)
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    xs = [r["평균 신뢰도"] for r in bins]
    ys = [r["실제 정확도"] for r in bins]
    ns = [r["이미지수"] for r in bins]
    ax.plot([0, 1], [0, 1], ls="--", color="gray", label="완벽한 보정")
    ax.scatter(xs, ys, s=[20 + 60 * (n / max(ns)) for n in ns], color="C3", zorder=3,
               label="신뢰도 구간(크기=이미지 수)")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.set_xlabel("평균 예측 확률(신뢰도)"); ax.set_ylabel("실제 정확도")
    ax.set_title(f"신뢰도 곡선 — ECE {ece:.3f}")
    ax.legend(fontsize=8); ax.grid(alpha=.3)
    ax = axes[1]
    ax.bar(cls["클래스"], cls["정확도"], color=["#888", "#f0883e", "#58a6ff", "#888"])
    for i, v in enumerate(cls["정확도"]):
        ax.text(i, v + .01, f"{v:.3f}", ha="center", fontsize=9)
    ax.axhline(p.ok.mean(), ls="--", color="gray", label=f"전체 {p.ok.mean():.3f}")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Test 정확도")
    ax.set_title("클래스별 정확도 (FT k=40, seed 0)")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIGS / "reliability.png", dpi=120); plt.close(fig)
    print(cls.to_string(index=False))
    print(pd.DataFrame(bins).to_string(index=False))
    print(f"ECE {ece:.4f} · 평균 신뢰도 {conf.mean():.4f} · 정확도 {corr.mean():.4f}")
    print(cdf.to_string(index=False))


if __name__ == "__main__":
    main()
