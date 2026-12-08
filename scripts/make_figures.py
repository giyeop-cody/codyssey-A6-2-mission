"""필수 시각화 4종(+보조 그림)을 **저장된 실측 CSV** 에서 다시 그린다 (재학습 없음).

미션 §8 '필수 시각화 그래프 가이드'에 맞춘다.
  1. Train/Validation Loss 곡선   : X=Epoch, Y=Loss, 두 곡선 오버레이   → ts_learning_curves.png, cnn_learning_curves.png
  2. 예측 vs 실제 (시계열)        : X=시간, Y=값, 실제(파란선)+예측(빨간선) → timeseries_pred.png
  3. 베이스라인 비교 막대그래프    : X=모델명, Y=MAE/RMSE                    → baseline_bar.png
  4. 오분류 이미지 갤러리          : 태그별로 그룹화                          → error_gallery.png
용어는 Train / Validation / Test 로 통일한다 (미션 §7).

입력: reports/ts_curves.csv, reports/fewshot_curves.csv, reports/timeseries_predictions.csv,
      reports/baselines.csv, reports/errors.csv (+ reports/human-review/review_sheet.csv 가 채워져 있으면 사람 태그 우선)
갤러리만 CIFAR-10 원본(data/cifar-10-batches-py)이 필요하다. 없으면 갤러리만 건너뛴다.

실행: python scripts/make_figures.py            (전체)
      python scripts/make_figures.py gallery    (갤러리만)
"""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import error_tags as et  # noqa: E402

REPORTS = ROOT / "reports"
FIGS = ROOT / "figures"
ACTUAL, PRED = "tab:blue", "tab:red"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    candidates = ["Arial Unicode MS", "Apple SD Gothic Neo", "Malgun Gothic", "Noto Sans CJK KR",
                  "Noto Sans CJK JP", "NanumGothic", "DejaVu Sans"]
    plt.rcParams["font.family"] = [n for n in candidates if n in available] or ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def ts_learning_curves(plt):
    cdf = pd.read_csv(REPORTS / "ts_curves.csv")
    keys = [("LSTM", "level"), ("GRU", "level"), ("LSTM", "delta"), ("GRU", "delta")]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (kind, var) in zip(axes, keys):
        sub = cdf[(cdf.model == kind) & (cdf.variant == var)]
        for _, g in sub.groupby("seed"):
            ax.plot(g.epoch, g.train_mse, color="C0", alpha=.4)
            ax.plot(g.epoch, g.validation_mse, color="C3", alpha=.4)
            b = g.loc[g.validation_mse.idxmin()]
            ax.plot(b.epoch, b.validation_mse, "k.", ms=6)
        ax.plot([], [], color="C0", label="Train MSE")
        ax.plot([], [], color="C3", label="Validation MSE")
        ax.plot([], [], "k.", label="Validation 최저(복원 시점)")
        ax.set_title(f"{kind}-{var} (5시드)", fontsize=10)
        ax.set_xlabel("Epoch")
        if var == "level":
            ax.set_yscale("log")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("MSE (Train 통계로 표준화)")
    fig.suptitle("시계열 Train/Validation Loss 곡선 — level은 log 축, delta는 선형 축", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGS / "ts_learning_curves.png", dpi=110)
    plt.close(fig)


def cnn_learning_curves(plt):
    cdf = pd.read_csv(REPORTS / "fewshot_curves.csv")
    k = cdf.k.max()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, strat, name in zip(axes, ["LP", "FT"], ["Linear Probing", "Fine-tuning"]):
        sub = cdf[(cdf.strategy == strat) & (cdf.k == k)]
        for _, g in sub.groupby("seed"):
            ax.plot(g.epoch, g.train_loss, color="C0", alpha=.5)
            ax.plot(g.epoch, g.validation_loss, color="C3", alpha=.5)
            b = g.loc[g.validation_loss.idxmin()]
            ax.plot(b.epoch, b.validation_loss, "k.", ms=7)
        ax.plot([], [], color="C0", label="Train loss")
        ax.plot([], [], color="C3", label="Validation loss")
        ax.plot([], [], "k.", label="Validation 최저")
        ax.set_title(f"{name} (k={k}, 3시드)")
        ax.set_xlabel("Epoch")
        ax.legend()
    axes[0].set_ylabel("Cross-entropy loss")
    fig.tight_layout()
    fig.savefig(FIGS / "cnn_learning_curves.png", dpi=110)
    plt.close(fig)


def timeseries_pred(plt):
    p = pd.read_csv(REPORTS / "timeseries_predictions.csv", parse_dates=["date"])
    panels = [("lstm-delta", "LSTM-delta (5시드 평균) — 개선 적용"), ("gru-delta", "GRU-delta (5시드 평균)"),
              ("lstm-level", "LSTM-level (5시드 평균) — 1차 시도"), ("gru-level", "GRU-level (5시드 평균)")]
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex=True, sharey=True)
    for ax, (col, title) in zip(axes.ravel(), panels):
        ax.plot(p.date, p.actual, color=ACTUAL, lw=1.3, label="실제값")
        ax.plot(p.date, p[col], color=PRED, lw=1.1, label="예측값")
        mae = np.mean(np.abs(p[col] - p.actual))
        ax.set_title(f"{title}  ·  MAE {mae:.3f}", fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
        ax.set_ylabel("종가 (USD)")
    for ax in axes[1]:
        ax.set_xlabel("날짜 (Test 구간)")
    fig.suptitle("AAPL 종가: 예측 vs 실제 (Test 구간, 실제=파란선 · 예측=빨간선)", fontsize=12)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIGS / "timeseries_pred.png", dpi=110)
    plt.close(fig)


def baseline_bar(plt):
    t = pd.read_csv(REPORTS / "baselines.csv")
    x = np.arange(len(t))
    w = 0.4
    fig, ax = plt.subplots(figsize=(14, 5.5))
    colors = ["#9e9e9e" if k == "baseline" else "#2e8b57" for k in t.kind]
    b1 = ax.bar(x - w / 2, t.MAE, w, color=colors, edgecolor="black", label="MAE")
    b2 = ax.bar(x + w / 2, t.RMSE, w, color=colors, edgecolor="black", hatch="//", label="RMSE")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height(), f"{r.get_height():.2f}",
                    ha="center", va="bottom", fontsize=7, rotation=90)
    best = t[t.kind == "baseline"].MAE.min()
    ax.axhline(best, color="k", ls=":", lw=1, label=f"최강 베이스라인 MAE ({best:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(t.model, rotation=35, ha="right", fontsize=9)
    ax.set_xlabel("모델 (회색=베이스라인, 초록=딥러닝)")
    ax.set_ylabel("오차 (USD, 낮을수록 좋음)")
    ax.set_title("베이스라인 vs 딥러닝 — 동일 Test 구간 MAE / RMSE")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "baseline_bar.png", dpi=110)
    plt.close(fig)


def error_gallery(plt, per_group: int = 6):
    try:
        import transfer as tr
        (_, _), (Xte, _) = tr.load_cifar()
    except (FileNotFoundError, OSError) as exc:
        print(f"[gallery] CIFAR-10 원본이 없어 건너뜀: {exc}")
        return
    errs, source = et.final_categories()
    if (errs.category_source == "사람 검토").any():      # 사람이 본 행만 갤러리에 (자동·사람 태그를 섞지 않는다)
        errs = errs[errs.category_source == "사람 검토"]
        source = f"사람 검토 {len(errs)}건"
    groups = [c for c in et.CATEGORIES + [et.UNCLASSIFIED] if (errs.category == c).any()]
    fig, axes = plt.subplots(len(groups), per_group + 1, figsize=(1.75 * (per_group + 1), 2.0 * len(groups)),
                             gridspec_kw={"width_ratios": [1.6] + [1] * per_group})
    axes = np.atleast_2d(axes)
    for row, cat in zip(axes, groups):
        sub = errs[errs.category == cat].sort_values("p_pred", ascending=False)
        for ax in row:
            ax.axis("off")
        row[0].text(0.0, 0.5, f"{cat}\n{len(sub)}건 ({100 * len(sub) / len(errs):.1f}%)",
                    fontsize=10, fontweight="bold", va="center", ha="left", transform=row[0].transAxes)
        for ax, (_, r) in zip(row[1:], sub.head(per_group).iterrows()):
            ax.imshow(Xte[int(r.test_row)], interpolation="nearest")
            ax.set_title(f"#{int(r.test_row)} {r.true_name}→{r.pred_name}\n신뢰도 {r.p_pred:.2f}", fontsize=7)
    fig.suptitle(f"오분류 이미지 갤러리 — 실패 원인 태그별 그룹 (태그 출처: {source})", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGS / "error_gallery.png", dpi=120)
    plt.close(fig)


def main(which=None):
    FIGS.mkdir(exist_ok=True)
    plt = _plt()
    jobs = {"ts_curves": ts_learning_curves, "cnn_curves": cnn_learning_curves,
            "pred": timeseries_pred, "bar": baseline_bar, "gallery": error_gallery}
    for name, fn in jobs.items():
        if which in (None, name):
            fn(plt)
    print("figures written:", which or "all")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
