"""R4 그림 재생성: 이미 저장된 예측 CSV·곡선 CSV 만으로 그림을 다시 그린다.

`scripts/run_timeseries.py` 는 LSTM/GRU 를 5시드 × 20에폭 이상 다시 학습한다.
그림만 고칠 때마다 학습을 반복하지 않도록, 그림 생성 경로를 이 파일로 분리했다.
(같은 데이터·같은 예측·같은 곡선에서 그리므로 숫자는 바뀌지 않는다.)

산출
- figures/ts_learning_curves.png : Train/Validation 손실 곡선 (level·delta × LSTM·GRU)
- figures/timeseries_pred.png    : 예측 vs 실제 (Test 구간)
- figures/baseline_bar.png       : 베이스라인 비교 막대 (MAE)

실행: python scripts/plot_timeseries.py
"""
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGS = ROOT / "figures"

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import koreanize_matplotlib  # noqa: E402,F401  (한글 글꼴 등록)
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["axes.unicode_minus"] = False


def main():
    curves = pd.read_csv(REPORTS / "ts_curves.csv")
    pred = pd.read_csv(REPORTS / "timeseries_predictions.csv")
    base = pd.read_csv(REPORTS / "baselines.csv")
    seed_rows = pd.read_csv(REPORTS / "rnn_seeds.csv")

    # ---- ① Train / Validation 손실 곡선 ----
    # 델타 표현은 손실 스케일이 다르므로(표준화 단위 1에 가까움) y축을 맞추지 않는다.
    panels = [("level", "LSTM"), ("level", "GRU"), ("delta", "LSTM"), ("delta", "GRU")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
    for ax, (variant, model) in zip(axes, panels):
        sub = curves[(curves.variant == variant) & (curves.model == model)]
        for _, g in sub.groupby("seed"):
            g = g.sort_values("epoch")
            ax.plot(g.epoch, g.train_mse, color="#2f81f7", alpha=.45, lw=1)
            ax.plot(g.epoch, g.val_mse, color="#f85149", alpha=.55, lw=1)
        # 5시드 평균
        mean = sub.groupby("epoch")[["train_mse", "val_mse"]].mean()
        ax.plot(mean.index, mean.train_mse, color="#2f81f7", lw=2.2)
        ax.plot(mean.index, mean.val_mse, color="#f85149", lw=2.2)
        ax.plot([], [], color="#2f81f7", label="Train MSE (굵은 선=5시드 평균)")
        ax.plot([], [], color="#f85149", label="Validation MSE (굵은 선=5시드 평균)")
        final_gap = mean.val_mse.iloc[-1] - mean.train_mse.iloc[-1]
        verdict = "High Variance" if variant == "delta" else "분포 이동 진단"
        ax.set_title(f"{model}-{variant}  (끝 Gap {final_gap:.3f} → {verdict})", fontsize=9.5)
        ax.set_xlabel("epoch"); ax.grid(alpha=.25)
        if variant == "level":
            # 레벨 표현은 손실이 1e-2~1e-1 대라 로그 축이 읽기 쉽다.
            from matplotlib.ticker import FixedLocator, FuncFormatter
            ax.set_yscale("log")
            ticks = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1]
            lo, hi = ax.get_ylim()
            ax.yaxis.set_major_locator(FixedLocator([v for v in ticks if lo * .9 <= v <= hi * 1.1]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        ax.legend(fontsize=7, loc="lower left")
    axes[0].set_ylabel("MSE (표준화 단위, log)")
    fig.suptitle("시계열 LSTM/GRU 학습 곡선 — Train/Validation (5시드)", fontsize=12)
    fig.tight_layout(); fig.savefig(FIGS / "ts_learning_curves.png", dpi=120); plt.close(fig)

    # ---- ② 예측 vs 실제 (Test 구간) ----
    dates = pd.to_datetime(pred.date)
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.plot(dates, pred.actual, color="black", lw=1.4, label="실제 (AAPL 종가)")
    ax.plot(dates, pred["lstm-delta"], color="#f0883e", lw=1.1, label="LSTM-delta (5시드 평균)")
    ax.plot(dates, pred["lstm-level"], color="#f85149", ls="--", lw=1.0,
            label="LSTM-level (분포 이동 실패)")
    ax.axhline(pred.actual.max(), color="gray", ls=":", lw=1)
    ax.plot(dates, pred["gru-delta"], color="#2f81f7", lw=1.0, alpha=.8, label="GRU-delta (5시드 평균)")
    ax.set_title("AAPL 종가 예측 vs 실제 — Test 252일 (2025-10-09 ~ 2026-10-09)")
    ax.set_ylabel("종가 (USD)"); ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=.25); fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(FIGS / "timeseries_pred.png", dpi=120); plt.close(fig)

    # ---- ③ 베이스라인 비교 막대 (MAE, 9종 + delta 2종) ----
    label = {
        "Naive y(t)=y(t-1)": "Naive", "SMA(w=5)": "SMA(5)", "SMA(w=10)": "SMA(10)",
        "SMA(w=20)": "SMA(20)", "EMA(a=0.1)": "EMA(0.1)", "EMA(a=0.3)": "EMA(0.3)",
        "EMA(a=0.5)": "EMA(0.5)", "선형회귀(시간 t)": "선형(시간)", f"선형회귀(lag 20)": "선형(lag20)",
        "LSTM (delta, 5시드 평균)": "LSTM-delta", "GRU (delta, 5시드 평균)": "GRU-delta",
        "LSTM (level, 5시드 평균)": "LSTM-level", "GRU (level, 5시드 평균)": "GRU-level",
    }
    # 선형(시간 t) 은 추세 외삽이 Test 에서 37.08 로 폭주해 그림에서 제외하고 표에만 둔다.
    keep = ["Naive y(t)=y(t-1)", "EMA(a=0.5)", f"선형회귀(lag 20)",
            "LSTM (delta, 5시드 평균)", "GRU (delta, 5시드 평균)", "LSTM (level, 5시드 평균)",
            "GRU (level, 5시드 평균)", "EMA(a=0.3)", "SMA(w=5)", "SMA(w=10)", "EMA(a=0.1)", "SMA(w=20)"]
    base = base.set_index("model").loc[keep].reset_index().sort_values("MAE", ascending=True)
    kind = {"LSTM (delta, 5시드 평균)": "deep_d", "GRU (delta, 5시드 평균)": "deep_d",
            "LSTM (level, 5시드 평균)": "deep_l", "GRU (level, 5시드 평균)": "deep_l"}
    colors = ["#3fb950" if kind.get(m) == "deep_d" else "#f85149" if kind.get(m) == "deep_l"
              else "#8b949e" for m in base.model]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    bars = ax.barh([label[m] for m in base.model], base.MAE, color=colors)
    naive = float(base.loc[base.model == "Naive y(t)=y(t-1)", "MAE"].iloc[0])
    for b_, v in zip(bars, base.MAE):
        ax.text(v + .08, b_.get_y() + b_.get_height() / 2, f"{v:.2f}", va="center", fontsize=8.5)
    ax.axvline(naive, color="black", ls="--", lw=1)
    ax.text(naive + .05, -0.9, f"최강 베이스라인 Naive {naive:.2f}", fontsize=8, va="bottom")
    ax.set_xlim(0, max(base.MAE) * 1.12)
    ax.set_xlabel("MAE (USD, 낮을수록 좋음)"); ax.set_ylabel("")
    ax.set_title("베이스라인 8종 vs LSTM/GRU — 같은 Test 252일 (막대색: 회색=베이스라인, 초록=개선, 빨강=실패)")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout(); fig.savefig(FIGS / "baseline_bar.png", dpi=120); plt.close(fig)

    print("saved:", *(str(FIGS / n) for n in ["ts_learning_curves.png", "timeseries_pred.png", "baseline_bar.png"]), sep="\n  ")


if __name__ == "__main__":
    main()
