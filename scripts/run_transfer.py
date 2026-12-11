"""R1 실행: few-shot LP vs FT 곡선 (G4 근거) + FT 테스트 예측 저장 (R2 입력).

실행: python scripts/run_transfer.py   (CPU 2코어, 수십 분)
전제: data/cifar-10-batches-py/ 와 data/resnet18-f37072fd.pth 존재.
산출: reports/fewshot.csv, reports/fewshot_curves.csv, reports/cnn_test_predictions.csv,
      figures/fewshot_curve.png, figures/cnn_learning_curves.png
"""
import pathlib
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
try:                                   # 그림 재생성(plot_transfer.py)은 torch 없이도 된다
    import torch
    import transfer as tr
except ModuleNotFoundError:            # 학습 실행 시에는 main() 에서 다시 안내한다
    torch, tr = None, None

REPORTS = ROOT / "reports"
FIGS = ROOT / "figures"
REPORTS.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)


def main():
    if tr is None:
        raise SystemExit("torch/torchvision 이 필요하다: pip install -r requirements.txt")
    t0 = time.time()
    (Xtr, ytr), (Xte, yte) = tr.load_cifar()
    print(f"[data] train pool {len(Xtr)}, test pool {len(Xte)}, classes {tr.CLASSES}", flush=True)
    net = tr.backbone()                      # 사전학습 백본 (LP 특징 추출용, 고정)
    rows, curves, preds = [], [], []
    for seed in tr.SEEDS:
        shot_idx, val_idx, test_idx = tr.splits(seed, ytr, yte)
        Xv, yv = Xtr[val_idx], ytr[val_idx]
        Xt, yt = Xte[test_idx], yte[test_idx]
        feat_va = tr.features(net, Xv)
        feat_te = tr.features(net, Xt)
        for k in tr.SHOTS:
            ids = np.concatenate([shot_idx[c][:k] for c in range(len(tr.CLASSES))])
            Xs, ys = Xtr[ids], ytr[ids]
            # ---- LP ----
            feat_s = tr.features(net, Xs)
            acc_lp, cur_lp, _ = tr.run_lp(feat_s, torch.tensor(ys), feat_va, torch.tensor(yv),
                                          feat_te, torch.tensor(yt), seed)
            rows.append({"strategy": "LP", "shots_per_class": k, "seed": seed, "test_acc": acc_lp})
            curves += [{"strategy": "LP", "k": k, "seed": seed, "epoch": e, "train_loss": a, "val_loss": b}
                       for e, (a, b) in enumerate(cur_lp)]
            print(f"[LP] k={k} seed={seed} acc={acc_lp:.3f} t={time.time()-t0:.0f}s", flush=True)
            # ---- FT ----
            acc_ft, cur_ft, prob, _ = tr.run_ft(Xs, ys, Xv, yv, Xt, yt, seed)
            rows.append({"strategy": "FT", "shots_per_class": k, "seed": seed, "test_acc": acc_ft})
            curves += [{"strategy": "FT", "k": k, "seed": seed, "epoch": e, "train_loss": a, "val_loss": b}
                       for e, (a, b) in enumerate(cur_ft)]
            print(f"[FT] k={k} seed={seed} acc={acc_ft:.3f} t={time.time()-t0:.0f}s", flush=True)
            if k == max(tr.SHOTS):
                # 오차분석(R2)용: FT 모델의 테스트 예측 (원본 CIFAR test 인덱스 포함).
                # 시드마다 다른 행이라 파일명에 시드를 넣는다 (예전에는 seed0 만 남겼다).
                pd.DataFrame({
                    "test_row": test_idx, "true_label": yt,
                    "pred_label": prob.argmax(1), "p_pred": prob.max(1),
                    "p_true": prob[np.arange(len(yt)), yt],
                }).to_csv(REPORTS / f"cnn_test_predictions_seed{seed}.csv", index=False)
                if seed == tr.SEEDS[0]:
                    preds = pd.DataFrame({
                        "test_row": test_idx, "true_label": yt,
                        "pred_label": prob.argmax(1), "p_pred": prob.max(1),
                        "p_true": prob[np.arange(len(yt)), yt],
                    })

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS / "fewshot.csv", index=False)
    curve_df = pd.DataFrame(curves)
    curve_df.to_csv(REPORTS / "fewshot_curves.csv", index=False)
    preds.to_csv(REPORTS / "cnn_test_predictions.csv", index=False)

    # 요약 (시드 평균 ± 표준편차)
    summ = df.groupby(["strategy", "shots_per_class"]).test_acc.agg(["mean", "std"]).reset_index()
    print(summ.to_string(), flush=True)

    plot_fewshot(df, summ, curve_df, shots=tuple(tr.SHOTS))
    print(f"done in {time.time()-t0:.0f}s", flush=True)


def plot_fewshot(df, summ, curves, shots=(10, 20, 40)):
    """few-shot 곡선 2장. 학습 없이 reports/fewshot*.csv 만으로 다시 그릴 수 있게 분리했다."""
    import koreanize_matplotlib  # noqa: F401  (한글 글꼴)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    colors = {"LP": "#2f81f7", "FT": "#f0883e"}
    for s in ["LP", "FT"]:
        g = summ[summ.strategy == s]
        ax.errorbar(g.shots_per_class, g["mean"], yerr=g["std"], marker="o", capsize=4,
                    color=colors[s], label=f"{s} (평균±시드 표준편차)")
    ax.set_xticks(list(shots)); ax.set_xticklabels([f"k={k}" for k in shots])
    ax.set_xlim(5, 45)
    ax.set_xlabel("클래스당 학습 장수 (k)"); ax.set_ylabel("Test 정확도")
    ax.set_title("Few-shot: Linear Probing vs Fine-tuning (CIFAR-10 4클래스, 3시드)")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    # 시드 표준편차가 크면(겹침) "우열"을 주장하지 않는다는 주석을 그림에 남긴다.
    m = summ.set_index(["strategy", "shots_per_class"])
    overlap = all(abs(m.loc[("LP", k), "mean"] - m.loc[("FT", k), "mean"])
                  < m.loc[("LP", k), "std"] + m.loc[("FT", k), "std"] for k in shots)
    if overlap:
        ax.text(.5, -.22, "전 구간 평균±표준편차가 겹침 → LP/FT 우열 결론 보류",
                transform=ax.transAxes, fontsize=9, color="#666", ha="center")
    fig.tight_layout(); fig.savefig(FIGS / "fewshot_curve.png", dpi=120); plt.close(fig)

    cft = curves[(curves.strategy == "FT") & (curves.k == max(shots))]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for _, g in cft.groupby("seed"):
        ax.plot(g.epoch, g.train_loss, color="#2f81f7", alpha=.45)
        ax.plot(g.epoch, g.val_loss, color="#f85149", alpha=.55)
    ax.plot([], [], color="#2f81f7", label="Train loss (3시드)")
    ax.plot([], [], color="#f85149", label="Validation loss (3시드)")
    ax.set_title(f"FT 학습 곡선 — Train/Validation (k={max(shots)}, 3시드)")
    ax.set_xlabel("epoch"); ax.set_ylabel("Cross-entropy"); ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGS / "cnn_learning_curves.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
