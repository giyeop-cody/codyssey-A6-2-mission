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
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import transfer as tr  # noqa: E402

REPORTS = ROOT / "reports"
FIGS = ROOT / "figures"
REPORTS.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)


def main():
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
            if k == max(tr.SHOTS) and seed == tr.SEEDS[0]:
                # 오차분석(R2)용: FT 모델의 테스트 예측 (원본 CIFAR test 인덱스 포함)
                preds = pd.DataFrame({
                    "test_row": test_idx, "true_label": yt,
                    "pred_label": prob.argmax(1), "p_pred": prob.max(1),
                    "p_true": prob[np.arange(len(yt)), yt],
                })

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS / "fewshot.csv", index=False)
    pd.DataFrame(curves).to_csv(REPORTS / "fewshot_curves.csv", index=False)
    preds.to_csv(REPORTS / "cnn_test_predictions.csv", index=False)

    # 요약 (시드 평균 ± 표준편차)
    summ = df.groupby(["strategy", "shots_per_class"]).test_acc.agg(["mean", "std"]).reset_index()
    print(summ.to_string(), flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    cjk = [f.name for f in font_manager.fontManager.ttflist if "CJK" in f.name]
    plt.rcParams["font.family"] = cjk[0] if cjk else "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(6, 4))
    for s, c in [("LP", "C0"), ("FT", "C1")]:
        g = summ[summ.strategy == s]
        ax.errorbar(g.shots_per_class, g["mean"], yerr=g["std"], marker="o", capsize=4, color=c, label=s)
    ax.set_xscale("log"); ax.set_xticks(tr.SHOTS); ax.set_xticklabels(tr.SHOTS)
    ax.set_xlabel("클래스당 학습 장수 (k)"); ax.set_ylabel("Test 정확도")
    ax.set_title("Few-shot: Linear Probing vs Fine-tuning (3시드)")
    ax.legend(); fig.tight_layout(); fig.savefig(FIGS / "fewshot_curve.png", dpi=110); plt.close(fig)

    cdf = pd.DataFrame(curves)
    cft = cdf[(cdf.strategy == "FT") & (cdf.k == max(tr.SHOTS))]
    fig, ax = plt.subplots(figsize=(6, 4))
    for _, g in cft.groupby("seed"):
        ax.plot(g.epoch, g.train_loss, color="C0", alpha=.5)
        ax.plot(g.epoch, g.val_loss, color="C3", alpha=.5)
    ax.plot([], [], color="C0", label="Train loss"); ax.plot([], [], color="C3", label="Val loss")
    ax.set_title(f"FT 학습 곡선 (k={max(tr.SHOTS)}, 3시드)"); ax.set_xlabel("epoch"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGS / "cnn_learning_curves.png", dpi=110); plt.close(fig)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
