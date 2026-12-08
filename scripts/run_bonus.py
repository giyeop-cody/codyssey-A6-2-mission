"""보너스 과제 (미션 §5) — 시계열 delta 표현에서.

1. Hyperparameter Tuning: Grid Search 대신 Random Search → Coarse-to-Fine.
   - Coarse: 넓은 범위에서 무작위 COARSE_TRIALS 회.
   - Fine  : Coarse 상위 TOP_K 설정 주변의 좁은 범위에서 FINE_TRIALS 회.
   - 선택 기준은 Validation MSE (단일 시드). Test 는 선택에 쓰지 않는다.
   - 최종 설정만 5시드로 다시 학습해 Test 를 한 번 평가하고, 같은 환경에서 다시 돌린 기본 LSTM-delta 와 비교한다.
   - 어떤 파라미터가 Validation MSE 에 가장 크게 영향을 줬는지: 순위 상관(Spearman) + 값별 산점도.
2. Attention: LSTM 의 시점별 은닉 상태에 가법 attention 을 추가 (lags 20, 60) 하고 같은 lags 의 LSTM 과 비교.
   Test 구간 평균 attention 가중치를 시점(lag)별로 그려, 모델이 어느 과거 시점을 보는지 확인한다.

실행: python scripts/run_bonus.py   (CPU 약 10~20분)
산출: reports/bonus_random_search.csv, reports/bonus_results.csv, reports/bonus_summary.json,
      figures/bonus_random_search.png, figures/bonus_attention.png
"""
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import ts_bonus as tb   # noqa: E402
import ts_data as td    # noqa: E402
import ts_models as tm  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
SEARCH_SEED = SEEDS[0]
COARSE_TRIALS, FINE_TRIALS, TOP_K = 24, 12, 3
DEFAULT = {"cell": "lstm", "hidden": 32, "lr": 1e-3, "lags": 20, "dropout": 0.0, "batch": 32, "weight_decay": 0.0}
REPORTS, FIGS = ROOT / "reports", ROOT / "figures"


class Data:
    """lags 마다 delta 윈도우를 만들고 Train 통계로 표준화. Test 인덱스는 lags 와 무관하게 같다."""

    def __init__(self):
        df = td.fetch()
        self.y = df["close"].to_numpy()
        self.tr, self.va, self.te = td.split_indices(len(self.y))
        self.cache = {}

    def get(self, lags):
        if lags not in self.cache:
            y, (tr0, tr1), (va0, va1), (te0, te1) = self.y, self.tr, self.va, self.te
            Xtr, dtr, _, _ = tm.make_delta_windows(y, tr0, tr1, lags)
            Xva, dva, _, _ = tm.make_delta_windows(y, va0, va1, lags)
            Xte, dte, base_te, idx_te = tm.make_delta_windows(y, te0, te1, lags)
            fit_vals = np.concatenate([[0.0], np.diff(y[tr0:tr1])])
            mu, sd = fit_vals.mean(), fit_vals.std()
            z = lambda a: (a - mu) / sd   # noqa: E731
            self.cache[lags] = dict(Xtr=z(Xtr), ytr=z(dtr), Xva=z(Xva), yva=z(dva), Xte=z(Xte),
                                    base_te=base_te, idx_te=idx_te, yte=y[idx_te], mu=mu, sd=sd)
        return self.cache[lags]


def train_eval(data, cfg, seed, attention=False):
    d = data.get(cfg["lags"])
    net = tb.RNNHead(cfg["cell"], cfg["hidden"], cfg["dropout"], attention=attention)
    net, trc, vac, best_ep = tb.fit(net, d["Xtr"], d["ytr"], d["Xva"], d["yva"], seed=seed, lr=cfg["lr"],
                                    weight_decay=cfg["weight_decay"], batch=cfg["batch"])
    pred = d["base_te"] + tb.predict(net, d["Xte"]) * d["sd"] + d["mu"]
    return net, float(vac[best_ep]), float(trc[best_ep]), best_ep, pred


def sample(rng, space):
    cfg = {}
    for k, (kind, a) in space.items():
        if kind == "choice":
            cfg[k] = a[rng.integers(len(a))]
        elif kind == "log":
            cfg[k] = float(np.exp(rng.uniform(np.log(a[0]), np.log(a[1]))))
        else:
            cfg[k] = float(rng.uniform(*a))
    return cfg


COARSE = {
    "cell": ("choice", ["lstm", "gru"]),
    "hidden": ("choice", [8, 16, 32, 64, 128]),
    "lr": ("log", (1e-4, 1e-2)),
    "lags": ("choice", [5, 10, 20, 40, 60]),
    "dropout": ("uniform", (0.0, 0.5)),
    "batch": ("choice", [16, 32, 64]),
    "weight_decay": ("log", (1e-6, 1e-2)),
}


def fine_space(center):
    """상위 설정 주변: 연속값은 ×/÷2 (dropout 은 ±0.1), 이산값은 이웃 값까지."""
    def near(vals, v):
        i = vals.index(v)
        return vals[max(0, i - 1): i + 2]
    return {
        "cell": ("choice", [center["cell"]]),
        "hidden": ("choice", near([8, 16, 32, 64, 128], center["hidden"])),
        "lr": ("log", (center["lr"] / 2, min(center["lr"] * 2, 3e-2))),
        "lags": ("choice", near([5, 10, 20, 40, 60], center["lags"])),
        "dropout": ("uniform", (max(0.0, center["dropout"] - 0.1), min(0.6, center["dropout"] + 0.1))),
        "batch": ("choice", near([16, 32, 64], center["batch"])),
        "weight_decay": ("log", (center["weight_decay"] / 3, center["weight_decay"] * 3)),
    }


def rank_corr(x, y):
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1]) if np.std(rx) > 0 else float("nan")


def main():
    t0 = time.time()
    data = Data()
    rng = np.random.default_rng(SEARCH_SEED)

    # ---------- 1) Random Search: Coarse → Fine ----------
    trials = []
    def run_trial(stage, cfg):
        _, vmse, tmse, ep, _ = train_eval(data, cfg, SEARCH_SEED)
        trials.append({"stage": stage, **cfg, "validation_mse": vmse, "train_mse_at_best": tmse, "best_epoch": ep})
        print(f"[{stage} {len(trials):02d}] {cfg} → Validation MSE {vmse:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    for _ in range(COARSE_TRIALS):
        run_trial("coarse", sample(rng, COARSE))
    top = pd.DataFrame(trials).nsmallest(TOP_K, "validation_mse")
    for i in range(FINE_TRIALS):
        center = top.iloc[i % TOP_K].to_dict()
        center["hidden"], center["lags"], center["batch"] = int(center["hidden"]), int(center["lags"]), int(center["batch"])
        run_trial("fine", sample(rng, fine_space(center)))
    rs = pd.DataFrame(trials)
    rs.insert(0, "trial", range(1, len(rs) + 1))
    rs.to_csv(REPORTS / "bonus_random_search.csv", index=False)
    best = rs.nsmallest(1, "validation_mse").iloc[0]
    best_cfg = {k: (int(best[k]) if k in ("hidden", "lags", "batch") else best[k]) for k in DEFAULT}
    for k in ("lr", "dropout", "weight_decay"):
        best_cfg[k] = float(best_cfg[k])

    importance = {}
    for k in ["hidden", "lr", "lags", "dropout", "batch", "weight_decay"]:
        importance[k] = rank_corr(rs[k], rs.validation_mse)
    cell_gap = rs.groupby("cell").validation_mse.median()
    importance["cell(lstm=0,gru=1)"] = rank_corr((rs.cell == "gru").astype(int), rs.validation_mse)

    # ---------- 2) 최종 비교 (5시드, 같은 Test 구간) ----------
    rows, attn_w = [], {}
    d20 = data.get(20)
    yte = d20["yte"]
    naive = tm.metrics(d20["base_te"], yte)
    rows.append({"model": "Naive y(t)=y(t-1)", "config": "-", **naive})

    def five_seeds(name, cfg, attention=False):
        preds, vm = [], []
        for s in SEEDS:
            net, vmse, _, _, p = train_eval(data, cfg, s, attention=attention)
            assert np.allclose(data.get(cfg["lags"])["yte"], yte), "Test 구간이 달라졌다"
            preds.append(p)
            vm.append(vmse)
            if attention:
                d = data.get(cfg["lags"])
                tb.predict(net, d["Xte"])
                attn_w.setdefault(name, []).append(net.last_weights.numpy().mean(0))
        per_seed = [tm.metrics(p, yte)["MAE"] for p in preds]
        m = tm.metrics(np.mean(preds, 0), yte)
        rows.append({"model": name, "config": json.dumps(cfg), **m,
                     "MAE_seed_mean": float(np.mean(per_seed)), "MAE_seed_std": float(np.std(per_seed)),
                     "seeds_beating_naive": int(sum(v < naive["MAE"] for v in per_seed)),
                     "validation_mse_mean": float(np.mean(vm)),
                     "개선율_vs_Naive(%)": tm.improvement_pct(naive["MAE"], m["MAE"])})
        print(f"[final] {name}: MAE {m['MAE']:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    five_seeds("LSTM-delta 기본 (lags 20)", DEFAULT)
    five_seeds("Random Search 최종 설정", best_cfg)
    five_seeds("LSTM+Attention (lags 20)", DEFAULT, attention=True)
    long = {**DEFAULT, "lags": 60}
    five_seeds("LSTM-delta (lags 60)", long)
    five_seeds("LSTM+Attention (lags 60)", long, attention=True)
    res = pd.DataFrame(rows)
    res.to_csv(REPORTS / "bonus_results.csv", index=False)

    summary = {"coarse_trials": COARSE_TRIALS, "fine_trials": FINE_TRIALS, "top_k": TOP_K, "search_seed": SEARCH_SEED,
               "final_seeds": SEEDS, "best_config": best_cfg, "best_validation_mse": float(best.validation_mse),
               "spearman_param_vs_validation_mse": importance,
               "median_validation_mse_by_cell": cell_gap.to_dict(),
               "attention_mean_weights_by_lag": {k: np.mean(v, 0).round(4).tolist() for k, v in attn_w.items()},
               "elapsed_sec": round(time.time() - t0)}
    (REPORTS / "bonus_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(res.to_string())

    # ---------- 3) 그림 ----------
    import make_figures
    plt = make_figures._plt()
    params = ["lr", "hidden", "lags", "dropout", "weight_decay", "batch", "cell"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, k in zip(axes.ravel(), params):
        for stage, c in [("coarse", "C0"), ("fine", "C1")]:
            s = rs[rs.stage == stage]
            x = (s.cell == "gru").astype(int) if k == "cell" else s[k]
            ax.scatter(x, s.validation_mse, c=c, label=stage, alpha=.75)
        bx = int(best.cell == "gru") if k == "cell" else best[k]
        ax.scatter([bx], [best.validation_mse], marker="*", s=220, c="red", label="최종 선택", zorder=5)
        if k in ("lr", "weight_decay"):
            ax.set_xscale("log")
        if k == "cell":
            ax.set_xticks([0, 1]); ax.set_xticklabels(["LSTM", "GRU"])
        name = "cell(lstm=0,gru=1)" if k == "cell" else k
        ax.set_title(f"{k}  (Spearman ρ={importance[name]:+.2f})", fontsize=10)
        ax.set_ylabel("Validation MSE")
    axes[0, 0].legend(fontsize=8)
    ax = axes.ravel()[-1]
    imp = pd.Series(importance).abs().sort_values()
    ax.barh(imp.index, imp.values, color="C2")
    ax.set_title("|Spearman ρ| — Validation MSE 와의 순위 상관", fontsize=10)
    fig.suptitle(f"Random Search Coarse({COARSE_TRIALS})→Fine({FINE_TRIALS}) — LSTM/GRU delta 표현", fontsize=12)
    fig.tight_layout(); fig.savefig(FIGS / "bonus_random_search.png", dpi=110); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for ax, (name, ws) in zip(axes, attn_w.items()):
        w = np.mean(ws, 0)
        lags = len(w)
        ax.bar(np.arange(-lags, 0), w, color="C4")
        ax.axhline(1 / lags, color="k", ls=":", label="균등 가중치 1/T")
        ax.set_xlabel("입력 시점 (−1 = 예측 직전 날)"); ax.set_ylabel("평균 attention 가중치 (Test)")
        ax.set_title(name); ax.legend()
    fig.tight_layout(); fig.savefig(FIGS / "bonus_attention.png", dpi=110); plt.close(fig)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
