"""R3·R4·R5 실행: 데이터 → 누수 검사 → 베이스라인 → LSTM/GRU 두 표현(level, delta) × 5시드.

실행: python scripts/run_timeseries.py   (CPU, 약 3~5분)
산출: reports/baselines.csv, reports/rnn_seeds.csv, reports/ts_curves.csv,
      reports/timeseries_summary.json, figures/timeseries_pred.png,
      figures/baseline_bar.png, figures/ts_learning_curves.png

표현 두 가지를 모두 보고한다.
- level : 입력·target 모두 가격 레벨 (1차 시도, 분포 이동에 취약 — 진단 대상)
- delta : 입력 = 일간 변화량, target = Δy, 예측 = y(t−1) + Δ̂  (개선 적용)
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import leakcheck as lk            # noqa: E402
import ts_data as td              # noqa: E402
import ts_models as tm            # noqa: E402

LAGS = 20
SEEDS = [0, 1, 2, 3, 4]
REPORTS = ROOT / "reports"
FIGS = ROOT / "figures"
REPORTS.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)


def run_variant(variant, y, dates, tr, va, te):
    """variant ∈ {'level','delta'}. 정규화 통계는 train 구간에서만 계산."""
    (tr0, tr1), (va0, va1), (te0, te1) = tr, va, te
    if variant == "level":
        Xtr, ytr, _ = td.make_windows(y, tr0, tr1, LAGS)
        Xva, yva, _ = td.make_windows(y, va0, va1, LAGS)
        Xte, yte, idx_te = td.make_windows(y, te0, te1, LAGS)
        base_te = np.zeros_like(yte)
        fit_vals = y[tr0:tr1]
        scale = lambda X, t: ((X - mu) / sd, (t - mu) / sd)      # noqa: E731
        inv = lambda p, _b: p * sd + mu                          # noqa: E731
    else:
        Xtr, dtr, _, _ = tm.make_delta_windows(y, tr0, tr1, LAGS)
        Xva, dva, _, _ = tm.make_delta_windows(y, va0, va1, LAGS)
        Xte, dte, base_te, idx_te = tm.make_delta_windows(y, te0, te1, LAGS)
        yte = y[idx_te]
        ytr, yva = dtr, dva
        fit_vals = np.concatenate([[0.0], np.diff(y[tr0:tr1])])  # 변화량 통계 (train 구간만)
        scale = lambda X, t: ((X - mu) / sd, (t - mu) / sd)      # noqa: E731
        inv = lambda p, b: b + p * sd + mu                       # noqa: E731
    mu, sd = fit_vals.mean(), fit_vals.std()
    # 레벨 표현은 mu, sd 가 가격 통계; 델타 표현은 변화량 통계. 입력·target 에 같은 통계 사용.
    nXtr, nytr = scale(Xtr, ytr)
    nXva, nyva = scale(Xva, yva)
    nXte, _ = scale(Xte, yte if variant == "level" else dte)
    out = {}
    for kind in ["lstm", "gru"]:
        ps, seed_rows, curves = [], [], []
        for s in SEEDS:
            net, trc, vac, best_ep = tm.train_rnn(kind, nXtr, nytr, nXva, nyva, seed=s)
            p_std = tm.predict_rnn(net, nXte)
            p = inv(p_std, base_te)
            ps.append(p)
            seed_rows.append({"variant": variant, "model": kind.upper(), "seed": s,
                              "best_epoch": best_ep, **tm.metrics(p, yte)})
            curves += [{"variant": variant, "model": kind.upper(), "seed": s, "epoch": e,
                        "train_mse": a, "val_mse": b} for e, (a, b) in enumerate(zip(trc, vac))]
        out[kind.upper()] = {"preds": np.stack(ps), "seed_rows": seed_rows, "curves": curves, "yte": yte}
    return out


def main():
    df = td.fetch()
    y = df["close"].to_numpy()
    dates = pd.to_datetime(df["date"]).to_numpy()
    n = len(y)
    tr, va, te = td.split_indices(n)
    train_idx = np.arange(tr[0], tr[1])
    val_idx = np.arange(va[0], va[1])
    test_idx = np.arange(te[0], te[1])

    # ----- 1) 누수 검사 (정상 설정에서 PASS 해야 한다) -----
    _, _, idx_te = td.make_windows(y, te[0], te[1], LAGS)
    win_idx = np.stack([idx_te - LAGS + k for k in range(LAGS)], 1)
    feats = {
        "lag1": lambda s: np.concatenate([[np.nan], s[:-1]]),
        "sma5": lambda s: pd.Series(s).shift(1).rolling(5).mean().to_numpy(),
    }
    leak = lk.run_all(train_idx, val_idx, test_idx, scaler_fit_idx=train_idx,
                      window_idx_matrix=win_idx, window_targets=idx_te,
                      feature_fns=feats, series=y)

    # ----- 2) 베이스라인 (동일 Test 구간 idx_te) -----
    base = {
        "Naive y(t)=y(t-1)": tm.naive(y, idx_te),
        "SMA(w=5)": tm.sma(y, idx_te, 5),
        "SMA(w=10)": tm.sma(y, idx_te, 10),
        "SMA(w=20)": tm.sma(y, idx_te, 20),
        "EMA(a=0.1)": tm.ema(y, idx_te, 0.1),
        "EMA(a=0.3)": tm.ema(y, idx_te, 0.3),
        "EMA(a=0.5)": tm.ema(y, idx_te, 0.5),
        "선형회귀(시간 t)": tm.linear_time(y, train_idx, idx_te),
        f"선형회귀(lag {LAGS})": tm.linear_lag(y, train_idx, idx_te, LAGS),
    }
    yte = y[idx_te]
    rows = [{"model": k, "kind": "baseline", **tm.metrics(p, yte)} for k, p in base.items()]

    # ----- 3) 딥러닝: 두 표현 × LSTM/GRU × 5시드 -----
    all_seed, all_curves, preds = [], [], {}
    for variant in ["level", "delta"]:
        res = run_variant(variant, y, dates, tr, va, te)
        for kind, r in res.items():
            key = f"{kind.lower()}-{variant}"
            preds[key] = r["preds"]
            all_seed += r["seed_rows"]
            all_curves += r["curves"]
            rows.append({"model": f"{kind} ({variant}, 5시드 평균)", "kind": "deep",
                         **tm.metrics(r["preds"].mean(0), yte)})
            assert np.allclose(r["yte"], yte), "Test 정답이 베이스라인과 다르다"

    table = pd.DataFrame(rows)
    best_base_mae = table.loc[table.kind == "baseline", "MAE"].min()
    best_base_name = table.loc[table.kind == "baseline"].sort_values("MAE").iloc[0]["model"]
    table["개선율_vs_최강베이스라인(%)"] = [
        round(tm.improvement_pct(best_base_mae, m), 2) if k == "deep" else np.nan
        for m, k in zip(table.MAE, table.kind)]
    table.to_csv(REPORTS / "baselines.csv", index=False, encoding="utf-8")
    pd.DataFrame(all_seed).to_csv(REPORTS / "rnn_seeds.csv", index=False)
    pd.DataFrame(all_curves).to_csv(REPORTS / "ts_curves.csv", index=False)

    import hashlib
    forecasts = pd.DataFrame({"date": dates[idx_te], "actual": yte,
                              **{name: values.mean(0) for name, values in preds.items()}})
    forecasts.to_csv(REPORTS / "timeseries_predictions.csv", index=False)

    # 개선율의 불확실성: 같은 Test 구간의 절대오차 차이를 부트스트랩으로 본다.
    rng_b = np.random.default_rng(0)
    naive_pred = base["Naive y(t)=y(t-1)"]
    sig = []
    for name in ("lstm-delta", "gru-delta"):
        diff = (np.abs(yte - forecasts[name].to_numpy()) - np.abs(yte - naive_pred))[1:]
        bs = np.array([rng_b.choice(diff, len(diff), replace=True).mean() for _ in range(5000)])
        sig.append({"model": name, "mean_diff": float(diff.mean()),
                    "ci95_low": float(np.percentile(bs, 2.5)), "ci95_high": float(np.percentile(bs, 97.5)),
                    "n_test": int(len(diff)), "bootstrap": 5000, "seed": 0,
                    "note": "absolute error diff (model - naive), negative = model better"})
    pd.DataFrame(sig).to_csv(REPORTS / "timeseries_significance.csv", index=False)
    summary = {
        "data_sha256": hashlib.sha256(td.DATA.read_bytes()).hexdigest(),
        "ticker": td.TICKER, "first_date": str(df.date.iloc[0].date()),
        "last_date": str(df.date.iloc[-1].date()), "source": "yfinance auto_adjust=True cached daily close",
        "n_obs": int(n), "split_sizes": [len(train_idx), len(val_idx), len(test_idx)],
        "lags": LAGS, "best_baseline": best_base_name, "best_baseline_MAE": float(best_base_mae),
        "leakcheck": leak, "seeds": SEEDS,
        "train_price_range": [float(y[train_idx].min()), float(y[train_idx].max())],
        "test_frac_above_train_max": float(np.mean(y[test_idx] > y[train_idx].max())),
    }
    (REPORTS / "timeseries_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(table.to_string())
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # ----- 4) 그림 (한글 글꼴 지정) -----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    candidates = ["Arial Unicode MS", "Noto Sans CJK JP", "Noto Sans CJK KR", "NanumGothic", "DejaVu Sans"]
    plt.rcParams["font.family"] = [name for name in candidates if name in available]
    plt.rcParams["axes.unicode_minus"] = False

    d_te = dates[idx_te]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(d_te, yte, label="실제", color="black", lw=1.2)
    ax.plot(d_te, base["Naive y(t)=y(t-1)"], label="Naive", alpha=.7)
    ax.plot(d_te, preds["lstm-delta"].mean(0), label="LSTM-delta (5시드 평균)", alpha=.9)
    ax.plot(d_te, preds["gru-delta"].mean(0), label="GRU-delta (5시드 평균)", alpha=.9)
    ax.plot(d_te, preds["lstm-level"].mean(0), label="LSTM-level", ls="--", alpha=.6)
    ax.set_title("AAPL 종가: 예측 vs 실제 (Test 구간)")
    ax.legend(fontsize=8); fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(FIGS / "timeseries_pred.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(table["model"], table["MAE"], color=["#999" if k == "baseline" else "#4a7" for k in table.kind])
    ax.invert_yaxis(); ax.set_xlabel("MAE (USD, 낮을수록 좋음)")
    ax.set_title("베이스라인 vs 딥러닝 (Test)")
    fig.tight_layout(); fig.savefig(FIGS / "baseline_bar.png", dpi=110); plt.close(fig)

    cdf = pd.DataFrame(all_curves)
    keys = [("LSTM", "level"), ("GRU", "level"), ("LSTM", "delta"), ("GRU", "delta")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=False)
    for ax, (kind, var) in zip(axes, keys):
        sub = cdf[(cdf.model == kind) & (cdf.variant == var)]
        for _, g in sub.groupby("seed"):
            ax.plot(g.epoch, g.train_mse, color="C0", alpha=.35)
            ax.plot(g.epoch, g.val_mse, color="C3", alpha=.35)
        ax.plot([], [], color="C0", label="Train MSE"); ax.plot([], [], color="C3", label="Val MSE")
        ax.set_title(f"{kind}-{var}", fontsize=10); ax.set_xlabel("epoch"); ax.set_yscale("log"); ax.legend(fontsize=7)
    axes[0].set_ylabel("MSE (표준화, log)")
    fig.tight_layout(); fig.savefig(FIGS / "ts_learning_curves.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
