"""R5 확장: 같은 AAPL 데이터에서 누수 4종을 **일부러 심어** MAE 변화를 측정한다.

목적
- `src/leakcheck.py` 는 위반을 '탐지'하지만, 탐지기가 잡는 위반이 성능을 얼마나
  왜곡하는지는 별개다. 이 스크립트는 같은 데이터·같은 Test 구간에서 누수를 심은
  파이프라인과 올바른 파이프라인의 MAE 를 나란히 잰다.
- 결과가 "누수 = 성능 상승" 으로 나오지 않아도 그대로 보고한다. 누수의 위험은
  성능을 좋게 보이게 하는 것뿐 아니라, 보고하는 숫자 자체를 믿을 수 없게 만드는 것이다.

실행: python scripts/run_leakage_demo.py   (numpy 만 필요, 수 초)
산출: reports/leakage_demo.csv, reports/leakage_demo.json
"""
import hashlib
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import leakcheck as lk  # noqa: E402
import ts_baselines as tb  # noqa: E402
import ts_data as td  # noqa: E402

REPORTS = ROOT / "reports"
LAGS = 20


def metrics(p, t):
    e = p - t
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "MAPE": float(np.mean(np.abs(e) / t) * 100)}


def ridge_lag(y, train_idx, pred_idx, lags=LAGS, lam=1.0):
    """표준화 + ridge 로 lag 피처 선형회귀. 계수는 train 에서만 추정한다."""
    tr = train_idx[train_idx >= lags]
    Xtr = np.stack([y[i - lags:i] for i in tr])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Z = np.hstack([(Xtr - mu) / sd, np.ones((len(Xtr), 1))])
    ytr = y[tr]
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    coef = np.linalg.solve(A, Z.T @ ytr)
    Xp = np.stack([y[i - lags:i] for i in pred_idx])
    Zp = np.hstack([(Xp - mu) / sd, np.ones((len(Xp), 1))])
    return Zp @ coef


def main():
    df = td.fetch()
    y = df["close"].to_numpy()
    n = len(y)
    (a, b), (c, d), (e, f) = td.split_indices(n)
    tr, va, te = np.arange(a, b), np.arange(c, d), np.arange(e, f)
    train_all = np.arange(0, b)              # 모델 학습(선택 포함)에 쓰는 구간: train+validation
    yte = y[te]
    rows = []

    # ---- (0) 올바른 파이프라인: 시간순 분할 + train 통계 + 과거 윈도우 ----
    ok_pred = ridge_lag(y, train_all, te)
    ok = metrics(ok_pred, yte)
    rows.append({"scenario": "정상(시간순 분할·train-only 표준화·과거 윈도우)",
                 "leak": "없음", "is_valid": True, **ok})
    # 누수 검사기가 이 설정을 통과하는지 매 실행마다 확인한다.
    win_idx = np.stack([te - LAGS + k for k in range(LAGS)], 1)
    lk.run_all(tr, va, te, scaler_fit_idx=train_all,
               window_idx_matrix=win_idx, window_targets=te,
               feature_fns={"lag1": lambda s: np.concatenate([[np.nan], s[:-1]])}, series=y)

    # ---- (1) 셔플 분할: 미래 날짜가 train 으로 유입 ----
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    shuffled_train = np.sort(perm[:b])
    leak_pred = ridge_lag(y, shuffled_train, te)
    m = metrics(leak_pred, yte)
    rows.append({"scenario": "셔플 분할(미래가 train 에 섞임)", "leak": "체크 1 위반",
                 "is_valid": False, **m})
    try:
        lk.check_split_order(shuffled_train, va, te)
        detected = False
    except AssertionError:
        detected = True

    # ---- (2) 전체 구간 fit 표준화: Test 평균·표준편차가 학습에 사용됨 ----
    mu_all, sd_all = y.mean(), y.std()
    zn = (y - mu_all) / sd_all
    leak_pred = ridge_lag_on_scaled(zn, train_all, te) * sd_all + mu_all
    m = metrics(leak_pred, yte)
    rows.append({"scenario": "전체 구간 fit 표준화(Test 통계 유입)", "leak": "체크 2 위반",
                 "is_valid": False, **m})
    try:
        lk.check_scaler_fit_range(np.arange(n), tr)
        detected_scaler = False
    except AssertionError:
        detected_scaler = True

    # ---- (3) look-ahead 윈도우: 입력에 target 당일 값 포함 ----
    Xp = np.stack([y[i - LAGS + 1:i + 1] for i in te])     # i 포함
    mu, sd = Xp.mean(0), Xp.std(0) + 1e-9
    ytr = y[train_all[train_all >= LAGS]]
    Xtr = np.stack([y[i - LAGS + 1:i + 1] for i in train_all[train_all >= LAGS]])
    Z = np.hstack([(Xtr - mu) / sd, np.ones((len(Xtr), 1))])
    coef = np.linalg.solve(Z.T @ Z + 1.0 * np.eye(Z.shape[1]), Z.T @ ytr)
    leak_pred = np.hstack([(Xp - mu) / sd, np.ones((len(Xp), 1))]) @ coef
    m = metrics(leak_pred, yte)
    rows.append({"scenario": "look-ahead 윈도우(정답 당일 입력)", "leak": "체크 3 위반",
                 "is_valid": False, **m})
    try:
        bad_idx = win_idx.copy()
        bad_idx[:, -1] = te
        lk.check_windows_no_lookahead(bad_idx, te)
        detected_window = False
    except AssertionError:
        detected_window = True

    # ---- (3b) delta 표현 + look-ahead: 입력의 마지막 값이 곧 target(Δ_i) ----
    # 레벨 표현에서는 추세 때문에 "늪"이 성능을 가리는 경우가 있다. delta 표현은
    # 정상 범위가 좁아, 정답을 입력에 넣으면 즉시 압도적인 MAE 개선이 보인다.
    D = np.concatenate([[0.0], np.diff(y)])
    tr_d = train_all[train_all >= LAGS + 1]
    def _ridge(cols_tr, target_tr, cols_pr, lam=1.0):
        Xtr = np.asarray(cols_tr, dtype=float)
        Z = np.hstack([Xtr, np.ones((len(Xtr), 1))])
        coef = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ target_tr)
        Xp = np.asarray(cols_pr, dtype=float)
        return np.hstack([Xp, np.ones((len(Xp), 1))]) @ coef
    # 정상 delta: 입력 D[i-lags..i-1] → target D[i]
    ok_d = _ridge([D[i - LAGS:i] for i in tr_d], D[tr_d], [D[i - LAGS:i] for i in te])
    pred_d_ok = y[te - 1] + ok_d
    # 누수 delta: 입력 D[i-lags+1..i] (마지막 값이 target) → target D[i]
    leak_d = _ridge([D[i - LAGS + 1:i + 1] for i in tr_d], D[tr_d], [D[i - LAGS + 1:i + 1] for i in te])
    pred_d_leak = y[te - 1] + leak_d
    rows.append({"scenario": "delta + look-ahead(정답 Δ 포함)", "leak": "체크 3 위반",
                 "is_valid": False, **metrics(pred_d_leak, yte)})
    # delta 정상 버전도 비교 참고로 남긴다 (분할·표준화는 정상)
    rows.append({"scenario": "delta 표현 정상(참고)", "leak": "없음", "is_valid": True,
                 **metrics(pred_d_ok, yte)})

    # ---- (4) 중심 이동평균 피처: t 이후 값을 평균에 포함 ----
    centered = lambda s: pd.Series(s).rolling(5, center=True).mean().to_numpy()  # noqa: E731
    feat = centered(y)
    ok_rows = ~np.isnan(feat[te])
    # 피처 하나로 target 을 예측하는 1차원 회귀 (train 계수)
    tr_rows = train_all[train_all >= 4]
    m1, s1 = np.nanmean(feat[tr_rows]), np.nanstd(feat[tr_rows]) + 1e-9
    f_tr = ((feat[tr_rows] - m1) / s1)
    coef1 = np.polyfit(f_tr, y[tr_rows], 1)
    f_te = (feat[te][ok_rows] - m1) / s1
    leak_pred = np.polyval(coef1, f_te)
    m = metrics(leak_pred, yte[ok_rows])
    rows.append({"scenario": "중심 이동평균 피처(미래 값 평균)", "leak": "체크 4 위반",
                 "is_valid": False, **m})
    try:
        lk.check_features_causal({"centered_ma5": centered}, y)
        detected_feature = False
    except AssertionError:
        detected_feature = True

    table = pd.DataFrame(rows)
    table = table.drop_duplicates("scenario").reset_index(drop=True)
    base_mae = float(table.loc[table.scenario.str.startswith("정상"), "MAE"].iloc[0])
    table["MAE_변화율_%"] = [
        round((base_mae - m) / base_mae * 100, 2) if not sc.startswith("정상") else "-"
        for m, sc in zip(table.MAE, table.scenario)]
    table.to_csv(REPORTS / "leakage_demo.csv", index=False, encoding="utf-8")

    summary = {
        "data_sha256": hashlib.sha256(td.DATA.read_bytes()).hexdigest(),
        "test_window": {"n": int(len(te)), "first_date": str(df.date.iloc[e].date()),
                        "last_date": str(df.date.iloc[-1].date())},
        "split_sizes": {"train": int(b), "validation": int(d - c), "test": int(len(te))},
        "model": f"표준화+ridge(lag {LAGS}, lambda 1.0) — 계수는 각 시나리오의 train 으로만 추정",
        "baseline_mae": base_mae,
        "detected_by_leakcheck": {"split_order": detected, "scaler_fit_range": detected_scaler,
                                  "window_lookahead": detected_window, "feature_causal": detected_feature},
        "note": "변화율 = (정상 MAE − 누수 MAE) / 정상 MAE × 100. 양수면 누수 시나리오가 더 좋아 보인다는 뜻이다.",
    }
    (REPORTS / "leakage_demo.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print(table.to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def ridge_lag_on_scaled(z, train_idx, pred_idx, lags=LAGS, lam=1.0):
    """이미 전체 구간 통계로 정규화된 시계열에 ridge 적용 (누수 시나리오 2 전용)."""
    tr = train_idx[train_idx >= lags]
    Xtr = np.stack([z[i - lags:i] for i in tr])
    Z = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    coef = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ z[tr])
    Xp = np.stack([z[i - lags:i] for i in pred_idx])
    return np.hstack([Xp, np.ones((len(Xp), 1))]) @ coef


if __name__ == "__main__":
    main()
