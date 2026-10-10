"""시계열 베이스라인(R3) 과 LSTM/GRU(R3·R4).

- 모든 모델은 동일한 Test 구간 인덱스에서 평가한다.
- 베이스라인은 y 전체 시계열을 쓰되 target 시점 i 의 예측에는 y[<i] 만 쓴다.
- 딥러닝 모델은 train 통계로 정규화하고 val 손실로 early stopping 한다.
"""
from __future__ import annotations

import numpy as np


# ---------- 평가 지표 ----------
def metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    e = pred - target
    assert np.all(target != 0), "MAPE 정의: target 0 이 있으면 안 된다"
    return {
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "MAPE": float(np.mean(np.abs(e) / np.abs(target)) * 100),
    }


def improvement_pct(base_mae: float, model_mae: float) -> float:
    """개선율 = (base − model) / base × 100. 양수면 모델이 더 낫다."""
    return (base_mae - model_mae) / base_mae * 100


# ---------- 베이스라인 ----------
def naive(y, idx):
    return y[idx - 1]


def sma(y, idx, w):
    return np.array([y[i - w:i].mean() for i in idx])


def ema(y, idx, alpha):
    e = np.zeros(len(y))
    e[0] = y[0]
    for i in range(1, len(y)):
        e[i] = alpha * y[i - 1] + (1 - alpha) * e[i - 1]
    return e[idx]


def linear_time(y, train_idx, idx):
    """시간 인덱스에 대한 선형 추세. 계수는 train 구간에서만 추정."""
    t = np.arange(len(y), dtype=float)
    A = np.stack([t[train_idx], np.ones(len(train_idx))], 1)
    coef = np.linalg.lstsq(A, y[train_idx], rcond=None)[0]
    return np.stack([t[idx], np.ones(len(idx))], 1) @ coef


def linear_lag(y, train_idx, idx, lags):
    """지연값(lag) 피처 선형회귀. 계수는 train 구간 target 으로만 추정."""
    tr = train_idx[train_idx >= lags]          # 앞 lags 개는 입력이 부족해 학습에서 뺀다
    Xtr = np.stack([y[i - lags:i] for i in tr])
    A = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    coef = np.linalg.lstsq(A, y[tr], rcond=None)[0]
    Xte = np.stack([y[i - lags:i] for i in idx])
    return np.hstack([Xte, np.ones((len(Xte), 1))]) @ coef


# ---------- 변화량(Δ) 표현 ----------
def make_delta_windows(y: np.ndarray, lo: int, hi: int, lags: int):
    """개선 변형: 입력 = 과거 일간 변화량, target = y(t) − y(t−1).

    target 시점 i 의 입력은 D[j] = y[j] − y[j−1] for j in [i−lags, i−1] — y[i] 를 쓰지 않는다.
    예측값 복원: ŷ(t) = y(t−1) + Δ̂(t). 반환: (X, Δ_target, base=y(t−1), idx).
    """
    idx = np.arange(max(lo, lags + 1), hi)
    D = np.concatenate([[0.0], np.diff(y)])          # D[j] = y[j] - y[j-1]
    X = np.stack([D[i - lags:i] for i in idx])        # j ∈ [i-lags, i-1]
    delta = y[idx] - y[idx - 1]
    base = y[idx - 1]
    return X, delta, base, idx


# ---------- LSTM / GRU ----------
def train_rnn(kind: str, X_tr, y_tr, X_va, y_va, seed: int, hidden: int = 32,
              lr: float = 1e-3, max_epochs: int = 200, patience: int = 25):
    """kind = 'lstm' | 'gru'. 입력 (N, lags) 를 (N, lags, 1) 로 본다.

    반환: (모델, train_loss 곡선, val_loss 곡선, best_epoch)
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    Cell = nn.LSTM if kind == "lstm" else nn.GRU

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = Cell(1, hidden, batch_first=True)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            out, _ = self.rnn(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    Xt = torch.tensor(X_tr[..., None], dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    Xv = torch.tensor(X_va[..., None], dtype=torch.float32)
    yv = torch.tensor(y_va, dtype=torch.float32)
    tr_curve, va_curve = [], []
    best, best_state, best_ep, bad = float("inf"), None, 0, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(len(Xt), generator=g)
        for s in range(0, len(Xt), 32):
            b = perm[s:s + 32]
            opt.zero_grad()
            loss = loss_fn(net(Xt[b]), yt[b])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            tl = loss_fn(net(Xt), yt).item()
            vl = loss_fn(net(Xv), yv).item()
        tr_curve.append(tl)
        va_curve.append(vl)
        if vl < best - 1e-6:
            best, best_ep, bad = vl, ep, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return net, np.array(tr_curve), np.array(va_curve), best_ep


def predict_rnn(net, X):
    import torch
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(X[..., None], dtype=torch.float32)).numpy()
