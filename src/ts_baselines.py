"""인과적 시계열 베이스라인: 학습은 train, 예측에는 과거만 사용."""
import numpy as np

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


