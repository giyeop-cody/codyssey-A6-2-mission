"""시계열 데이터: 수집·시간순 분할·윈도우 생성 (R3, R5).

원칙
- 분할은 시간순 7/1/2 (shuffle 금지).
- 정규화 통계는 train 구간에서만 계산한다.
- 윈도우의 입력은 target 시점보다 과거만 본다 (look-ahead 금지).
"""
from __future__ import annotations

import pathlib
import hashlib
import shutil
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "aapl_daily.csv"
TICKER = "AAPL"
START, END = "2021-10-11", "2026-10-10"   # 약 5년 일봉 (미션 최소 3년)


def fetch(force: bool = False) -> pd.DataFrame:
    """yfinance 로 일봉 종가를 받아 data/aapl_daily.csv 에 캐시한다."""
    if DATA.exists() and not force:
        return load()
    if not force:
        frozen = ROOT / "fixtures" / "aapl_daily.csv"
        expected = "65617e7a9800a8e76b1f03e5d6df802189be9704e40fdd13e13f3e9d460c2973"
        if hashlib.sha256(frozen.read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen AAPL input hash mismatch")
        DATA.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(frozen, DATA)
        return load()
    import yfinance as yf
    df = yf.download(TICKER, start=START, end=END, progress=False, auto_adjust=True)
    close = df["Close"].squeeze().dropna()
    out = pd.DataFrame({"date": close.index.strftime("%Y-%m-%d"), "close": close.values.astype(float)})
    DATA.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(DATA, index=False)
    return load()


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA, parse_dates=["date"])
    assert df["date"].is_monotonic_increasing, "날짜가 정렬되어 있지 않다"
    assert df["close"].gt(0).all(), "0 이하 가격이 있다 (MAPE 정의 위반)"
    return df.reset_index(drop=True)


def split_indices(n: int, ratios=(0.7, 0.1, 0.2)):
    """시간순 분할 구간 [lo, hi) 3개. 항상 train < validation < test 순서."""
    a = int(n * ratios[0])
    b = int(n * (ratios[0] + ratios[1]))
    return (0, a), (a, b), (b, n)


def make_windows(y: np.ndarray, lo: int, hi: int, lags: int):
    """구간 [lo, hi) 의 target 에 대해 과거 `lags` 개 입력을 만든다.

    입력은 target 인덱스 i 에 대해 y[i-lags : i] (i 미포함). 구간 앞쪽은
    직전 구간의 과거 값을 입력으로 쓰는 것은 허용(미래 아님)하되, target 은 항상 [lo, hi) 안이다.
    """
    idx = np.arange(max(lo, lags), hi)
    X = np.stack([y[i - lags:i] for i in idx])
    t = y[idx]
    return X, t, idx
