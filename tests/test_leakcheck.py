"""G1: 누수 검사기는 위반을 '일부러 심으면' 실패해야 하고, 정상 설정에선 통과해야 한다."""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import leakcheck as lk  # noqa: E402
import ts_data as td  # noqa: E402

LAGS = 20


@pytest.fixture(scope="module")
def series():
    rng = np.random.default_rng(0)
    return 100 + np.cumsum(rng.normal(0, 1, 500))


@pytest.fixture(scope="module")
def parts(series):
    n = len(series)
    (a, b), (c, d), (e, f) = td.split_indices(n)
    return dict(tr=np.arange(a, b), va=np.arange(c, d), te=np.arange(e, f), n=n)


def _windows(series, idx):
    X = np.stack([np.arange(i - LAGS, i) for i in idx])
    return X, idx


FEATS = {
    "lag1": lambda s: np.concatenate([[np.nan], s[:-1]]),
    "sma5": lambda s: pd.Series(s).shift(1).rolling(5).mean().to_numpy(),
}


def test_정상_설정은_통과(series, parts):
    Xw, tw = _windows(series, parts["te"])
    rep = lk.run_all(parts["tr"], parts["va"], parts["te"], scaler_fit_idx=parts["tr"],
                     window_idx_matrix=Xw, window_targets=tw, feature_fns=FEATS, series=series)
    assert all(rep.values())


def test_심은_셔플_분할은_실패(parts):
    rng = np.random.default_rng(1)
    shuffled = rng.permutation(parts["tr"])
    with pytest.raises(AssertionError, match=r"\[1\]"):
        lk.check_split_order(shuffled, parts["va"], parts["te"])


def test_심은_전체_fit_스케일러는_실패(parts):
    full = np.arange(parts["n"])
    with pytest.raises(AssertionError, match=r"\[2\]"):
        lk.check_scaler_fit_range(full, parts["tr"])


def test_심은_look_ahead_윈도우는_실패(series, parts):
    Xw, tw = _windows(series, parts["te"])
    Xw = Xw.copy()
    Xw[:, -1] = tw  # 입력에 target 시점을 넣는다 (정답 누출)
    with pytest.raises(AssertionError, match=r"\[3\]"):
        lk.check_windows_no_lookahead(Xw, tw)


def test_심은_중심_이동평균은_실패(series):
    centered = lambda s: pd.Series(s).rolling(5, center=True).mean().to_numpy()  # noqa: E731
    with pytest.raises(AssertionError, match=r"\[4\]"):
        lk.check_features_causal({"centered_ma5": centered}, series)
