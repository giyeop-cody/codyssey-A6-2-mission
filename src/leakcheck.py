"""데이터 누수 검사기 (R5 · 게이트 G1).

미션 체크리스트 4항목을 코드로 검사한다. 각 검사는 위반 시 AssertionError 를 던진다.
  1. 시간순 분할: 인덱스가 정렬되어 있고 train < validation < test 로 이어진다.
  2. 전처리 fit 구간: 스케일러 통계 구간이 train 구간 안에 있어야 한다.
  3. 윈도우 look-ahead: 각 입력 인덱스가 target 인덱스보다 작아야 한다.
  4. 피처 생성 시점: 이동평균·지연값은 과거만 쓰는 인과적(causal) 연산이어야 한다.
     (테스트용 비교 함수 `is_causal` 로 확인)
"""
from __future__ import annotations

import numpy as np


def check_split_order(train_idx, validation_idx, test_idx) -> None:
    for name, ix in (("train", train_idx), ("validation", validation_idx), ("test", test_idx)):
        ix = np.asarray(ix)
        assert np.all(np.diff(ix) > 0), f"[1] {name} 인덱스가 시간순이 아니다(셔플 의심)"
    assert np.max(train_idx) < np.min(validation_idx), "[1] train 과 validation 이 겹치거나 역순이다"
    assert np.max(validation_idx) < np.min(test_idx), "[1] validation 과 test 가 겹치거나 역순이다"


def check_scaler_fit_range(fit_idx, train_idx) -> None:
    """스케일러가 fit 된 인덱스 집합은 train 집합의 부분집합이어야 한다."""
    extra = set(np.asarray(fit_idx).tolist()) - set(np.asarray(train_idx).tolist())
    assert not extra, f"[2] 스케일러 fit 에 train 밖 {len(extra)}개 시점이 섞였다"


def check_windows_no_lookahead(input_idx_matrix, target_idx) -> None:
    """input_idx_matrix: (N, lags) 입력 시점 인덱스, target_idx: (N,)."""
    M = np.asarray(input_idx_matrix)
    t = np.asarray(target_idx)
    bad = np.sum(M.max(axis=1) >= t)
    assert bad == 0, f"[3] 윈도우 {bad}개에 target 이상(미래) 시점이 포함되었다"


def is_causal(feature_fn, series: np.ndarray, probe: int | None = None) -> bool:
    """피처 함수가 시점 t 의 값을 계산할 때 t 이후 값을 쓰지 않는지 확인한다.

    방법: 미래 구간을 무작위로 바꿔도 과거 시점의 피처 값이 같아야 한다.
    """
    s = np.asarray(series, dtype=float)
    base = feature_fn(s)
    rng = np.random.default_rng(0)
    p = probe if probe is not None else len(s) // 2
    s2 = s.copy()
    s2[p + 1:] = rng.normal(0, 1, len(s) - p - 1) + s.mean()
    alt = feature_fn(s2)
    return bool(np.allclose(base[:p + 1], alt[:p + 1], equal_nan=True))


def check_features_causal(feature_fns: dict, series: np.ndarray) -> None:
    for name, fn in feature_fns.items():
        assert is_causal(fn, series), f"[4] 피처 '{name}' 이 미래 값을 사용한다(비인과적)"


def run_all(train_idx, validation_idx, test_idx, scaler_fit_idx, window_idx_matrix, window_targets,
            feature_fns: dict, series: np.ndarray) -> dict:
    """4항목을 모두 검사하고 항목별 PASS 를 dict 로 돌려준다. 하나라도 실패하면 예외."""
    check_split_order(train_idx, validation_idx, test_idx)
    check_scaler_fit_range(scaler_fit_idx, train_idx)
    check_windows_no_lookahead(window_idx_matrix, window_targets)
    check_features_causal(feature_fns, series)
    return {"split_order": True, "scaler_fit_in_train": True,
            "window_no_lookahead": True, "features_causal": True}
