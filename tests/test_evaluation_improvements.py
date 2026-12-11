"""개선 적용이 실제로 지켜지는지 — 인과성(베이스라인)·검증 손실 체크포인트 복원.

torch 가 없으면 두 번째 테스트만 skip 한다(환경 안내는 skip 사유에 남는다).
numpy 베이스라인 인과성 검사는 torch 와 무관하므로 항상 돈다.
"""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import ts_baselines  # noqa: E402


def test_baselines_never_use_future_target_values():
    """미래 target 을 바꿔도 과거 시점 예측은 그대로여야 한다 (인과성)."""
    y = np.arange(1., 31.)
    idx = np.array([20, 21, 22])
    changed = y.copy()
    changed[22:] += 999
    for fn, args in [(ts_baselines.naive, ()), (ts_baselines.sma, (3,)), (ts_baselines.ema, (.2,))]:
        assert np.allclose(fn(y, idx[:2], *args), fn(changed, idx[:2], *args))


def test_validation_best_checkpoint_is_restored(monkeypatch):
    torch = pytest.importorskip("torch", reason="torch 미설치 — PyTorch 테스트는 skip")
    import torch.nn as nn
    import torch.nn.functional as F

    import transfer

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(3, 512)
            self.fc = nn.Identity()

        def forward(self, x):
            return self.fc(self.proj(x.mean((2, 3))))

    monkeypatch.setattr(transfer, "backbone", lambda pretrained=True: Tiny())
    monkeypatch.setattr(transfer, "IMG", 32)
    rng = np.random.default_rng(8)
    X = rng.integers(0, 256, (8, 32, 32, 3), dtype=np.uint8)
    y = np.arange(8) % 4
    acc, curve, prob, net = transfer.run_ft(X, y, X, y, X, y, 8, epochs=4, lr_bb=.01,
                                            lr_head=.01, bs=4, pretrained=False)
    actual = F.cross_entropy(transfer.batched_logits(net, X), torch.tensor(y, dtype=torch.long)).item()
    # 복원된 가중치는 "검증 손실 최저" 지점이어야 한다 (여기서는 X==검증셋).
    assert np.isclose(actual, min(v for _, v in curve), atol=1e-6)
    assert np.allclose(prob.sum(1), 1) and 0 <= acc <= 1
