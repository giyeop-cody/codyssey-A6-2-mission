"""보너스 (미션 §5): 하이퍼파라미터 Random Search(Coarse-to-Fine) 와 Attention 을 위한 모델·학습 루프.

본 과제의 LSTM/GRU(ts_models.train_rnn) 와 같은 규칙을 지킨다.
- 입력: delta 표현 (과거 일간 변화량 lags 개), target = 다음 날 변화량, 정규화 통계는 Train 구간만.
- 모델 선택·early stopping 은 Validation MSE 로만 한다. Test 는 마지막에 한 번만 평가한다.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class RNNHead(nn.Module):
    """LSTM/GRU → (dropout) → Linear. attention=True 면 시점별 은닉 상태에 가법(additive) attention."""

    def __init__(self, cell: str, hidden: int, dropout: float = 0.0, attention: bool = False):
        super().__init__()
        Cell = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = Cell(1, hidden, batch_first=True)
        self.attention = attention
        self.drop = nn.Dropout(dropout)
        if attention:
            self.score = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1, bias=False))
            self.head = nn.Linear(2 * hidden, 1)
        else:
            self.head = nn.Linear(hidden, 1)
        self.last_weights = None

    def forward(self, x):
        out, _ = self.rnn(x)                       # (B, T, H)
        last = out[:, -1, :]
        if self.attention:
            w = torch.softmax(self.score(out).squeeze(-1), dim=1)     # (B, T), 시점별 가중치 합 1
            self.last_weights = w.detach()
            ctx = (w.unsqueeze(-1) * out).sum(1)
            feat = torch.cat([ctx, last], dim=1)
        else:
            feat = last
        return self.head(self.drop(feat)).squeeze(-1)


def fit(net: nn.Module, X_tr, y_tr, X_va, y_va, seed: int, lr: float = 1e-3, weight_decay: float = 0.0,
        batch: int = 32, max_epochs: int = 200, patience: int = 25):
    """Validation MSE 최저 시점의 가중치를 복원해 돌려준다. 반환: (net, train 곡선, validation 곡선, best_epoch)."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    Xt = torch.tensor(X_tr[..., None], dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    Xv = torch.tensor(X_va[..., None], dtype=torch.float32)
    yv = torch.tensor(y_va, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    tr_c, va_c = [], []
    best, best_state, best_ep, bad = float("inf"), None, 0, 0
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(len(Xt), generator=g)
        for s in range(0, len(Xt), batch):
            b = perm[s:s + batch]
            opt.zero_grad()
            loss_fn(net(Xt[b]), yt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            tl = loss_fn(net(Xt), yt).item()
            vl = loss_fn(net(Xv), yv).item()
        tr_c.append(tl)
        va_c.append(vl)
        if vl < best - 1e-6:
            best, best_ep, bad = vl, ep, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return net, np.array(tr_c), np.array(va_c), best_ep


def predict(net: nn.Module, X) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(X[..., None], dtype=torch.float32)).numpy()
