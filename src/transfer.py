"""R1: Few-shot 전이학습 — Linear Probing(LP, 헤드만) vs Fine-tuning(FT, 전체) (G4).

설정 (실측 가능한 범위로 고정, 계획 문서 08 참고)
- 데이터: CIFAR-10 4클래스 (airplane, cat, dog, truck). 클래스당 k ∈ {10, 20, 40} (<50장).
- Validation: CIFAR train 에서 few-shot 학습 표본과 겹치지 않게 클래스당 50장 (학습 곡선용).
- Test: CIFAR test 클래스당 200장 (총 800).
- 백본: ImageNet 사전학습 ResNet18 (torchvision). 입력 32px → 112px 업샘플 (CPU 2코어 제약).
- 시드 3개 (0,1,2). 같은 시드는 같은 표본을 뽑는다.
"""
from __future__ import annotations

import pathlib
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

ROOT = pathlib.Path(__file__).resolve().parents[1]
CIFAR_DIR = ROOT / "data" / "cifar-10-batches-py"
WEIGHTS = ROOT / "data" / "resnet18-f37072fd.pth"
WEIGHTS_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
CLASSES = {0: "airplane", 3: "cat", 5: "dog", 9: "truck"}   # CIFAR-10 원래 라벨
SHOTS = [10, 20, 40]
SEEDS = [0, 1, 2]
VAL_PER_CLASS = 50
TEST_PER_CLASS = 200
IMG = 112
torch.set_num_threads(2)


def load_cifar():
    """CIFAR-10 pickle 배치를 읽어 (X uint8 N×32×32×3, y 0..3) 로 돌려준다. 4클래스만."""
    def _read(p):
        with open(p, "rb") as f:
            d = pickle.load(f, encoding="bytes")
        X = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        return X, np.array(d[b"labels"])

    keep = list(CLASSES)
    def sub(X, y):                      # 4클래스만 남긴다 (메모리 1GB 제약: 배치마다 축소)
        m = np.isin(y, keep)
        y2 = np.array([keep.index(v) for v in y[m]])
        return X[m], y2
    parts = [sub(*_read(CIFAR_DIR / f"data_batch_{i}")) for i in range(1, 6)]
    Xtr = np.concatenate([p[0] for p in parts]); ytr = np.concatenate([p[1] for p in parts])
    Xte, yte = sub(*_read(CIFAR_DIR / "test_batch"))
    return (Xtr, ytr), (Xte, yte)


def splits(seed: int, ytr: np.ndarray, yte: np.ndarray):
    """시드별 few-shot 표본(클래스당 max(SHOTS)개), validation, test 인덱스를 만든다.

    표본 풀에서 k 는 앞에서부터 잘라 쓴다 → k=10 ⊂ k=20 ⊂ k=40 (표본이 k 간에 같다).
    """
    rng = np.random.default_rng(seed)
    shot_idx, validation_idx = {}, []
    for c in range(len(CLASSES)):
        pool = rng.permutation(np.where(ytr == c)[0])
        shot_idx[c] = pool[:max(SHOTS)]
        validation_idx += list(pool[max(SHOTS):max(SHOTS) + VAL_PER_CLASS])   # 겹치지 않음
    test_idx = []
    for c in range(len(CLASSES)):
        t = rng.permutation(np.where(yte == c)[0])[:TEST_PER_CLASS]
        test_idx += list(t)
    return shot_idx, np.array(validation_idx), np.array(test_idx)


def backbone(pretrained=True):
    m = torchvision.models.resnet18(weights=None)
    if not pretrained:
        m.fc = nn.Identity()
        return m
    if WEIGHTS.exists():
        m.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    else:
        raise FileNotFoundError(f"사전학습 가중치 없음: {WEIGHTS} (URL: {WEIGHTS_URL})")
    m.fc = nn.Identity()
    return m


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(X: np.ndarray, aug: bool = False) -> torch.Tensor:
    x = torch.tensor(X).permute(0, 3, 1, 2).float() / 255.0
    if aug:
        flip = torch.rand(len(x)) < 0.5
        x[flip] = x[flip].flip(-1)
        pad = F.pad(x, (4, 4, 4, 4), mode="reflect")
        i, j = np.random.randint(0, 9, 2)
        x = pad[:, :, i:i + 32, j:j + 32]
    x = F.interpolate(x, size=IMG, mode="bilinear", align_corners=False)
    return (x - MEAN) / STD


@torch.no_grad()
def features(net, X, bs=32):
    net.eval()
    out = [net(to_tensor(X[i:i + bs])) for i in range(0, len(X), bs)]
    return torch.cat(out)


@torch.no_grad()
def batched_logits(net, X, bs=32):
    """평가는 32장씩 (1GB RAM 에서 800장 한 번에 순전파하면 OOM 이 났다 — 트러블슈팅 T6)."""
    net.eval()
    return torch.cat([net(to_tensor(X[i:i + bs])) for i in range(0, len(X), bs)])


def run_lp(feat_tr, y_tr, feat_va, y_va, feat_te, y_te, seed, epochs=300, lr=1e-2):
    """Linear probing: 백본 고정, 선형 헤드만 학습 (특징 캐시 위에서 학습)."""
    torch.manual_seed(seed)
    head = nn.Linear(feat_tr.shape[1], len(CLASSES))
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=1e-4)
    curve = []
    for ep in range(epochs):
        head.train()
        loss = F.cross_entropy(head(feat_tr), y_tr)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            vl = F.cross_entropy(head(feat_va), y_va).item()
        curve.append((loss.item(), vl))
    with torch.no_grad():
        acc = (head(feat_te).argmax(1) == y_te).float().mean().item()
        prob = F.softmax(head(feat_te), 1)
    return acc, curve, prob


def run_ft(Xs, ys, Xv, yv, Xt, yt, seed, epochs=15, lr_bb=1e-4, lr_head=1e-3, bs=16,
           pretrained=True, patience=5, weight_decay=1e-4, freeze_bn=False):
    """전체 가중치 학습; 검증 손실 최소 체크포인트 복원 및 early stopping.

    pretrained=False는 동일 구조 Scratch 대조, freeze_bn은 few-shot BN 통계 보호.
    weight_decay는 대조 가능한 정규화 강도다. test는 선택/중단에 사용하지 않는다.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = backbone(pretrained=pretrained)
    net.fc = nn.Linear(512, len(CLASSES))
    opt = torch.optim.Adam([
        {"params": [p for n, p in net.named_parameters() if not n.startswith("fc")], "lr": lr_bb},
        {"params": net.fc.parameters(), "lr": lr_head},
    ], weight_decay=weight_decay)
    ys_t = torch.tensor(ys, dtype=torch.long)
    curve = []
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        net.train()
        if freeze_bn:
            for layer in net.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()
        perm = torch.randperm(len(Xs), generator=g).numpy()
        tl, n_seen = 0.0, 0
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            out = net(to_tensor(Xs[b], aug=True))
            loss = F.cross_entropy(out, ys_t[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item() * len(b); n_seen += len(b)
        net.eval()
        logits_v = batched_logits(net, Xv)
        vl = F.cross_entropy(logits_v, torch.tensor(yv, dtype=torch.long)).item()
        curve.append((tl / n_seen, vl))
        if vl < best:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if patience is not None and bad >= patience:
                break
    if best_state is None:
        raise ValueError("epochs must be positive and validation loss must be finite")
    net.load_state_dict(best_state)
    net.eval()
    prob = F.softmax(batched_logits(net, Xt), 1)
    acc = (prob.argmax(1).numpy() == yt).mean()
    return float(acc), curve, prob.numpy(), net
