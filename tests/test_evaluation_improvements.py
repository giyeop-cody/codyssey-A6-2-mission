import pathlib,sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))
import transfer
import ts_baselines

def test_baselines_never_use_future_target_values():
    y=np.arange(1.,31.);idx=np.array([20,21,22]);changed=y.copy();changed[22:]+=999
    for fn,args in [(ts_baselines.naive,()),(ts_baselines.sma,(3,)),(ts_baselines.ema,(.2,))]:
        assert np.allclose(fn(y,idx[:2],*args),fn(changed,idx[:2],*args))

def test_validation_best_checkpoint_is_restored(monkeypatch):
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__();self.proj=nn.Linear(3,512);self.fc=nn.Identity()
        def forward(self,x):return self.fc(self.proj(x.mean((2,3))))
    monkeypatch.setattr(transfer,'backbone',lambda pretrained=True:Tiny())
    monkeypatch.setattr(transfer,'IMG',32)
    rng=np.random.default_rng(8);X=rng.integers(0,256,(8,32,32,3),dtype=np.uint8);y=np.arange(8)%4
    acc,curve,prob,net=transfer.run_ft(X,y,X,y,X,y,8,epochs=4,lr_bb=.01,lr_head=.01,bs=4,pretrained=False)
    actual=F.cross_entropy(transfer.batched_logits(net,X),torch.tensor(y,dtype=torch.long)).item()
    assert np.isclose(actual,min(v for t,v in curve),atol=1e-6)
    assert np.allclose(prob.sum(1),1) and 0<=acc<=1
