"""같은 분할/학습 예산의 Scratch·FT·정규화 FT 대조. test로 모델 선택하지 않는다."""
import sys,pathlib,argparse,json,hashlib,time
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import transfer as tr

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=8);ap.add_argument('--image-size',type=int,default=64)
 ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);ap.add_argument('--shots',type=int,default=40);a=ap.parse_args()
 if not 1 <= a.shots <= max(tr.SHOTS) or a.epochs < 1 or a.image_size < 32:
  ap.error("shots must be 1..40; epochs >=1; image-size >=32")
 if len(set(a.seeds)) != len(a.seeds):
  ap.error("seeds must be unique")
 tr.IMG=a.image_size
 (X,y),(Xt,yt)=tr.load_cifar();rows=[];curves=[];start=time.time()
 settings=[('Scratch',dict(pretrained=False)),('FT',dict(pretrained=True)),
           ('FT_regularized',dict(pretrained=True,weight_decay=.005,freeze_bn=True))]
 for seed in a.seeds:
  ids,vi,ti=tr.splits(seed,y,yt);si=np.concatenate([ids[c][:a.shots] for c in range(len(tr.CLASSES))])
  split_hash=hashlib.sha256(si.tobytes()+vi.tobytes()+ti.tobytes()).hexdigest()
  for strategy,kw in settings:
   acc,curve,prob,net=tr.run_ft(X[si],y[si],X[vi],y[vi],Xt[ti],yt[ti],seed,
                              epochs=a.epochs,lr_bb=.001,lr_head=.001,patience=3,**kw)
   best=int(np.argmin([v for t,v in curve]));pred=prob.argmax(1);truth=yt[ti]
   mutual=int((((truth==1)&(pred==2))|((truth==2)&(pred==1))).sum())
   rows.append(dict(strategy=strategy,seed=seed,test_acc=acc,best_epoch=best,
                    epochs_run=len(curve),cat_dog_confusions=mutual,test_n=len(ti),split_sha256=split_hash,
                    train_loss_at_best=curve[best][0],validation_loss_at_best=curve[best][1]))
   curves.extend(dict(strategy=strategy,seed=seed,epoch=i,train_loss=t,validation_loss=v) for i,(t,v) in enumerate(curve))
   out=dict(protocol=vars(a),common=dict(lr=.001,patience=3,selection='minimum validation loss; no test selection'),rows=rows,curves=curves,
            scope=f'new controlled {a.image_size}px experiment; not interchangeable with old 112px LP/FT results')
   (ROOT/'reports/transfer-controls.json').write_text(json.dumps(out,indent=2));print(strategy,seed,acc,mutual,'elapsed',round(time.time()-start),flush=True)
 summary={s:dict(mean_acc=float(np.mean([r['test_acc'] for r in rows if r['strategy']==s])),
                 std_acc=float(np.std([r['test_acc'] for r in rows if r['strategy']==s]))) for s,_ in settings}
 out['summary']=summary;out['interpretation']='Report paired differences and error counts; regularization may help or hurt. Never assert guaranteed improvement.'
 (ROOT/'reports/transfer-controls.json').write_text(json.dumps(out,indent=2));print(summary,flush=True)
if __name__=='__main__':main()
