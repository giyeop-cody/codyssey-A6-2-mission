"""다운로드한 uoft-cs/cifar10 Parquet를 lossless RGB CIFAR 배치로 변환.

curl -L https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/train-00000-of-00001.parquet -o data/cifar-train.parquet
curl -L https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/test-00000-of-00001.parquet -o data/cifar-test.parquet
각 파일의 SHA256과 출처를 기록한다. 원본 tar의 MD5를 확인했다고 주장하지 않는다.
"""
import io,json,pickle,pathlib,hashlib
import numpy as np
import pandas as pd
from PIL import Image
ROOT=pathlib.Path(__file__).resolve().parents[1]
D=ROOT/'data';B=D/'cifar-10-batches-py';B.mkdir(exist_ok=True)
provenance={}
for split,n in [('train',50000),('test',10000)]:
 p=D/f'cifar-{split}.parquet';df=pd.read_parquet(p);assert len(df)==n
 X=np.stack([np.asarray(Image.open(io.BytesIO(v['bytes'])).convert('RGB')) for v in df.img])
 assert X.shape==(n,32,32,3)
 y=df.label.to_numpy();assert set(y)==set(range(10))
 flat=X.transpose(0,3,1,2).reshape(n,-1)
 ranges=[(i*10000,(i+1)*10000,f'data_batch_{i+1}') for i in range(5)] if split=='train' else [(0,10000,'test_batch')]
 for lo,hi,name in ranges:
  with (B/name).open('wb') as f:pickle.dump({b'data':flat[lo:hi],b'labels':y[lo:hi].tolist()},f)
 provenance[split]={'rows':n,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
                    'source':f'https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/{split}-00000-of-00001.parquet'}
(ROOT/'reports/cifar-mirror-provenance.json').write_text(json.dumps(provenance,indent=2))
print('Lossless RGB batches prepared; source hashes recorded')
