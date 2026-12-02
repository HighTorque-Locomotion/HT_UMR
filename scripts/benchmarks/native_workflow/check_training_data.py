import json,random,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[2])
from train_correspondence_template_residual_ae import TemplatePointCloudDataset
count=0
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)
    for seed in [0,71,2**32-1]:
        for n in [1,64,4096]:
            for noise,dropout,jitter in [(0.,0.,False),(.002,0.,True),(.05,.25,True)]:
                points=np.random.default_rng(80).normal(size=(3,n,3)).astype(np.float32)
                np.savez(p/'input.npz',points=points)
                ds=TemplatePointCloudDataset.__new__(TemplatePointCloudDataset)
                ds.points=points;ds.names=['a','b','c'];ds.noise_std=noise;ds.dropout_ratio=dropout;ds.jitter_rot=jitter
                np.random.seed(seed);random.seed(seed)
                try:source=np.stack([ds[i]['source'].numpy() for i in [0,2,1,0,1,2]])
                except ValueError:
                    result=subprocess.run([sys.argv[1],str(p/'input.npz'),str(p/'output.npz'),str(seed),str(noise),str(dropout),str(int(jitter))],capture_output=True)
                    assert result.returncode!=0;count+=1;continue
                post=np.concatenate([np.random.random(3),np.random.randn(3),[random.random() for _ in range(3)]])
                subprocess.run([sys.argv[1],str(p/'input.npz'),str(p/'output.npz'),str(seed),str(noise),str(dropout),str(int(jitter))],check=True)
                actual=np.load(p/'output.npz')
                for key,value in [('source',source),('post',post)]:assert value.tobytes()==actual[key].tobytes(),(seed,n,noise,dropout,jitter,key,np.max(np.abs(value-actual[key])))
                count+=1
print(json.dumps(dict(exact=True,cases=count)))
