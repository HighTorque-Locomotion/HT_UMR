import json,subprocess,sys,tempfile,warnings
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
count=0
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/'output.npz'
    for seed in [0,71]:
        for n in [1,2,7]:
            for period in [1,4,50]:
                torch.manual_seed(seed);torch.rand(17)
                optimizer=torch.optim.AdamW([torch.zeros(1,requires_grad=True)],lr=.001)
                scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=period,eta_min=1e-5)
                loader=DataLoader(list(range(n)),batch_size=min(2,n),shuffle=True,drop_last=False)
                orders=[];rates=[]
                for epoch in range(period*2+3):
                    orders.append(torch.cat(list(loader)).numpy())
                    if epoch:optimizer.step();scheduler.step()
                    rates.append(optimizer.param_groups[0]['lr'])
                expected=dict(orders=np.array(orders),rates=np.array(rates),state=torch.get_rng_state().numpy().astype(np.int32))
                subprocess.run([sys.argv[1],str(seed),str(n),str(period),str(p)],check=True)
                actual=np.load(p)
                for key,value in expected.items():assert value.dtype==actual[key].dtype and value.tobytes()==actual[key].tobytes(),(seed,n,period,key,np.max(np.abs(value-actual[key])))
                count+=1
print(json.dumps(dict(exact=True,cases=count)))
