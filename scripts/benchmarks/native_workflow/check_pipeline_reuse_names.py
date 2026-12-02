"""Primitive object-array names retain Python str semantics during cache reuse."""
import json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
binary,scripts,base=sys.argv[1:];sys.path.insert(0,scripts)
import humanoid_retarget_pipeline as p
with tempfile.TemporaryDirectory() as tmp:
 w=Path(tmp)
 values=[123,True,None,1.2,-0.0,1e20,b"name\xff",[1,"a"],(1,),{"x":2},1<<100]
 for i,value in enumerate(values):
  cfg=p.load_config(Path(base));cfg['smpl_template']={'source':'manual','type':'smplx','gender':'neutral','use_betas':False};cfg['correspondence']['smpl_name']='smplx_neutral';cfg['robot']['name']=str(value);cfg['robot']['slot_name']=str(value)
  dataset=w/f'{i}.npz';np.savez(dataset,names=np.array(['smplx_neutral',value],dtype=object));cfg['correspondence']['dataset']['out']=str(dataset);file=w/f'{i}.json';file.write_text(json.dumps(cfg));cfg=p.load_config(file);assert p.correspondence_dataset_compatible(dataset,cfg)
  before=dataset.read_bytes();subprocess.run([binary,'pipeline','--root',str(p.ROOT),'--config',str(file),'--stage','build'],check=True);assert dataset.read_bytes()==before
 print(json.dumps(dict(exact=True,cases=len(values))))
