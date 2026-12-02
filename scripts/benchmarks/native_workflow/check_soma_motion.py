import json,os,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
binary,scripts,usd,bvh,assets=sys.argv[1:];sys.path.insert(0,scripts);os.environ['UMR_SOMA_ASSETS_PATH']=assets
import soma_source
with tempfile.TemporaryDirectory() as t:
 w=Path(t);seq=soma_source.load_soma_bvh_motion(bvh,usd);v=seq['motion_values'];rng=np.random.default_rng(340)
 synthetic=np.repeat(v,9,axis=0)+rng.normal(size=(9,v.shape[1])).astype(np.float32)*3
 header=Path(bvh).read_text().split('MOTION')[0];file=w/'synthetic.bvh';file.write_text(header+'MOTION\nFrames: 9\nFrame Time: 0.008333\n'+'\n'.join(' '.join(map(str,row)) for row in synthetic)+'\n')
 cases=0
 for motion in [bvh,str(file)]:
  sequence=soma_source.load_soma_bvh_motion(motion,usd);frames=np.arange(sequence['num_frames'],dtype=np.int32)
  for chunk,zero in [(1,False),(4,False),(16,True)]:
   reference=soma_source.soma_motion_vertices_joints(sequence,frames,batch_size=chunk,zero_fingers=zero)
   subprocess.run([binary,motion,usd,assets,str(chunk),str(int(zero)),str(w/'result.npz')],check=True)
   with np.load(w/'result.npz') as actual:
    for key,v in zip(['vertices','joints','faces'],reference):
     a=actual[key];assert v.shape==a.shape and v.dtype==a.dtype and v.tobytes()==a.tobytes(),(motion,chunk,zero,key,np.max(abs(v-a)),int(np.count_nonzero(v!=a)))
   cases+=1
print(json.dumps(dict(exact=True,cases=cases)))
