"""NPZ .item-versus-array and flat-NPY first-element metadata semantics."""
import json,sys,tempfile,subprocess
from pathlib import Path
import numpy as np
root,binary=map(Path,sys.argv[1:]);sys.path.insert(0,str(root/'scripts'))
import smpl_surface_retarget_common as ref
values=[np.array('Neutral'),np.array(['Neutral']),np.array(['Male','Female']),np.array([['Neutral']]),np.array(b'Neutral'),np.array([b'Neutral']),np.array(1.2),np.array([1.2]),np.array([1.2],dtype='f4'),np.array(5),np.array([True,False]),np.array(None,dtype=object),np.array(['中\u200d','a\x00b'])]
count=0
with tempfile.TemporaryDirectory() as d:
 p=Path(d)
 for flat in [False,True]:
  for i,value in enumerate(values):
   for field in ['gender','output_up']:
    case=p/f'{flat}_{i}_{field}';case.mkdir();source=case/'input'
    arrays=dict(poses=np.zeros((3,66),np.float32),trans=np.zeros((3,3),np.float32),betas=np.zeros(10,np.float32))
    arrays[field]=value
    if flat:
     source.mkdir()
     arrays.update(model_type=np.array(['smplx','ignored']),mocap_framerate=np.array([30.,99.]),scale=np.array([1.,2.]))
     for k,v in arrays.items():np.save(source/(k+'.npy'),v)
     expected=ref.load_flat_smplx_sequence(source)
    else:
     source=source.with_suffix('.npz');np.savez(source,**arrays);expected=ref.load_smplx_npz_motion(source)
    output=case/'result.npz'
    r=subprocess.run([str(binary),str(source),'-',str(output),'cpu'],capture_output=True,text=True)
    assert r.returncode==0,(flat,i,field,r.stderr)
    actual=json.loads(Path(str(output)+'.json').read_text())
    for key in actual:
     assert actual[key]==expected[key],(flat,i,field,key,actual[key],expected[key])
    count+=1
print(json.dumps({'exact':True,'cases':count,'scope':'metadata and flat first-element semantics; body model not loaded'}))
