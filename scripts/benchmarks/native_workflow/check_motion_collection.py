import json,sys,tempfile,subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[2])
import smpl_surface_retarget_common as common
count=0
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);folder=root/'collection';folder.mkdir()
    for name,size in [('b',7),('a',3)]: np.savez(folder/(name+'.npz'),poses=np.zeros((size,66),np.float32))
    flat=root/'flat.sequence';flat.mkdir()
    for key,value in dict(poses=np.zeros((5,66),np.float32),transl=np.zeros((5,3),np.float32),betas=np.zeros(10,np.float32)).items():np.save(flat/(key+'.npy'),value)
    for path in [folder,folder/'a.npz',flat]:
        data,_=common.load_motion_collection(path)
        for key,index in [(k,0) for k in data]+[('',i) for i in range(len(data))]:
            name,expected=common.select_sequence(data,key,index)
            dest=root/'output.npz'
            subprocess.run([sys.argv[1],str(path),'-',str(dest),'cpu',key,str(index)],check=True)
            got=np.load(dest);meta=json.loads(Path(str(dest)+'.json').read_text())
            assert meta.pop('sequence_key')==name
            for field in ['pose_aa','trans_orig','beta']:np.testing.assert_array_equal(got[field],expected[field])
            assert all(meta[k]==expected[k] for k in meta),(meta,expected)
            count+=1
        for key,index in [('missing',0),('',-1),('',len(data))]:
            try:common.select_sequence(data,key,index)
            except (KeyError,IndexError):pass
            else:raise AssertionError('oracle unexpectedly accepted')
            result=subprocess.run([sys.argv[1],str(path),'-',str(root/'bad.npz'),'cpu',key,str(index)],capture_output=True)
            assert result.returncode!=0
            count+=1
print(json.dumps(dict(exact=True,cases=count)))
