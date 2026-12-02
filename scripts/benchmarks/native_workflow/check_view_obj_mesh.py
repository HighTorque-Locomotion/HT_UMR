"""Offline OBJ text and numeric bounds comparison against original viewer."""
import sys,json,subprocess
from pathlib import Path
import numpy as np
binary,repo,directory=map(Path,sys.argv[1:]);binary=binary.resolve();directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
rng=np.random.default_rng(991);reports=[]
for i,(count,up,convert,scale) in enumerate([(1,'y',True,.01),(3,'z',True,.73),(300,'Y',True,.31),(73,'y',False,1.),(5,'y',True,1e50),(2,'y',True,0.)]):
 p=directory/str(i);p.mkdir();source=p/'source.obj';v=rng.normal(size=(count,3));n=rng.normal(size=(count,3));n[0]=0
 source.write_text('# untouched header\nmtllib absent.mtl\n'+'\n'.join('v '+' '.join(map(repr,x))+' .1 .2 .3' for x in v)+'\n'+'\n'.join('vn '+' '.join(map(repr,x)) for x in n)+'\ng group\nf 1 1 1\n\n')
 expected=ref.convert_noitom_obj_mesh(source,p/'expected.obj',up,convert,scale)
 subprocess.run([str(binary),str(source),str(p/'actual.obj'),up,str(convert).lower(),repr(scale),str(p/'actual.npz')],check=True)
 assert (p/'expected.obj').read_bytes()==(p/'actual.obj').read_bytes(),(i,'OBJ text')
 with np.load(p/'actual.npz') as fields:
  for key in ['bbox_min','bbox_max','num_vertices']:
   a=np.asarray(expected[key]);b=fields[key];assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),(i,key,a,b)
 reports.append(dict(case=i,vertices=count,text_exact=True,bounds_exact=True))
(directory/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
