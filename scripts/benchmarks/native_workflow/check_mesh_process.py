import sys,subprocess,tempfile,json
from pathlib import Path
import numpy as np,trimesh
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 box=trimesh.creation.box()
 for case in range(6):
  text=trimesh.exchange.obj.export_obj(box,include_normals=False,include_color=False)
  if case==1:
   text+='\nv 0.500000000001 0.5 0.5\nv 10 20 30\nf 9 1 2\n'
  if case in (2,3,4):
   lines=text.splitlines();text='\n'.join(x for x in lines if not x.startswith('f '))+'\n'
   for i in range(8):text+=f'vt {i/8} {(i%3)/3}\n'
   for i in range(8):text+=f'vn {i%2} {(i+1)%2} 0\n'
   for row in (x for x in lines if x.startswith('f ')):
    ids=[int(x) for x in row.split()[1:]]
    if case==2:text+='f '+' '.join(f'{i}/{i}' for i in ids)+'\n'
    elif case==3:text+='f '+' '.join(f'{i}//{i}' for i in ids)+'\n'
    else:text+='f '+' '.join(f'{i-9}/{i-9}/{i-9}' for i in ids)+'\n'
  if case==5:
   lines=text.splitlines();faces=[x for x in lines if x.startswith('f ')]
   text='\n'.join(x for x in lines if not x.startswith('f '))+'\nusemtl first\n'+'\n'.join(faces[:4])+'\nusemtl second\n'+'\n'.join(faces[4:8])+'\nusemtl first\n'+'\n'.join(faces[8:])+'\n'
  src=p/'mesh.obj';src.write_text(text)
  expected=trimesh.load(src,force='mesh',process=True)
  subprocess.run([sys.argv[1],str(src),str(p/'out.npz')],check=True)
  fields=dict(vertices=np.asarray(expected.vertices),faces=np.asarray(expected.faces,dtype=np.int32))
  if case in (2,4):fields['uv']=expected.visual.uv
  assert 'vertex_normals' not in expected._cache
  with np.load(p/'out.npz') as actual:
   for k,v in fields.items():
    b=actual[k];assert b.dtype==v.dtype and b.shape==v.shape and b.tobytes()==v.tobytes(),(case,k,v,b)
  print(json.dumps(dict(exact=True,case=case)),flush=True)
