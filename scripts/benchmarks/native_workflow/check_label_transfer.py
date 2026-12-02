"""Sparse semantic-label transfer exact oracle, including signed/NaN weights."""
import sys,pickle,subprocess,json
from pathlib import Path
import numpy as np
from scipy import sparse
binary,repo,directory=sys.argv[1:];p=Path(directory).resolve();p.mkdir(parents=True,exist_ok=False);sys.path.insert(0,repo+'/scripts')
from retarget_body_segment_surface_hoi_hsi import transfer_categorical_vertex_labels
rng=np.random.default_rng(614)
for fmt in ['csr','csc','coo']:
 for kind in ['random','ties','signed','nan']:
  dense=rng.normal(size=(27,31));dense[rng.random(dense.shape)<.7]=0
  if kind=='ties':dense[:]=1
  if kind=='signed':dense[:]=-abs(dense)
  if kind=='nan':dense[4,5]=np.nan
  matrix=getattr(sparse,fmt+'_matrix')(dense);labels=rng.integers(0,8,31,dtype=np.int32)
  expected=transfer_categorical_vertex_labels(matrix,labels,28)
  source=p/(fmt+'_'+kind+'.pkl');source.write_bytes(pickle.dumps(dict(mtx=matrix,labels=labels),protocol=4));out=source.with_suffix('.npy')
  subprocess.run([binary,str(source),'28',str(out)],check=True);actual=np.load(out);assert expected.dtype==actual.dtype and expected.tobytes()==actual.tobytes(),(fmt,kind,expected,actual)
  print(json.dumps(dict(format=fmt,kind=kind,exact=True)),flush=True)
# Preserve duplicates and unsorted column order; COO conversion sums duplicates,
# while existing CSR keeps them. Include cancellation-sensitive weights.
for fmt in ['csr','csc','coo']:
 for dtype in [np.float32,np.float64]:
  rows=np.repeat(np.arange(9),48);cols=rng.integers(0,6,len(rows));weights=rng.choice([-1e16,1e16,-1.,1.,.5,0.],len(rows)).astype(dtype)
  labels=np.arange(1,7,dtype=np.int32)
  if fmt=='coo':matrix=sparse.coo_matrix((weights,(rows,cols)),shape=(9,6))
  elif fmt=='csr':matrix=sparse.csr_matrix((weights,cols,np.arange(0,len(rows)+1,48)),shape=(9,6))
  else:
   order=np.argsort(cols,kind='stable');counts=np.bincount(cols,minlength=6);matrix=sparse.csc_matrix((weights[order],rows[order],np.r_[0,np.cumsum(counts)]),shape=(9,6))
  expected=transfer_categorical_vertex_labels(matrix,labels,6);source=p/(fmt+'_'+np.dtype(dtype).name+'_duplicates.pkl');source.write_bytes(pickle.dumps(dict(mtx=matrix,labels=labels),protocol=4));out=source.with_suffix('.npy')
  subprocess.run([binary,str(source),'6',str(out)],check=True);actual=np.load(out)
  assert expected.tobytes()==actual.tobytes(),(fmt,dtype,expected,actual)
  print(json.dumps(dict(format=fmt,dtype=np.dtype(dtype).name,duplicates=True,exact=True)),flush=True)

import zipfile
for compression in [zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED]:
 root=p/('zip'+str(compression));root.mkdir()
 matrix=sparse.vstack([sparse.csr_matrix([[1.,0.,-.5],[0.,0.,0.]]),sparse.csr_matrix((6888,3))],format='csr');labels=np.array([2,0,1],np.int32)
 source=root/'input.pkl';source.write_bytes(pickle.dumps(dict(mtx=matrix,labels=labels),protocol=4))
 with zipfile.ZipFile(root/'model_transfer.zip','w',compression=compression) as z:z.writestr('smplx2smpl_deftrafo_setup.pkl',pickle.dumps(dict(mtx=matrix),protocol=4))
 expected=transfer_categorical_vertex_labels(matrix,labels,3);out=root/'actual.npy'
 subprocess.run([binary,str(source),'3',str(out),str(root)],check=True);assert expected.tobytes()==np.load(out).tobytes()
 print(json.dumps(dict(zip=compression,exact=True,rows=6890)),flush=True)
# Every row has exact cancellation plus a small competing label. Reordering
# duplicate entries can change the selected label even with identical matrices.
r=[];c=[];w=[]
for row in range(128):
 pairs=[(0,1e16)]*12+[(0,-1e16)]*12+[(0,1.)]*9+[(1,.5)]*7
 for i in rng.permutation(len(pairs)):
  col,value=pairs[i];r.append(row);c.append(col);w.append(value)
matrix=sparse.coo_matrix((w,(r,c)),shape=(128,2));labels=np.array([1,2],np.int32)
expected=transfer_categorical_vertex_labels(matrix,labels,2);source=p/'coo_cancellation.pkl';source.write_bytes(pickle.dumps(dict(mtx=matrix,labels=labels),protocol=4));out=source.with_suffix('.npy')
subprocess.run([binary,str(source),'2',str(out)],check=True);actual=np.load(out);assert expected.tobytes()==actual.tobytes(),('coo cancellation',np.count_nonzero(expected!=actual))
print(json.dumps(dict(coo_cancellation=True,exact=True)),flush=True)
