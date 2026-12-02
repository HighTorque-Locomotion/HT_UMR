"""Byte comparisons for source/robot/ground point clouds and color conversion."""
import sys,json,subprocess,warnings
from pathlib import Path
import numpy as np,mujoco
binary,repo,xml,out=map(Path,sys.argv[1:]);binary=binary.resolve();out=out.resolve();out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import viser_mujoco_viewer as ref
model=mujoco.MjModel.from_xml_path(str(xml));data=mujoco.MjData(model);mujoco.mj_forward(model,data);rng=np.random.default_rng(71);reports=[]
for case in range(12):
 n=40;ids=np.array([0,1,2,8,9,-1],np.int32);geom=rng.integers(1,model.ngeom,size=n,dtype=np.int32);geom[-1]=-1
 local=rng.normal(0,.1,(n,3)).astype(np.float32);distances=rng.uniform(-.01,.06,(3,n)).astype(np.float32);rank=rng.integers(0,4,(3,n)).astype(np.float32);rank[0,0]=np.nan
 threshold=[.025,0.,-.5,float('nan')][case%4];maximum=[0,1,7][case//4]
 source=dict(points=rng.normal(0,.1,(3,n,3)).astype(np.float32),slot_ids=ids,offset=np.array([.123456789,.2,-.3]),colors=rng.uniform(0,1,(len(ids),4)).astype(np.float32))
 robot=dict(geom_ids=geom,local_pos=local,slot_ids=ids,colors=source['colors'])
 ground=dict(geom_ids=geom,local_pos=local,distances=distances,rank_distances=rank,threshold=np.array(threshold),max_points=np.array(maximum))
 fields={**{'source.'+k:np.asarray(v) for k,v in source.items()},**{'robot.'+k:np.asarray(v) for k,v in robot.items()},**{'ground.'+k:np.asarray(v) for k,v in ground.items()}}
 input=out/f'{case}.npz';np.savez(input,**fields);dest=out/f'{case}_native.npz';subprocess.run([str(binary),str(xml),str(input),'0',str(dest)],check=True)
 gp,gc=ref._ground_contact_frame(data,ground,0)
 expected={'source.points':source['points'][0,ids].astype(np.float32)+source['offset'].astype(np.float32),'source.colors':ref._rgb_u8(source['colors']),'robot.points':ref._template_points_to_world(data,geom,local,ids),'robot.colors':ref._rgb_u8(robot['colors']),'ground.points':gp,'ground.colors':gc}
 with np.load(dest) as z:
  for k,a in expected.items():
   b=z[k];assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),(case,k,a.shape,b.shape,np.max(abs(a-b)) if a.size else None)
 reports.append(dict(case=case,fields_exact=list(expected),active_ground=len(gp)))
for i,dtype in enumerate((np.float16,np.float32,np.float64,np.uint8,np.int32,np.int64)):
 a=np.array([[0,1,.5,1],[1.01,-.1,.49999,0],[255,2,256,1]],dtype=dtype);path=out/f'rgb{i}.npy';np.save(path,a);dest=out/f'rgb{i}_native.npy';subprocess.run([str(binary),'rgb',str(path),str(dest)],check=True);b=np.load(dest);expected=ref._rgb_u8(a);assert b.dtype==expected.dtype and b.shape==expected.shape and b.tobytes()==expected.tobytes(),(dtype,b,expected)
reports.append(dict(rgb_dtype_cases=6,bytes_exact=True))
(out/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
