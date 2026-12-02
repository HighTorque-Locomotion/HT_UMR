"""Compare emitted scene messages and binary meshes to original Viser API."""
import sys,json,subprocess
from pathlib import Path
import mujoco,viser,numpy as np
binary,repo,out=map(Path,sys.argv[1:]);binary=binary.resolve();out=out.resolve();out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import viser_mujoco_viewer as ref
synthetic=out/'primitives.xml';synthetic.write_text('''<mujoco><compiler angle="radian"/><asset><mesh name="tetra" vertex="0 0 0  .1 0 0  0 .1 0  0 0 .1" face="0 2 1 0 1 3 0 3 2 1 2 3"/></asset><worldbody><geom type="plane" size="1 1 .1"/><body pos=".1 .2 .3" euler=".2 .3 .4"><freejoint/><geom type="box" size=".1 .2 .3"/><geom type="sphere" size=".04" pos=".1 0 0" rgba=".3 .4 .5 .3"/><geom type="ellipsoid" size=".02 .03 .04"/><geom type="cylinder" size=".03 .2" euler=".3 .1 .2"/><geom type="capsule" size=".040000001 .200000001"/><geom type="capsule" size=".040000002 .200000002"/><geom type="mesh" mesh="tetra"/><geom type="box" size=".1 .1 .1" rgba="1 0 0 .00001"/></body></worldbody></mujoco>''')
reports=[]
for case,xml in enumerate([synthetic,Path('/home/sunteng/HPXLoco_ht/GMR/assets/unitree_g1/g1_mocap_29dof.xml'),repo/'assets/PiPlusPro/xml/PiPlusPro_S_12L10A2G2H1W_ZedMini.xml']):
 server=viser.ViserServer(host='127.0.0.1',port=0);captured=[];queue=server._websock_server.queue_message
 server._websock_server.queue_message=lambda message:(captured.append(message),queue(message))[-1]
 try:
  model=mujoco.MjModel.from_xml_path(str(xml));data=mujoco.MjData(model);mujoco.mj_forward(model,data)
  server.scene.add_frame('/world',show_axes=False);handles,_=ref._add_model_geometries(server,model,data,root_path='/world')
  buffers=[];expected=dict(messages=[m.as_serializable_dict(buffers) for m in captured],buffers=[bytes(b).hex() for b in buffers]);(out/f'{case}_reference.json').write_text(json.dumps(expected))
  q=np.tile(model.qpos0,(6,1));velocity=np.random.default_rng(99).normal(0,.1,model.nv);mujoco.mj_integratePos(model,q[2],velocity,.1);q[1,0]+=1e-9;q[3]=q[2];q[3,0]+=1e-10;q[4]=q[2];q[4,0]+=1e-4;np.savez(out/f'{case}_q.npz',qpos=q)
  expected['frames']=[]
  for row in q:
   captured.clear();data.qpos[:]=row;mujoco.mj_forward(model,data)
   for body,handle in handles:
    handle.position=np.asarray(data.xpos[body],dtype=np.float32);handle.wxyz=ref._mat_to_wxyz(data.xmat[body])
   expected['frames'].append([m.as_serializable_dict([]) for m in captured])
 finally:server.stop()
 expected=json.loads(json.dumps(expected));(out/f'{case}_reference.json').write_text(json.dumps(expected))
 dest=out/f'{case}_native.json';subprocess.run([str(binary),str(xml),str(dest),str(out/f'{case}_q.npz')],check=True);actual=json.loads(dest.read_text())
 assert len(actual['messages'])==len(expected['messages']),(case,len(actual['messages']),len(expected['messages']))
 for i,(a,b) in enumerate(zip(actual['messages'],expected['messages'])):assert a==b,(case,i,a,b)
 assert actual['buffers']==expected['buffers'],(case,'buffers')
 assert actual['frames']==expected['frames'],(case,'frame updates',[(i,len(a),len(b)) for i,(a,b) in enumerate(zip(actual['frames'],expected['frames'])) if a!=b])
 reports.append(dict(case=case,geoms=model.ngeom,messages=len(expected['messages']),binary_buffers=len(buffers),messages_and_binary_exact=True,frame_updates_exact=6));print(reports[-1],flush=True)
(out/'report.json').write_text(json.dumps(reports,indent=2))
