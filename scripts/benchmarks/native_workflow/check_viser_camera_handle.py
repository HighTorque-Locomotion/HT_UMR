"""Actual Viser CameraHandle setters, orientation math, messages and rollback."""
import json,sys,subprocess,types
from pathlib import Path
import numpy as np
from viser._viser import CameraHandle
binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);messages=[];client=types.SimpleNamespace(_websock_connection=types.SimpleNamespace(queue_message=messages.append));camera=CameraHandle(client)
state=camera._state;state.position=np.array([3.,4.,5.]);state.look_at=np.array([0.,0.,1.]);state.up_direction=np.array([0.,0.,1.]);state.wxyz=np.array([1.,0.,0.,0.]);state.update_timestamp=1.
rng=np.random.RandomState(123);events=[];expected=[]
for i in range(1000):
 kind=('position','look_at','up_direction')[i%3];value=rng.normal(size=3)*3
 if i%31==0:value=getattr(camera,kind).copy()
 if i%47==0 and kind=='up_direction':value=state.look_at-state.position
 if i%53==0 and kind=='look_at':value=state.position.copy()
 if i%59==0 and kind=='up_direction':value=np.zeros(3)
 events.append(dict(kind=kind,value=value.tolist()));messages.clear();error=None
 try:setattr(camera,kind,value)
 except Exception as e:error=type(e).__name__
 expected.append({**{k:getattr(camera,k).tolist() for k in ('position','look_at','up_direction','wxyz')},'messages':json.loads(json.dumps([m.as_serializable_dict([]) for m in messages])),'error':error})
request=out/'request.json';request.write_text(json.dumps(events));dest=out/'native.json';subprocess.run([str(binary.resolve()),str(request),str(dest)],check=True);actual=json.loads(dest.read_text());(out/'reference.json').write_text(json.dumps(expected))
for i,(a,b) in enumerate(zip(actual,expected)):
 assert a==b,(i,events[i],a,b)
 for key in ('position','look_at','up_direction','wxyz'):assert np.asarray(a[key],np.float64).tobytes()==np.asarray(b[key],np.float64).tobytes(),(i,key)
report=dict(events=len(events),state_quaternion_bytes_and_messages_exact=True,rollback_errors=sum(e['error'] is not None for e in expected));(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
