"""Compare queue transitions and decoded PNG pixels to the frozen Python viewer."""
import json,sys,subprocess,queue
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
binary,repo,out=map(Path,sys.argv[1:]);binary=binary.resolve();out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
reports=[]
for capacity in (1,6):
 for saturated in (False,True):
  events=[{'kind':'submit','id':i} for i in range(capacity+2)]
  if not saturated:events += [{'kind':'take'},{'kind':'written'}]
  events += [{'kind':'drop'},{'kind':'close'},{'kind':'close'},{'kind':'submit','id':99}]+[{'kind':'take'} for _ in range(capacity+2)]
  writer=ref.AsyncVideoWriter.__new__(ref.AsyncVideoWriter);writer.queue=queue.Queue(maxsize=capacity);writer.submitted=writer.written=writer.dropped=0;writer._closed=False
  expected=[]
  for event in events:
   row={};kind=event['kind']
   if kind=='submit':row['accepted']=writer.submit(event['id'])
   elif kind=='take':
    try:
     item=writer.queue.get_nowait();writer.queue.task_done();row['take']='stop' if item is None else item
    except queue.Empty:row['take']='empty'
   elif kind=='written':writer.written+=1
   elif kind=='drop':writer.drop_frame()
   elif kind=='close':writer.close_async()
   row.update(submitted=writer.submitted,written=writer.written,dropped=writer.dropped,queued=writer.queue.qsize(),closed=writer._closed,can_accept=writer.can_accept());expected.append(row)
  name=f'queue_{capacity}_{int(saturated)}';request=out/(name+'.json');result=out/(name+'_native.json');request.write_text(json.dumps(dict(capacity=capacity,events=events)))
  subprocess.run([str(binary),str(request),str(result)],check=True);actual=json.loads(result.read_text());assert actual==expected,(name,actual,expected)
  reports.append(dict(case=name,events=len(events),exact=True))
for h,w in ((1,1),(17,31),(1440,2560)):
 a=np.random.default_rng(1).integers(0,256,(h,w,3),dtype=np.uint8);name=f'png_{w}x{h}';np.save(out/(name+'.npy'),a)
 imageio.imwrite(out/(name+'_ref.png'),a);subprocess.run([str(binary),'png',str(out/(name+'.npy')),str(out/(name+'_native.png'))],check=True)
 b=imageio.imread(out/(name+'_native.png'));assert b.dtype==a.dtype and b.shape==a.shape and b.tobytes()==a.tobytes()
 reports.append(dict(case=name,pixels_exact=True,encoded_bytes_exact=(out/(name+'_ref.png')).read_bytes()==(out/(name+'_native.png')).read_bytes()))
(out/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
