"""Exercise actual async replay generators, including coalesced holes and live tail."""
import asyncio,json,subprocess,sys
from pathlib import Path
from viser import _messages as m
from viser.infra._async_message_buffer import AsyncMessageBuffer
binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
async def run(persistent,n,live):
 b=AsyncMessageBuffer(asyncio.get_running_loop(),persistent);events=[];expected={};payloads={}
 def push(name,x,exclude=None):
  msg=m.SetPositionMessage(name=name,position=(x,0,0));msg.excluded_self_client=exclude
  data=dict(type='SetPositionMessage',name=name,position=[x,0,0],owner='');payloads[id(msg)]=data
  event=dict(message=data)
  if exclude is not None:event['exclude']=exclude
  events.append(event);b.push(msg)
 for i in range(n):push(str(i),i,7 if i%11==0 else None)
 gen=b.window_generator(7,m.ReplayDoneMessage());events.append(dict(op='connect'))
 for i in range(live):push(str(i),i+1000)
 if n:
  # Coalescing can remove pending backlog entries, but never move the marker.
  push(str(n//2),-1)
 for k in range((n+live)//100+5):
  if k and not b.message_from_id and not persistent:break
  try:w=await asyncio.wait_for(anext(gen),.1)
  except asyncio.TimeoutError:break
  events.append(dict(op='window',persistent=persistent));expected[len(events)-1]=dict(messages=[dict(type='ReplayDoneMessage') if isinstance(x,m.ReplayDoneMessage) else payloads[id(x)] for x in w],cursor=b.generator_cursors[7])
 await gen.aclose();b.set_done()
 stem=f'{int(persistent)}_{n}_{live}';req=out/(stem+'.json');req.write_text(json.dumps(events));dest=out/(stem+'_native.json')
 subprocess.run([str(binary.resolve()),str(req),str(dest)],check=True);actual=json.loads(dest.read_text())
 for i,e in expected.items():assert actual[i]==e,(stem,i,actual[i],e)
 return dict(persistent=persistent,backlog=n,live=live,windows=len(expected),messages_and_cursors_exact=True)
async def main():
 reports=[]
 for p in (True,False):
  for n,l in ((0,0),(0,5),(127,0),(128,0),(129,30),(400,70),(400,450)):
   reports.append(await run(p,n,l))
 (out/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
asyncio.run(main())
