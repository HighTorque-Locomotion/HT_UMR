#!/usr/bin/env python3
import json,pathlib,sys
root=pathlib.Path(sys.argv[1]);result={}
for name in ['independent_process8','independent_thread8','raw_gpu8']:
 d=root/name;resource=json.loads((d/'resources.json').read_text());bench=json.loads((d/'benchmark/report.json').read_text())
 assert resource['status']=='completed' and resource['command_returncode']==0,name
 if name.startswith('independent'):
  assert bench['accepted'] and bench['unchanged'] and all(x['exact'] for x in bench['warmup'].values()),name
 else:
  assert bench['unchanged'] and all(x['exact'] for x in bench['warmup'].values()),name
 result[name]={'output_parity_accepted':True,'resources':resource['summary'],'sample_count':len(resource['samples']),'scope':'offline helper and native descendants; sampled, not speed timing'}
(root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
