import json,subprocess,sys,tempfile
from pathlib import Path
binary,root=sys.argv[1:];cases=0
with tempfile.TemporaryDirectory() as temp:
 for cmd,script,required in [('capture-regions','capture.py',['--config','missing.json','--slots','missing.npz']),('prepare-regions','prepare.py',['--mapping','missing.npz','--mapping-report','missing.json','--slots','missing.npz'])]:
  for flags in [required+['--out='+temp],required+['--out',temp],['--out',temp],required+['--out',temp,'--max-frames','1']]:
   results=[]
   for prefix in [[sys.executable,str(Path(root)/'scripts/local_regions'/script)],[binary,cmd,'--root',root]]:
    p=subprocess.run(prefix+flags,capture_output=True,text=True);results.append(p)
   assert all(p.returncode>0 for p in results),(cmd,flags,results)
   # Existing output must win over loading the missing inputs after a valid parse.
   if len(flags)==len(required)+1 or len(flags)==len(required)+2:
    assert all('FileExistsError' in p.stderr for p in results),(cmd,flags,[p.stderr for p in results])
   else:assert all(p.returncode==2 for p in results),(cmd,flags,[p.returncode for p in results])
   cases+=1
print(json.dumps(dict(cases=cases,exact_failure_order=True)))
