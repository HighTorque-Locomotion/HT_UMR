"""PNG file bytes, including filtering, zlib stream and IDAT boundaries."""
import json,sys,subprocess
from pathlib import Path
import numpy as np,imageio.v3 as iio
binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);rng=np.random.RandomState(77);reports=[];case=0
for h,w in ((1,1),(17,31),(108,192),(256,512),(1440,2560)):
 for pattern in ('random','solid','gradient'):
  pixels=rng.randint(0,256,(h,w,3),dtype=np.uint8) if pattern=='random' else np.full((h,w,3),127,np.uint8) if pattern=='solid' else np.broadcast_to(np.arange(w,dtype=np.uint8)[None,:,None],(h,w,3)).copy()
  req=out/f'{case}.npz';np.savez(req,image=pixels);dest=out/f'{case}.png';subprocess.run([str(binary.resolve()),str(req),str(dest)],check=True);expected=iio.imwrite('<bytes>',pixels,extension='.png');(out/f'{case}_reference.png').write_bytes(expected);actual=dest.read_bytes();assert actual==expected,(case,len(actual),len(expected),next((i for i,(a,b) in enumerate(zip(actual,expected)) if a!=b),None))
  reports.append(dict(case=case,height=h,width=w,pattern=pattern,png_file_bytes_exact=True));case+=1
(out/'report.json').write_text(json.dumps(reports,indent=2));print(reports)
