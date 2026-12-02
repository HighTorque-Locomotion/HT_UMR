"""Byte-exact snapshot compositing and Pillow 13.0.0 RGB Lanczos resampling."""
import json,sys,subprocess
from pathlib import Path
import numpy as np
from PIL import Image
binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);rng=np.random.RandomState(123);reports=[]
cases=[(1,1,3,7,9),(7,9,4,7,9),(15,17,3,31,35),(31,35,4,15,17),(100,10,3,10,20),(10,100,4,20,10),(40,40,4,8,8),(63,65,3,60,60),(360,640,4,180,320),(1440,2560,4,720,1280),(8,8,4,1,1),(7,9,3,7,9)]
for case,(h,w,c,oh,ow) in enumerate(cases):
 image=rng.randint(0,256,(h,w,c),dtype=np.uint8)
 if c==4:
  alpha=image[...,3:4].astype(np.float32)/255.;rgb=np.clip(np.rint(image[...,:3].astype(np.float32)*alpha+255.*(1.-alpha)),0.,255.).astype(np.uint8)
 else:rgb=image.copy()
 resized=np.asarray(Image.fromarray(rgb,mode='RGB').resize((ow,oh),resample=Image.Resampling.LANCZOS))
 req=out/f'{case}.npz';np.savez(req,image=image);dest=out/f'{case}_native.npz';subprocess.run([str(binary.resolve()),str(req),str(dest),str(ow),str(oh)],check=True)
 with np.load(dest) as actual:
  for key,expected in (('rgb',rgb),('resized',resized)):assert actual[key].dtype==expected.dtype and actual[key].shape==expected.shape and actual[key].tobytes()==expected.tobytes(),(case,key,int(np.count_nonzero(actual[key]!=expected)))
 reports.append(dict(case=case,input=[h,w,c],output=[oh,ow,3],rgb_and_resize_bytes_exact=True))
(out/'report.json').write_text(json.dumps(reports,indent=2));print(reports)
