"""Compare browser RGB/RGBA PNG and RGB JPEG decoding with imageio/Pillow."""
import json,sys,subprocess,io
from pathlib import Path
import numpy as np,imageio.v3 as iio
from PIL import Image,PngImagePlugin
binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);reports=[];rng=np.random.RandomState(55);case=0
for h,w in ((1,1),(17,31),(108,192)):
 for channels in (3,4):
  pixels=rng.randint(0,256,(h,w,channels),dtype=np.uint8);image=Image.fromarray(pixels)
  for extension in ('png','jpeg'):
   if extension=='jpeg' and channels==4:continue
   for variant in range(3):
    path=out/f'{case}.{extension}';options=dict(compress_level=variant*3) if extension=='png' else dict(quality=(50,85,95)[variant],subsampling=variant,progressive=bool(variant%2));image.save(path,**options)
    expected=iio.imread(path);dest=out/f'{case}_native.npz';subprocess.run([str(binary.resolve()),str(path),str(dest)],check=True)
    with np.load(dest) as z:actual=z['image'];assert actual.dtype==expected.dtype and actual.shape==expected.shape and actual.tobytes()==expected.tobytes(),(case,int(np.count_nonzero(actual!=expected)))
    reports.append(dict(case=case,format=extension,variant=variant,shape=list(expected.shape),decoded_bytes_exact=True));case+=1
(out/'report.json').write_text(json.dumps(reports,indent=2));print(reports)
