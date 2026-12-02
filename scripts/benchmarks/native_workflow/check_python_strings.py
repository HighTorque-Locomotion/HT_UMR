"""Python/NumPy metadata conversion oracle, independent of body-model loading."""
import json,sys,tempfile,subprocess
from pathlib import Path
import numpy as np
fixtures={}
for typ in ['U','S','i1','i2','i4','i8','u8','f2','f4','f8','bool']:
 values=['neutral','a\x00b',"x'y",'z"w'] if typ in ['U','S'] else [0,1,2,3]
 for shape in [(),(1,),(4,),(2,2),(1,2,2)]:
  fixtures[f'{typ}_{shape}']=np.array(values[:int(np.prod(shape))] if shape else values[0],dtype=typ).reshape(shape)
for dtype in ['f2','f4','f8']:
 for i,values in enumerate([[1.,1.23],[1e9,1.23],[1.,np.nan,-np.inf],[0.,-0.],[1e-5,1e-4],[1.2,1.23456789123],[-1.2,1234.56],[1e-300,1e300]]):
  fixtures[f'{dtype}_edge{i}']=np.array(values,dtype=dtype)
for i,value in enumerate([None,True,12345678901234567890123,1.2,1e20,-0.,b'a\xff\x00',"a\n'中",[1,'a'],(1,),{'x':[1,2]},[np.array([1,2])],{'a':np.array([1.2],np.float32)},(np.array(['a']),)]):
 a=np.empty((),dtype=object);a[()]=value;fixtures[f'object_scalar{i}']=a
 a=np.empty(1,dtype=object);a[0]=value;fixtures[f'object_array{i}']=a
rng=np.random.default_rng(171)
for dtype in ['f4','f8','>f4','>f8']:
 for scale in [1.,1e-6,1e6,1e10]:
  for shape in [(7,),(2,3),(2,2,3)]:
   fixtures[f'random_{dtype}_{scale}_{shape}']=(rng.normal(size=shape)*scale).astype(dtype)
fixtures['unicode_controls']=np.array(['中', '\u00a0', '\u200d', '\u2028', '\U0001f600', '\x7f', '\x00'])
for i,value in enumerate([-(1<<80),(1<<65),-(1<<1000),1<<1000,np.float32(1.2),np.float16(.1)]):
 a=np.empty((),dtype=object);a[()]=value;fixtures[f'bigint_{i}']=a
fixtures['float16_all']=np.arange(65536,dtype=np.uint16).view(np.float16)
fixtures['empty']=np.array([],dtype='U3')
fixtures['unicode_wide']=np.array(['中文名字']*30)
fixtures['emoji_wide']=np.array(['😀测试']*35)
fixtures['wide']=np.arange(60).reshape(3,20)
fixtures['summary']=np.arange(1002)
for i, values in enumerate(([1e300, 1e20], [1e300, np.nan],
                            [1e-300, 1.], [1e300, -np.inf, 0.],
                            [1e-300, 1e100, -1e-20])):
 fixtures[f'mixed_exponent_width_{i}']=np.array(values, dtype='f8')
expected={}
for name,a in fixtures.items():
 value=a.item() if not a.shape else a
 expected[name]={'npz':str(value),'items':[str(x) for x in a.reshape(-1).tolist()]}
 if a.dtype.kind!='O':expected[name]['numpy_scalars']=[str(x) for x in a.reshape(-1)]
 if a.size:expected[name]['first']=str(a.reshape(-1)[0])
with tempfile.TemporaryDirectory() as d:
 path=Path(d)/'fixtures.npz'
 if '--npy' in sys.argv:
  path=Path(d)/'npy';path.mkdir()
  members={}
  for i,(key,value) in enumerate(fixtures.items()):
   filename=f'{i:08d}.npy';np.save(path/filename,value);members[key]=filename
  (path/'manifest.json').write_text(json.dumps({'version':1,'arrays':members}))
 else:np.savez(path,**fixtures)
 r=subprocess.run([sys.argv[1],str(path)],capture_output=True,text=True)
 assert r.returncode==0,r.stderr
 actual=json.loads(r.stdout)
 failures=[]
 for key,fields in expected.items():
  for field,x in fields.items():
   y=actual.get(key,{}).get(field)
   if x==y:continue
   if isinstance(x,list) and isinstance(y,list):
    mismatches=[(i,l,r) for i,(l,r) in enumerate(zip(x,y)) if l!=r]
    failures.append((key,field,len(x),len(y),len(mismatches),mismatches[:5]))
   else:failures.append((key,field,str(x)[:300],str(y)[:300]))
 assert not failures,failures[:8]
print(json.dumps({'exact':True,'cases':len(fixtures)}))
