import pathlib, subprocess, sys, tempfile
import joblib, numpy as np
import ctypes, ctypes.util
exe=sys.argv[1]
with tempfile.TemporaryDirectory() as d:
 p=pathlib.Path(d)
 for protocol, compression in ((p,c) for p in (2,3,4,5) for c in (0,"zlib","gzip","bz2","xz","lzma","lz4")):
  values={'poses':np.arange(165*13,dtype=np.float32).reshape(13,165),'trans':np.asfortranarray(np.arange(39,dtype=np.float64).reshape(13,3)), 'empty':np.empty((0,3),np.float32), 'big_endian':np.arange(19,dtype='>f8'),'scalar':np.array(30.),'gender':np.array('neutral')}
  src=p/f'{protocol}.pkl'; dst=p/f'{protocol}.npz'
  if compression == "lz4":
   joblib.dump(values,src,protocol=protocol,compress=0)
   raw=src.read_bytes(); lib=ctypes.CDLL(ctypes.util.find_library("lz4"))
   lib.LZ4F_compressFrameBound.argtypes=[ctypes.c_size_t,ctypes.c_void_p]
   lib.LZ4F_compressFrameBound.restype=ctypes.c_size_t
   lib.LZ4F_compressFrame.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p]
   lib.LZ4F_compressFrame.restype=ctypes.c_size_t
   capacity=lib.LZ4F_compressFrameBound(len(raw),None); buffer=ctypes.create_string_buffer(capacity)
   size=lib.LZ4F_compressFrame(buffer,capacity,raw,len(raw),None)
   assert size<=capacity
   src.write_bytes(buffer.raw[:size])
  else:
   joblib.dump(values,src,protocol=protocol,compress=compression)
  expected={k:v.astype(v.dtype.newbyteorder("=")) for k,v in values.items()}
  subprocess.run([exe,str(src),str(dst)],check=True)
  with np.load(dst) as actual:
   for k,v in expected.items():
    assert actual[k].dtype==v.dtype and actual[k].shape==v.shape and actual[k].tobytes()==v.tobytes(),k
  print('exact',protocol,compression,flush=True)
