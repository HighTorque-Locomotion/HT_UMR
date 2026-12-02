"""Offline pinned CPython Unicode properties for exact contextual str.lower()."""
import ctypes,sys
from pathlib import Path
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
for prop in ('Cased','CaseIgnorable'):
 fn=getattr(ctypes.pythonapi,'_PyUnicode_Is'+prop);fn.argtypes=[ctypes.c_uint];fn.restype=ctypes.c_int
 ranges=[];start=None
 for cp in range(0x110001):
  yes=cp<0x110000 and fn(cp)
  if yes and start is None:start=cp
  elif not yes and start is not None:ranges.append((start,cp-1));start=None
 (out/('unicode_'+prop.lower()+'.inc')).write_text('// CPython '+sys.version.split()[0]+' offline Unicode property ranges.\n'+''.join('{%d,%d},\n'%r for r in ranges))
