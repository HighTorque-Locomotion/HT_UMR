"""Run unchanged converter; optional legacy Chumpy import compatibility only."""
import sys,runpy,inspect
from pathlib import Path
converter,chumpy=sys.argv[1:3];sys.argv=[converter,*sys.argv[3:]]
if chumpy!='-':
 import numpy as np,torch,smplx
 sys.path.insert(0,chumpy)
 inspect.getargspec=inspect.getfullargspec
 for name,value in {'bool':bool,'int':int,'float':float,'complex':complex,'object':object,'str':str,'unicode':str}.items():
  if name not in np.__dict__:setattr(np,name,value)
runpy.run_path(converter,run_name='__main__')
