"""Offline fixed-angle constants used by trimesh capsule(count=[16,32])."""
import sys
from pathlib import Path
import numpy as np
latitude=np.concatenate((np.linspace(-np.pi/2,0,9),np.linspace(0,np.pi/2,9)))
longitude=np.linspace(0,np.pi*2,33)[:32]
text='// Generated fixed NumPy 1.26.4 angles, no motion/model inputs.\n'
for name,angles in [('latitude',latitude),('longitude',longitude)]:
 text+=f'static constexpr double {name}[{len(angles)}][2] = {{\n'
 text+=''.join('  {'+repr(float(c))+', '+repr(float(s))+'},\n' for c,s in zip(np.cos(angles),np.sin(angles)))+'};\n'
Path(sys.argv[1]).write_text(text)
