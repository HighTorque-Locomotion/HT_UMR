"""Offline CPython repr printability table; no Python runtime lookup."""
import sys
from pathlib import Path
ranges=[];start=None
for cp in range(0x110001):
 yes=cp<0x110000 and chr(cp).isprintable()
 if yes and start is None:start=cp
 elif not yes and start is not None:ranges.append((start,cp-1));start=None
Path(sys.argv[1]).write_text('// CPython '+sys.version.split()[0]+' offline str.isprintable ranges.\n'+''.join('{%d,%d},\n'%r for r in ranges))
