"""Offline-only relocation of byte-identical historical acceleration builds.

The frozen reference is never modified. A copied original acceleration package
can hold its build products elsewhere; all source hashes are checked before use.
No numerical function is patched by this harness.
"""
import hashlib,importlib,os,runpy,sys
from pathlib import Path

def prepare(root):
 external=os.environ.get('UMR_LEGACY_ORACLE_BUILD')
 if not external:return
 root=Path(root);parent=Path(external);package=parent/'umr_acceleration';original=root/'scripts/umr_acceleration'
 names=[str(p.relative_to(original)) for p in original.glob('*.py')]
 names+=['batch.cpp','native_pins.json','clarabel_core/Cargo.toml','clarabel_core/Cargo.lock','clarabel_core/src/lib.rs']
 for name in names:
  assert hashlib.sha256((package/name).read_bytes()).digest()==hashlib.sha256((original/name).read_bytes()).digest(),('changed oracle source',name)
 if 'umr_acceleration' in sys.modules:
  assert Path(sys.modules['umr_acceleration'].__file__).parent.resolve()==package.resolve(),'oracle already loaded from another path'
 else:
  sys.path.insert(0,str(parent));importlib.import_module('umr_acceleration')

def command(root,script,args):
 return [sys.executable,str(Path(__file__).resolve()),'--run',str(root),str(script),*args]

if __name__=='__main__':
 assert sys.argv[1]=='--run'
 root=Path(sys.argv[2]);script=Path(sys.argv[3]);args=sys.argv[4:]
 sys.path[:0]=[str(root/'scripts'),str(root)]
 prepare(root)
 sys.argv=[str(script),*args]
 runpy.run_path(str(script),run_name='__main__')
