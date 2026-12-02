"""Offline codegen of pinned Viser defaults and unchanged UMR browser JavaScript."""
import ast,json,sys
from pathlib import Path
capture,source,dest=map(Path,sys.argv[1:]);templates=json.loads(capture.read_text())['templates'];values={}
for name in ('markdown','folder','button','slider_int','slider_float','checkbox','dropdown','html'):
 m=templates[name]['messages'][0];m.pop('uuid');m.pop('container_uuid');values[name]=m
(dest/'viser_gui_defaults.inc').write_text('// Viser 1.1.1 defaults captured offline; no runtime Python.\nR"UMR('+json.dumps(values,separators=(',',':'))+')UMR"\n')
tree=ast.parse(source.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_install_keyboard_shortcuts');script=next(n.value.func.value.value for n in fn.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='script' for t in n.targets))
(dest/'viser_keyboard.inc').write_text('// Unchanged browser JavaScript from scripts/viser_mujoco_viewer.py.\nR"UMR('+script+')UMR"\n')
