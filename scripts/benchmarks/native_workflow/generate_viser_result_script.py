"""Preserve the original browser-only dropdown JavaScript; offline codegen."""
import ast,sys
from pathlib import Path
source,dest=map(Path,sys.argv[1:]);tree=ast.parse(source.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_install_result_dropdown_scrollbar');script=next(n.value.func.value.value for n in fn.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='script' for t in n.targets));dest.write_text('// Unchanged scripts/viser_result_folder.py browser JavaScript.\nR"UMR('+script+')UMR"\n')
