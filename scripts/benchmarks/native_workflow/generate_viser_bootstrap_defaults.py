"""Freeze bootstrap protocol constants from pinned Viser API captures."""
import json,sys
from pathlib import Path
bootstrap,templates,dest=map(Path,sys.argv[1:]);a=json.loads(bootstrap.read_text());b=json.loads(templates.read_text())
value=dict(bootstrap=a['messages'],theme=b['templates']['theme']['messages'],up=b['templates']['up']['messages'])
for group in value.values():
 for m in group:
  if 'run_id' in m:m['run_id']='__RUN_ID__'
  if m['type']=='SetGuiPanelLabelMessage':m['label']='__LABEL__'
dest.write_text('// Pinned Viser 1.1.1 bootstrap metadata, generated offline.\nR"UMR('+json.dumps(value,separators=(',',':'))+')UMR"\n')
