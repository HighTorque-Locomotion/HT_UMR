"""URL rows match the original Rich panel, including host discovery and forwarding."""
import sys,json,subprocess,rich
from pathlib import Path
binary,repo,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);sys.path.insert(0,str(repo/'scripts'));import viser_mujoco_viewer as ref
rows=[];reports=[]
def capture(panel):
 table=panel.renderable;rows[:]=[list(r) for r in zip(*(column._cells for column in table.columns))]
rich.print=capture
for host in ('127.0.0.1','0.0.0.0','::','::1','[::1]',' robot.local ','','\u2003robot.local\u3000'):
 for forwarded in (None,'robot.example:8080',' https://example.test/view ','\u0085https://example.test/view\u2029'):
  ref._print_viser_panel(host,8123,forwarded)
  actual=json.loads(subprocess.check_output([str(binary.resolve()),host,'8123']+([] if forwarded is None else [forwarded]),text=True));assert actual==rows,(host,forwarded,actual,rows);reports.append(dict(host=host,forwarded=forwarded,rows=actual,exact=True))
(out/'report.json').write_text(json.dumps(reports,indent=2));print(dict(cases=len(reports),rows_exact=True))
