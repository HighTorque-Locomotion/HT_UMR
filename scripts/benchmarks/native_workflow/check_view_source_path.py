"""Directory lookup must continue past an existing non-directory candidate."""
import os,sys,json,subprocess
from pathlib import Path
import numpy as np
binary,repo,directory=map(Path,sys.argv[1:]);binary=binary.resolve();directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
root=directory/'root';root.mkdir();(root/'scene').mkdir();(directory/'scene').write_text('ordinary file shadows relative name');(directory/'direct').mkdir();ref.ROOT=root;ref.ELEMENTS_ROOT=root;os.chdir(directory)
cases=[['scene'],['missing','scene'],['scene','direct'],['direct','scene'],['missing'],[''],['/media/old/Elements/UMR/scene']];reports=[]
for paths in cases:
 fields={k:np.array(v) for k,v in zip(['source_object_dir','samp_sequence_dir','source_data'],paths)}
 expected=ref.resolve_source_data_dir(fields);actual=subprocess.check_output([str(binary),str(root),*paths],text=True).strip()
 assert actual==('' if expected is None else str(expected)),(paths,expected,actual)
 reports.append(dict(paths=paths,exact=True))
(directory/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
