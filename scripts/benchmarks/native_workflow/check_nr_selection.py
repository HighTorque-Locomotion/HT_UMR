"""Offline motion collection selection oracle for raw NR roots."""
import json, subprocess, sys
from pathlib import Path
binary, repo, root, output = map(Path, sys.argv[1:])
sys.path.insert(0,str(repo/'scripts'))
import nr_source
output.mkdir(parents=True,exist_ok=False)
motions,_=nr_source.load_nr_motion_collection(root)
for index,(key,sequence) in enumerate(motions.items()):
 for explicit in (False,True):
  target=output/f'{index}_{explicit}'
  subprocess.run([str(binary),str(root),'-',str(target),'cpu',key if explicit else '',str(index)],check=True)
  actual=json.loads(Path(str(target)+'.json').read_text())
  for name,expected in dict(sequence_key=key,fps=sequence['fps'],output_up='y',human_scale=1.,human_scale_mode='off',source_format=sequence['source_format'],source_file=sequence['source_file']).items():
   assert actual[name]==expected,(name,actual[name],expected)
  print(index,explicit,'exact',flush=True)
