"""Compare all repository config files against the frozen config loader."""
from pathlib import Path
import importlib.util
import json
import subprocess
import sys
root=Path(sys.argv[2]).resolve()
spec=importlib.util.spec_from_file_location('reference',Path(__file__).resolve().parents[3]/'scripts/humanoid_retarget_config.py')
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
ref.ROOT=root;ref.DEFAULT_CONFIG=root/'humanoid_retarget_defaults.json';ref.ROBOT_CONFIG_DIR=root/'robot_configs';ref.LEGACY_ROBOT_CONFIG_DIR=root/'configs'
def ordered(v):
    if isinstance(v,dict):return [(k,ordered(x)) for k,x in v.items()]
    if isinstance(v,list):return [ordered(x) for x in v]
    return (type(v).__name__,v)
files=sorted(root.glob('humanoid_retarget_defaults*.json'))+sorted((root/'robot_configs').rglob('*.json'))
results=[]
for path in files:
    failure=None
    try:expected=ref.load_config(path)
    except Exception as e:failure=type(e).__name__
    p=subprocess.run([sys.argv[1],'inspect-config','--root',str(root),str(path)],text=True,capture_output=True)
    if failure:
        assert p.returncode==1 and json.loads(p.stderr)['error']==failure,(path,p.stderr,failure)
    else:
        assert p.returncode==0,(path,p.stderr)
        assert ordered(json.loads(p.stdout))==ordered(expected),path
    results.append(dict(path=str(path.relative_to(root)),equal=True,expected_error=failure))
report=dict(cases=len(results),equal=True,records=results)
if len(sys.argv)>3:Path(sys.argv[3]).write_text(json.dumps(report,indent=2)+'\n')
print(f'{len(results)} repository JSON configurations matched reference')
