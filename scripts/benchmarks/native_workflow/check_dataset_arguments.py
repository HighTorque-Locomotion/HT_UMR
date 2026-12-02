"""Every original standalone dataset CLI declaration, including variable nargs."""
import argparse,json,subprocess,sys
from pathlib import Path
root,binary,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(root/'scripts'),str(root)]
import build_correspondence_ae_dataset as ref
old=argparse.ArgumentParser.parse_args;argparse.ArgumentParser.parse_args=lambda self,*a,**k:self
try:parser=ref.parse_args()
finally:argparse.ArgumentParser.parse_args=old
cases=[[]]
for spec in parser._actions:
 if isinstance(spec,argparse._HelpAction):continue
 flag=spec.option_strings[0]
 if isinstance(spec,(argparse._StoreTrueAction,argparse._StoreFalseAction)):cases.append([flag]);continue
 vals=list(spec.choices) if spec.choices else [3 if spec.type is int else .37 if spec.type is float else '/tmp/dataset-fixture']
 cases.append([flag,*map(str,vals[:2] if spec.nargs=='+' else vals[:1])])
for i,cli in enumerate(cases):
 expected=json.loads(json.dumps(vars(parser.parse_args(cli)),default=str))
 proc=subprocess.run([str(binary),'inspect-dataset-args','--root',str(root),*cli],capture_output=True,text=True,check=True)
 assert json.loads(proc.stdout)==expected,(cli,json.loads(proc.stdout),expected)
(out/'report.json').write_text(json.dumps({'exact':True,'cases':len(cases),'declared_flags':len(cases)-1},indent=2)+'\n')
print(len(cases),'dataset CLI cases exact',flush=True)
