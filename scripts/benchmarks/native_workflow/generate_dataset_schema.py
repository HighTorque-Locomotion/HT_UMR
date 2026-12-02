"""Offline extraction of the original dataset CLI and constant robot poses."""
import argparse,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[3];sys.path[:0]=[str(root/'scripts'),str(root)]
import build_correspondence_ae_dataset as ref
parse=argparse.ArgumentParser.parse_args
argparse.ArgumentParser.parse_args=lambda self,*a,**kw:self
try:parser=ref.parse_args()
finally:argparse.ArgumentParser.parse_args=parse
def value(v):
 if isinstance(v,Path):
  try:return {'root_path':str(v.relative_to(root))}
  except ValueError:return str(v)
 if isinstance(v,dict):return {k:value(x) for k,x in v.items()}
 if isinstance(v,(tuple,list)):return [value(x) for x in v]
 return v
flags=[]
for a in parser._actions:
 if isinstance(a,argparse._HelpAction):continue
 flags.append(dict(flags=a.option_strings,dest=a.dest,type=a.type.__name__ if a.type else 'str',action='store_true' if isinstance(a,argparse._StoreTrueAction) else 'store_false' if isinstance(a,argparse._StoreFalseAction) else 'store',default=value(a.default),choices=value(a.choices),required=a.required,nargs=a.nargs))
data={'flags':flags,'robots':{k:value(vars(v)) for k,v in ref.SUPPORTED_ROBOT_SAMPLE_SPECS.items()},'g1_qpos':value({**ref.G1_TPOSE_QPOS,**ref.G1_BRAINCO_HAND_TPOSE_QPOS}),'g1_mimic':value(ref.G1_BRAINCO_HAND_MIMIC_QPOS),'piplus_qpos':value(ref.PIPLUSPRO_TPOSE_QPOS)}
(root/'native/include/umr/dataset_argument_schema.inc').write_text('// Generated offline from original dataset CLI and pose constants.\nR"UMR('+json.dumps(data,separators=(',',':'))+')UMR"\n')
print(len(flags),'flags;',len(data['robots']),'additional robots')
