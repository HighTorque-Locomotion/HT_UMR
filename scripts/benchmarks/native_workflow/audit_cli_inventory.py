"""Static native CLI declaration audit; NOT an execution/equivalence test."""
import json,re,sys
from pathlib import Path
root=Path(__file__).resolve().parents[3]
contract=json.loads((root/'native/feature_contract.json').read_text())
schemas={
 'build_correspondence_ae_dataset.py':'dataset_argument_schema.inc',
 'retarget_character_to_humanoid_surface_vector.py':'character_argument_schema.inc',
 'retarget_smpl_to_humanoid_surface_vector.py':'argument_schema.inc',
 'retarget_smpl_to_humanoid_surface_vector_batch.py':'argument_schema.inc',
 'humanoid_retarget_pipeline_batch.py':'batch_argument_schema.inc',
 'train_correspondence_template_residual_ae.py':'training_argument_schema.inc',
 'visualize_robot_retarget_result.py':'view_argument_schema.inc',
}
report={'kind':'static_declarations_only','entries':[]}
for entry in contract['entrypoints']:
 name=Path(entry['source']).name
 if name not in schemas:continue
 f=root/'native/include/umr'/schemas[name];text=f.read_text()
 schema=json.loads(text[text.index('({')+1:text.rindex('})')+1])
 flags={flag for option in schema['flags'] for flag in option['flags']}
 # argparse BooleanOptionalAction also accepts a generated --no-* spelling.
 for option in schema['flags']:
  if option.get('action')=='BooleanOptionalAction':flags.update('--no-'+flag[2:] for flag in option['flags'] if flag.startswith('--'))
 missing=[flag for option in entry['options'] for flag in option['flags'] if flag.startswith('-') and flag not in flags]
 report['entries'].append({'source':entry['source'],'native_schema':str(f.relative_to(root)),'declared_options':len(entry['options']),'missing_flags':missing})
assert all(not e['missing_flags'] for e in report['entries']),report
text=json.dumps(report,indent=2)+'\n'
if len(sys.argv)>1:Path(sys.argv[1]).write_text(text)
else:print(text,end='')
