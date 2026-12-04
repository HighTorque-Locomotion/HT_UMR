#!/usr/bin/env python3
import json,pathlib
s=pathlib.Path('/home/sunteng/HPXLoco_ht/native_full_20261201')
a=json.loads((s/'independent_pipeline_20261203/work8/golden_manifest.json').read_text());b=json.loads((s/'parallel_execution_20261203/final_artifacts_audit.y7dnepn0/manifest_full_source.json').read_text());source=json.loads(pathlib.Path(a['source_manifest']).read_text())
identity=lambda data:{j['id']:(j['frames'],j['input_paths']['motion']) for j in data['jobs']}
assert identity(source)==identity(b)
assert {j['id']:j['frames'] for j in a['jobs']}=={j['id']:j['frames'] for j in b['jobs']}
assert len(b['jobs'])==8
assert sum(j['frames'] for j in b['jobs'])==38793
raw=s/'parallel_execution_20261203/raw_production_source_thread_8'
c=json.loads((raw/'golden_manifest.json').read_text()); raw_source=json.loads(pathlib.Path(c['source_manifest']).read_text())
assert identity(raw_source)==identity(source)
assert {j['id']:j['frames'] for j in c['jobs']}=={j['id']:j['frames'] for j in a['jobs']}
for folder in [raw,s/'independent_pipeline_20261203/work8']:
 base=json.loads((folder/'batch_base.json').read_text());robot=json.loads((folder/'robot_config.json').read_text())
 source_cfg=dict(robot.get('retarget',{}),**base.get('retarget',{}))
 assert source_cfg['smplx_batch_size']==120 and source_cfg['smplx_batch_size_max']==120
print(json.dumps(dict(exact=True,jobs=identity(b),frames=sum(j['frames'] for j in b['jobs']),note='Same eight motions/38793 frames; all full-source export, independent CPU vs staged GPU architecture'),indent=2))
