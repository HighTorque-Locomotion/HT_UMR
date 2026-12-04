"""Offline acceptance for the eight complete motions; never mounted into bwrap."""
import argparse,hashlib,json,re,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser()
for key in ('fixture','output','report'):p.add_argument('--'+key,type=Path,required=True)
a=p.parse_args()
jobs=json.loads((a.fixture/'golden_manifest.json').read_text())['jobs']
inventory=json.loads((a.fixture/'motion_inventory.json').read_text())['motion_templates']
assert len(jobs)==len(inventory)==8
summaries=list(a.output.rglob('batch_summary.json'));assert len(summaries)==1
s=json.loads(summaries[0].read_text());g=s.get('gpu_normal_jacobian',{})
r={'accepted':False,'frames':sum(j['frames'] for j in jobs),'jobs':{},'summary':s}
expected={a.output/j['production_output'] for j in jobs}
r['output_set_exact']=set(a.output.rglob('*.npz'))==expected
for j in jobs:
 golden=Path(j['golden']);assert hashlib.sha256(golden.read_bytes()).hexdigest()==j['sha256']
 detail=a.report.parent/(j['id']+'_parity.json')
 c=subprocess.run([sys.executable,str(Path(__file__).with_name('compare_npz.py')),str(golden),str(a.output/j['production_output']),str(detail)])
 r['jobs'][j['id']]={'exact':c.returncode==0,'frames':j['frames'],'detail':str(detail)}
r['worker_contract']=s.get('cpu_executor')=='thread' and s.get('workers')==8 and s.get('source_executor')=='thread' and s.get('source_feature_workers_per_gpu')==4 and s.get('source_feature_feeders')==4 and s.get('reference_source_cache') is True
r['all_completed']=len(s.get('results',[]))==8 and all(x.get('status')=='ok' for x in s['results'])
r['gpu_aggregation']=g.get('requests',0)>g.get('batches',0)>0 and g.get('max_requests_per_batch',0)>1 and g.get('slots',0)>0 and g.get('device')==0 and len(g.get('per_stream_requests',[]))==len(g.get('per_stream_batches',[]))==1 and sum(g['per_stream_requests'])==g['requests'] and sum(g['per_stream_batches'])==g['batches']
trace=(a.output.parent/'runtime.trace').read_text()
r['packaged_cubin_opened']=any('"/opt/umr/share/umr/cuda/normal_jacobian.cubin"' in line and re.search(r'= [0-9]+$',line) for line in trace.splitlines())
# CLI launch identity and thread executor contracts; syscall trace is retained.
r['native_exec_count']=len(re.findall(r'execve\("/opt/umr/bin/umr-native"',trace))
r['no_worker_exec']=r['native_exec_count']==1 and 'pipeline-worker' not in trace and 'batch-worker' not in trace

def audit_source_batches(observed, expected_motions, requested_batch, maximum_batch, device='cuda:0', base_batch=32):
    """Qualify the executed source batches, including ordinary short final blocks."""
    result = {'exact': False, 'errors': [], 'motions': {}}
    errors = result['errors']
    expected = {str(Path(path).resolve()): frames for path, frames in expected_motions.items()}
    if (not expected or len(expected) != len(expected_motions)
            or type(requested_batch) is not int or requested_batch < 1
            or type(maximum_batch) is not int or maximum_batch < requested_batch
            or type(base_batch) is not int or base_batch < 1
            or any(type(frames) is not int or frames < 1 for frames in expected.values())):
        errors.append('Invalid expected source-batch protocol')
        return result
    entries = observed.get('source_batch_audit')
    if not isinstance(entries, list) or len(entries) != len(expected):
        errors.append('Missing or unexpected source batch audit entries')
        return result
    prefix = '[SurfaceRetarget][SMPLXBatch] '
    seen = set()
    for entry in entries:
        try:
            if not isinstance(entry, dict) or entry.get('error'):
                raise ValueError('Malformed entry or source log read failure')
            motion = entry.get('motion')
            if not isinstance(motion, str) or not motion:
                raise ValueError('Missing motion identity')
            motion = str(Path(motion).resolve())
            if motion not in expected or motion in seen:
                raise ValueError('Unexpected or duplicate source motion')
            seen.add(motion)
            lines = entry.get('lines')
            if not isinstance(lines, list) or len(lines) != 2:
                raise ValueError('Expected exactly one source begin/end pair and no OOM')
            events = []
            for line in lines:
                if not isinstance(line, str) or not line.startswith(prefix):
                    raise ValueError('Malformed source audit line')
                fields = line[len(prefix):].split()
                if not fields:
                    raise ValueError('Empty source audit event')
                event, values = fields[0], {}
                for item in fields[1:]:
                    key, value = item.split('=', 1)
                    if not key or key in values:
                        raise ValueError('Duplicate or invalid source audit key')
                    if key != 'device':
                        if not re.fullmatch(r'[0-9]+', value):
                            raise ValueError('Non-integer source batch value')
                        value = int(value)
                    values[key] = value
                events.append((event, values))
            if [event for event, _ in events] != ['begin', 'end']:
                raise ValueError('Invalid source audit event order or OOM')
            begin, end = [values for _, values in events]
            frames = expected[motion]
            effective = min(requested_batch, frames)
            count = (frames + effective - 1) // effective
            tail = frames % effective or effective
            expected_begin = dict(device=device, frames=frames, requested=requested_batch,
                                  max=maximum_batch, base=base_batch,
                                  effective_initial=effective, cached_limit=0,
                                  probe_used=0, probe_maximum=0, probe_tested_limit=0,
                                  probe_limit_oom=0)
            expected_end = dict(batch_count=count, min=tail, max=effective,
                                final=effective, oom_count=0)
            exact = begin == expected_begin and end == expected_end
            result['motions'][motion] = {'exact': exact, 'begin': begin, 'end': end,
                                         'expected_begin': expected_begin, 'expected_end': expected_end}
            if not exact:
                errors.append(f'{motion}: executed source batch differs from frozen protocol')
        except (ValueError, TypeError, KeyError) as error:
            errors.append(str(error))
    if seen != set(expected):
        errors.append('Source motion coverage differs')
    result['exact'] = not errors
    return result


expected_motions={entry['motion']:job['frames'] for entry,job in zip(inventory,jobs)}
r['source_batches']=audit_source_batches(s,expected_motions,120,120)
r['accepted']=all(r[k] for k in ('output_set_exact','worker_contract','all_completed','gpu_aggregation','packaged_cubin_opened','no_worker_exec')) and r['source_batches']['exact'] and all(x['exact'] for x in r['jobs'].values())
a.report.write_text(json.dumps(r,indent=2))
print(json.dumps({'accepted':r['accepted'],'frames':r['frames'],'gpu':g}),flush=True)
if not r['accepted']:sys.exit(1)
