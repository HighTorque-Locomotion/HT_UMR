#!/usr/bin/env python3
"""Generate diagnostic commands only; never launches numerical work."""
import argparse,json,pathlib,shlex
p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
s=pathlib.Path('/home/sunteng/HPXLoco_ht/native_full_20261201');w=s/'closeout_20261204/resources_prepared';dest=s/'closeout_20261204/resources_diagnostic_v1';tools=s/'scripts/benchmarks/native_workflow';py='/home/sunteng/HPXLoco_ht/UMR/.venv/bin/python';r='/home/sunteng/HPXLoco_ht/native_exact_20261201/repo';f=s/'parallel_execution_20261203/final_artifacts_audit.y7dnepn0'
def write(name,value):(a.out/name).write_text(json.dumps(value,indent=2)+'\n')
rows=[]
for name,executor in [('independent_process8','process'),('independent_thread8','thread'),('raw_gpu8','thread')]:
 gpu=name.startswith('raw')
 case=dict(name=name,executor=executor,workers=8)
 if gpu:case.update(backend='gpu',batch_size=8,wait_us=100,streams=1,source_workers=4)
 write(name+'_cases.json',[case])
 cmd=['taskset','-c','0,2,4,6,8,10,12,14','env','OPENBLAS_CORETYPE=Haswell','VECLIB_MAXIMUM_THREADS=1','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1','NUMEXPR_NUM_THREADS=1','BLIS_NUM_THREADS=1',py,str(tools/('measure_production_parallel.py' if gpu else 'measure_independent_pipelines.py')),'--root',r,'--cases',str(w/(name+'_cases.json')),'--baseline',name,'--rounds','0','--timeout','1200','--out',str(dest/name/'benchmark')]
 if gpu:cmd+=['--native',str(s/'parallel_build/umr-native'),'--work',str(s/'parallel_execution_20261203/raw_production_source_thread_8'),'--cubin',str(f/'normal_jacobian.cubin')]
 else:cmd+=['--work',str(s/'independent_pipeline_20261203/work8'),'--native',str(s/'parallel_build/umr-native')]
 write(name+'_command.json',cmd)
 rows.append(dict(name=name,command_json=str(w/(name+'_command.json')),resource_report=str(dest/name/'resources.json'),scope='raw full-source complete export, one GPU solver coordinator with eight solver threads; four configured source workers' if gpu else 'eight independent complete native pipelines, original CUDA source preprocessing retained'))
write('commands.json',dict(purpose='diagnostic_only_not_speed_measurement',runs=rows,interval_seconds=0.5,notes=['Each run separately samples full eight-trajectory rounds=0 correctness workload.','Includes offline helper plus native descendants; excludes sampler itself.','CPU cases still use configured CUDA SMPL-X source; collect GPU memory too.','All cases include original full source preprocessing and export. GPU uses staged architecture with four configured source workers; CPU cases use independent complete pipelines.','RSS sums shared mappings; prefer complete PSS. Peaks are sampled lower bounds.']))
lines=['#!/usr/bin/env bash','set -euo pipefail',f'exec 9>{shlex.quote(str(s/"parallel_execution_20261203/formal_machine.lock"))}','flock -n 9',f'[[ ! -e {shlex.quote(str(dest))} ]] || {{ echo "Output already exists" >&2; exit 1; }}',f'mkdir -p {shlex.quote(str(dest))}',f'{shlex.quote(py)} {shlex.quote(str(w/"tools/check_workload.py"))} > {shlex.quote(str(dest/"workload.json"))}']
for row in rows:
 monitor=[py,str(tools/'measure_parallel_resources.py'),'--command-json',row['command_json'],'--out',row['resource_report'],'--interval','0.5']
 lines += [f'mkdir -p {shlex.quote(str(dest/row["name"]))}',shlex.join(monitor)+f' > {shlex.quote(str(dest/row["name"]/"monitor.log"))} 2>&1']
lines += [f'{shlex.quote(py)} {shlex.quote(str(w/"tools/validate_resources.py"))} {shlex.quote(str(dest))}']
(a.out/'run_resources.sh').write_text('\n'.join(lines)+'\n');(a.out/'run_resources.sh').chmod(0o755)
