"""Offline differential check of the batch child-log policy (no robot assets).

Compiles the production header locally. Reference filtering is extracted unchanged
from the original Python module; tests success/failure, compact modes and tail caps.
"""
import __future__, argparse, ast, contextlib, io, json, pathlib, subprocess, tempfile, threading, time, types
p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,default=pathlib.Path(__file__).resolve().parents[3]);p.add_argument('--cxx',default='c++');a=p.parse_args()
source=(a.root/'scripts/humanoid_retarget_pipeline_batch.py').read_text()
nodes=ast.parse(source).body
ns={'PROGRESS_PREFIX':'__HUMANOID_BATCH_PROGRESS__'}
exec(compile(ast.Module(body=[n for n in nodes if isinstance(n,ast.FunctionDef) and n.name in ['compact_child_line','parse_progress_line','run_one','is_error_line']],type_ignores=[]),'<original>','exec',flags=__future__.annotations.compiler_flag),ns)
lines=['ordinary detail',' source=motion  ','', '  detail with spaces   ', 'first\rlast Error detail  ','__HUMANOID_BATCH_PROGRESS__ 1 9','__HUMANOID_BATCH_PROGRESS__ malformed','Traceback (most recent call last):','ValueError: bad mode','saved result.npz']
cases=[]
for compact in [False,True]:
 for cap in [-2,0,1,3,80]:
  for code in [0,7]:
   for persistent in [False,True]:
    class FakeProcess:
     def __init__(self,*args,**kwargs):
      suffix='__UMR_WORKER_DONE__'+json.dumps({'id':1,'code':code})+'\n' if persistent else ''
      self.stdout=io.StringIO(''.join(x+'\n' for x in lines)+suffix);self.stdin=io.StringIO()
     def poll(self):return None
     def wait(self):return code
    ns.update(subprocess=types.SimpleNamespace(Popen=FakeProcess,PIPE=-1,STDOUT=-2),
              time=time,json=json,ROOT=a.root,SCRIPTS=a.root/'scripts',set_bar_state=lambda *args:None,
              retarget_worker_env=lambda **kwargs:{},PROFILE_PREFIX='__UMR_STAGE_PROFILE__',
              WORKER_DONE='__UMR_WORKER_DONE__',bar_write=lambda lock,text:print(text))
    task=dict(worker=1,index=1,total=1,motion_file=pathlib.Path('motion.npz'),
              out_path=pathlib.Path('result.npz'),temp_config_path=pathlib.Path('cfg.json'),
              cmd=['fake-child'],dry_run=False,persistent_workers=persistent,compact_log=compact,tail_lines_on_error=cap)
    captured=io.StringIO()
    with contextlib.redirect_stdout(captured):
     result=ns['run_one'](task,threading.Lock(),worker_state={})
    assert result['status']==('failed' if code else 'ok')
    output=captured.getvalue().replace('[BatchRetarget][W01][0001/0001]', 'P')
    output=output.removeprefix('P loading motion.npz\n')
    if not code:output=output.removesuffix('P done result.npz\n')
    cases.append((compact,cap,code,output))
with tempfile.TemporaryDirectory(prefix='umr-batch-log-') as td:
 td=pathlib.Path(td);cpp=td/'check.cpp';exe=td/'check'
 literal=lambda s:json.dumps(s)
 body=['#include "umr/batch_log.hpp"','#include <iostream>','int main(){']
 for compact,cap,code,expected in cases:
  body+=['{ umr::BatchChildLog log('+str(compact).lower()+','+str(cap)+',"P",[](const std::string&s){std::cout<<s<<"\\n";});']
  body += ['log.line('+literal(line)+');' for line in lines]
  body+=['log.finished('+str(code)+',"cfg.json"); std::cout<<"ENDCASE\\n"; }']
 body+=['}'];cpp.write_text('\n'.join(body))
 subprocess.run([a.cxx,'-std=c++20','-I'+str(a.root/'native/include'),str(cpp),'-o',str(exe)],check=True)
 got=subprocess.check_output([str(exe)]).decode().split('ENDCASE\n')[:-1]
 for case,actual in zip(cases,got):assert actual==case[3],(case,actual)
 assert len(got)==len(cases)
 print(json.dumps({'exact':True,'cases':len(cases),'compact':[False,True],'tail_caps':[-2,0,1,3,80],'exit_codes':[0,7],'reference_worker_modes':['subprocess','persistent']}))
