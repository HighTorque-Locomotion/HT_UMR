"""Inject worker-only native process death; verify non-fail-fast recovery."""
import json, os, shutil, subprocess, sys
from pathlib import Path
binary,repo,fixture,directory=sys.argv[1:];p=Path(directory);p.mkdir(parents=True,exist_ok=False)
c=p/'crash.c';c.write_text(r'''
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <stdlib.h>
#include <fcntl.h>
__attribute__((constructor)) static void inject(void) {
 char args[4096]={0};FILE*f=fopen("/proc/self/cmdline","rb");if(!f)return;
 size_t n=fread(args,1,sizeof(args)-1,f);fclose(f);
 for(size_t i=0;i<n;++i)if(!args[i])args[i]=' ';
 if(strstr(args," grail-asset-worker")) {
  const char* marker=getenv("UMR_CRASH_MARKER");
  if(marker) {
   int fd=open(marker,O_CREAT|O_EXCL|O_WRONLY,0600);
   if(fd>=0) {close(fd);usleep(300000);_exit(86);}
   for(;;)pause();
  }
  _exit(86);
 }
}
''')
lib=p/'crash.so';subprocess.run(['cc','-shared','-fPIC',str(c),'-o',str(lib)],check=True)
for fast,mixed in ((False,False),(True,False),(False,True),(True,True)):
 root=p/(str(fast)+'_'+str(mixed));shutil.copytree(Path(fixture)/'recon',root/'recon');shutil.copytree(Path(fixture)/'object_usd',root/'object_usd')
 for key in ('b','c','d','e'):
  shutil.copy2(root/'recon'/'actor.pkl',root/'recon'/(key+'.pkl'))
 output=root/'object_mjcf';output.mkdir();prior=dict(asset_version=3,sequences=dict(previous='previous'),failures=[]);(output/'manifest.json').write_text(json.dumps(prior))
 args=[binary,'prepare-grail-objects','--root',repo,'--data-root',str(root),'--workers','2']+(['--fail-fast'] if fast else [])
 env=dict(os.environ,LD_PRELOAD=str(lib))
 if mixed:env['UMR_CRASH_MARKER']=str(root/'first_worker')
 result=subprocess.run(args,env=env,capture_output=True,text=True,timeout=30)
 assert result.returncode!=0,result
 actual=json.loads((output/'manifest.json').read_text());assert actual['sequences']==prior['sequences']
 if fast:assert actual==prior
 else:assert {v['sequence_key'] for v in actual['failures']}=={'actor','b','c','d','e'},actual
 print(json.dumps(dict(fail_fast=fast,mixed_crash_and_hang=mixed,crash_accounting=True)),flush=True)
