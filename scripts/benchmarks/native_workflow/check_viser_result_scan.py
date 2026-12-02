"""Offline oracle for result directory enumeration; never decodes array payloads."""
import json,sys,subprocess,zipfile,os
from pathlib import Path
binary,repo,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);sys.path.insert(0,str(repo/'scripts'))
from viser_result_folder import scan_result_files,_result_labels
root=out/'results';root.mkdir()
def archive(name,members):
 p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(p,'w') as z:
  for m in members:z.writestr(m,b'not-an-array; enumeration must not load it')
 return p
for name in ('B.npz','a.npz','A.npz','sub/clip.npz','.hidden.npz','.cache/x.npz','a.NPZ','中文.npz','Ä.npz','ä.npz','ΟΣ.npz','ΟΣΑ.npz','οσ.npz','İ.npz','i\u0307.npz',"Ο'Σ.npz"):
 archive(name,['qpos.npy'])
archive('wrong.npz',['folder/qpos.npy']);archive('directory.npz',['qpos.npy/']);archive('empty.npz',[])
(root/'bad.npz').write_bytes(b'notzip');valid=archive('truncated.npz',['qpos.npy']);valid.write_bytes(valid.read_bytes()[:-15])
(root/'alias.npz').symlink_to('B.npz');(root/'dangling.npz').symlink_to('absent.npz');(root/'symlink-dir').symlink_to('sub',target_is_directory=True)
reports=[]
for path in (root,root/'missing',root/'bad.npz'):
 expected=scan_result_files(path);labels,mapping=_result_labels(path,expected)
 result=subprocess.run([str(binary.resolve()),str(path)],text=True,capture_output=True,check=True);actual=json.loads(result.stdout)
 assert actual==dict(paths=list(map(str,expected)),labels=labels),(path,actual,expected)
 reports.append(dict(input=str(path),paths=actual['paths'],labels=labels,exact=True))
(out/'report.json').write_text(json.dumps(reports,indent=2,ensure_ascii=False));print(reports)
# Filename rules used by the original recording session and Path.expanduser.
boundaries=[]
for text in ('', '___', 'a b/.c', '--clip--', '中文 １２٣', 'Ⅻ²', 'é\u0301', '\U0001f916clip'):
 expected=''.join(c if c.isalnum() or c in ('-', '_') else '_' for c in text).strip('_') or 'umr_recording'
 actual=json.loads(subprocess.check_output([str(binary.resolve()),'prefix',text],text=True))
 assert actual==expected,(text,actual,expected)
 boundaries.append(dict(kind='prefix',input=text,result=actual,exact=True))
import pwd
for text in ('','.', '~', '~/missing-child', '~'+pwd.getpwuid(os.getuid()).pw_name+'/missing-child',str(root/'alias.npz'),str(root/'missing/../child')):
 expected=str(Path(text).expanduser().resolve())
 actual=json.loads(subprocess.check_output([str(binary.resolve()),'resolve',text],text=True))
 assert actual==expected,(text,actual,expected)
 boundaries.append(dict(kind='resolve',input=text,result=actual,exact=True))
(out/'boundaries.json').write_text(json.dumps(boundaries,indent=2,ensure_ascii=False));print(dict(boundaries=len(boundaries),exact=True))
