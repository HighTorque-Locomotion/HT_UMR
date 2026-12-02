"""Compare ordered panel drawing commands and hit rectangles to original UI."""
import copy,json,sys,subprocess,types
from pathlib import Path
binary,repo,directory=map(Path,sys.argv[1:]);binary=binary.resolve();directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
reports=[]
for case in range(24):
 width=[320,640,1920,2401][case%4];height=[480,1080,1500][case%3];panel=[100,320,9999][case%3];count=[1,7,120][case%3];now=100.
 ui=dict(frame_cursor=[-3,0,count+5][case%3],paused=case%2==0,lock_camera=case%3==0,ghost_enabled=case%4==0,ghost_interval_seconds=[0.,1.25,5.,8.,-.1,.05][case%6],ghosts=[{}]*(case%4),recording=case%5==0,show_source_slots=case%2==1,pulse={k:now-[.0,.1,.18,.19,.59,.61][case%6] for k in ['play','camera_lock','ghost_toggle','snapshot','record']})
 initial=copy.deepcopy(ui);available=case%3!=0;commands=[];ref.time=types.SimpleNamespace(time=lambda:now)
 def rect(context,fb_height,r,rgba):commands.append(dict(kind='rect',rect=r,rgba=rgba))
 def label(context,fb_width,fb_height,r,text,bg_rgba=(0.,0.,0.,0.),text_rgb=(.9,.9,.86),font=None):commands.append(dict(kind='label',rect=r,text=text,rgba=bg_rgba,rgb=text_rgb))
 ref.ui_draw_rect=rect;ref.ui_draw_label=label
 controls=ref.draw_glfw_ui_panel(types.SimpleNamespace(ui_panel_width=panel),None,width,height,ui,count,{} if available else None,None,None)
 expected=json.loads(json.dumps(dict(ui=ui,controls=controls,commands=commands)))
 request=directory/f'{case}.json';request.write_text(json.dumps(dict(ui=initial,width=width,height=height,panel_width=panel,frame_count=count,source_available=available,now=now)));output=directory/f'{case}_native.json'
 subprocess.run([str(binary),str(request),str(output)],check=True);actual=json.loads(output.read_text())
 assert expected==actual,(case,[(k,expected[k],actual[k]) for k in expected if expected[k]!=actual[k]])
 reports.append(dict(case=case,draw_commands=len(commands),controls=len(controls),all_fields_exact=True))
(directory/'report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
