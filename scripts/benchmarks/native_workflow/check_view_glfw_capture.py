"""Exercise original and native interactive snapshot/video requests under Xvfb."""
import sys,json,subprocess,os,time,threading
from pathlib import Path
import numpy as np,mujoco,glfw,imageio.v2 as imageio
binary,repo,xml,input_path,directory=map(Path,sys.argv[1:]);binary=binary.resolve();directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
sys.argv=['oracle','--ui-window-width','800','--ui-window-height','600'];args=ref.parse_args()
with np.load(input_path) as z:q=z['qpos'].copy()
model=mujoco.MjModel.from_xml_path(str(xml));ref.normalize_loaded_model_scene(model);ref.configure_collision_geom_rendering(args,model);data=mujoco.MjData(model)
ref.CAPTURE_DIR=directory/'reference';count=0;original_draw=ref.draw_glfw_ui_panel;original_swap=glfw.swap_buffers;original_close=glfw.window_should_close
# Events are consumed before panel drawing, so requests set at panel iteration i
# are applied at native iteration i+1.
events=[dict(iteration=1,key='snapshot_requested',value=True),dict(iteration=1,key='record_toggle_requested',value=True),dict(iteration=3,key='record_toggle_requested',value=True)]
writers=[];original_writer=ref.AsyncVideoWriter
class Writer(original_writer):
 def __init__(self,*a,**kw):super().__init__(*a,**kw);writers.append(self)
ref.AsyncVideoWriter=Writer
captured={}
def draw(*a,**kw):
 result=original_draw(*a,**kw);ui=a[4];captured['ui']=ui
 for e in events:
  if e['iteration']==count+1:ui[e['key']]=e['value']
 return result
def swap(window):
 global count
 original_swap(window);count+=1
ref.draw_glfw_ui_panel=draw;glfw.swap_buffers=swap;glfw.window_should_close=lambda window:count>=4 or original_close(window)
ref.run_glfw_ui_viewer(args,model,data,q,30.,None,None,None,[],ref.fixed_camera_lookat(args,q,None),ref.fixed_camera_distance(args,q,None,ref.fixed_camera_lookat(args,q,None)))
for t in threading.enumerate():
 if t.name=='retargetvis-snapshot-writer':t.join()
for w in writers:w._thread.join()
(directory/'events.json').write_text(json.dumps(events))
subprocess.run([str(binary),str(xml),str(input_path),str(directory/'native'),'--ui-window-width','800','--ui-window-height','600'],check=True,env={**os.environ,'UMR_VIEW_UI_TEST_FRAMES':'4','UMR_VIEW_UI_TEST_EVENTS':str(directory/'events.json'),'UMR_VIEW_UI_AUDIT':str(directory/'state.json')})
a=imageio.imread(next(ref.CAPTURE_DIR.glob('*.png')));native_dir=directory/'native/visualizations/viewer_captures';b=imageio.imread(next(native_dir.glob('*.png')))
report=dict(snapshot_pixels_exact=a.tobytes()==b.tobytes(),snapshot_shape=list(a.shape),different_channels=int(np.count_nonzero(a!=b)))
assert a.shape==b.shape and a.dtype==b.dtype and report['snapshot_pixels_exact'],report
rv=next(ref.CAPTURE_DIR.glob('*.mp4'));nv=next(native_dir.glob('*.mp4'));report['video_bytes_exact']=rv.read_bytes()==nv.read_bytes();assert report['video_bytes_exact']
state=json.loads((directory/'state.json').read_text())['ui'];expected=captured['ui']
for k,v in expected.items():
 if k in ('pulse',):continue
 if k=='ghost_frame_set':v=sorted(v)
 assert state[k]==v,(k,state[k],v)
report['final_state_exact_except_wallclock_pulse']=True;report['original_writer']=dict(submitted=writers[0].submitted,written=writers[0].written,dropped=writers[0].dropped)
(directory/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
