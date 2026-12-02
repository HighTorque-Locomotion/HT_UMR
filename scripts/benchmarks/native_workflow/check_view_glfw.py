"""Window-backed GLFW first-frame pixel comparison in an isolated X display."""
import sys,json,subprocess,os
from pathlib import Path
import numpy as np,mujoco,glfw
binary,repo,xml,input_path,directory=map(Path,sys.argv[1:]);binary=binary.resolve();directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
sys.argv=['oracle','--ui-window-width','800','--ui-window-height','600'];args=ref.parse_args()
with np.load(input_path) as z:q=z['qpos'].copy()
model=mujoco.MjModel.from_xml_path(str(xml));ref.normalize_loaded_model_scene(model);ref.configure_collision_geom_rendering(args,model);data=mujoco.MjData(model)
count=0;context=None;original_draw=ref.draw_glfw_ui_panel;original_swap=glfw.swap_buffers;original_close=glfw.window_should_close
captured={}
def draw(*a,**kw):
 global context
 context=a[1];result=original_draw(*a,**kw);captured['ui']=a[4];return result
def swap(window):
 global count
 if count==0:
  w,h=glfw.get_framebuffer_size(window);rgb=np.empty((h,w,3),np.uint8);mujoco.mjr_readPixels(rgb,None,mujoco.MjrRect(0,0,w,h),context);np.save(directory/'reference.npy',np.flipud(rgb).copy())
 original_swap(window);count+=1
ref.draw_glfw_ui_panel=draw;glfw.swap_buffers=swap;glfw.window_should_close=lambda window:count>=3 or original_close(window)
ref.run_glfw_ui_viewer(args,model,data,q,30.,None,None,None,[],ref.fixed_camera_lookat(args,q,None),ref.fixed_camera_distance(args,q,None,ref.fixed_camera_lookat(args,q,None)))
subprocess.run([str(binary),str(xml),str(input_path),str(repo),'--ui-window-width','800','--ui-window-height','600'],check=True,env={**os.environ,'UMR_VIEW_UI_TEST_FRAMES':'3','UMR_VIEW_UI_FRAME_NPY':str(directory/'native.npy'),'UMR_VIEW_UI_AUDIT':str(directory/'state.json')})
a=np.load(directory/'reference.npy');b=np.load(directory/'native.npy');assert a.shape==b.shape and a.dtype==b.dtype
report=dict(iterations=3,width=800,height=600,pixels_exact=a.tobytes()==b.tobytes(),different_channels=int(np.count_nonzero(a!=b)),max_difference=int(np.max(abs(a.astype(int)-b.astype(int)))))
# Compare UI state fields independent of wall-clock and writer/thread objects.
expected=captured['ui'];native=json.loads((directory/'state.json').read_text())['ui']
for key,value in expected.items():
 if key=='ghost_frame_set':value=sorted(value)
 assert value==native.get(key),(key,value,native.get(key))
report['ui_state_exact']=True
(directory/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
assert report['pixels_exact'],report
