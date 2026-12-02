"""Offline code-generation only: freeze Viser API defaults, never motion data."""
import sys,json
from pathlib import Path
import numpy as np,viser
out=Path(sys.argv[1]);server=viser.ViserServer(host='127.0.0.1',port=0);captured=[];queue=server._websock_server.queue_message
server._websock_server.queue_message=lambda message:(captured.append(message),queue(message))[-1]
result={}
def capture(name,call):
 captured.clear();call();buffers=[];messages=[m.as_serializable_dict(buffers) for m in captured];result[name]=dict(messages=messages,buffers=[bytes(b).hex() for b in buffers])
try:
 capture('theme',lambda:server.gui.configure_theme(control_layout='collapsible',control_width='medium',dark_mode=False,show_logo=False,show_share_button=False,brand_color=(54,76,96)))
 capture('up',lambda:server.scene.set_up_direction('+z'))
 capture('frame',lambda:server.scene.add_frame('/world',show_axes=False))
 capture('grid',lambda:server.scene.add_grid('/world/ground'))
 capture('ambient',lambda:server.scene.add_light_ambient('/lights/ambient',color=(255,255,255),intensity=.55))
 capture('directional',lambda:server.scene.add_light_directional('/lights/key',color=(255,249,235),intensity=2.2,position=(3.5,-4.5,6.),cast_shadow=True))
 server.scene.add_frame('/world/mujoco/bodies/0001',show_axes=False)
 common=dict(color=(12,34,56),opacity=None,material='standard',cast_shadow=True,receive_shadow=True,position=(.1,.2,.3),wxyz=(1.,0.,0.,0.),side='double')
 capture('box',lambda:server.scene.add_box('/world/mujoco/bodies/0001/box',dimensions=(1.,2.,3.),**common))
 capture('sphere',lambda:server.scene.add_icosphere('/world/mujoco/bodies/0001/sphere',radius=.5,subdivisions=2,**common))
 capture('cylinder',lambda:server.scene.add_cylinder('/world/mujoco/bodies/0001/cylinder',radius=.5,height=1.,radial_segments=32,**common))
 capture('mesh',lambda:server.scene.add_mesh_simple('/world/mujoco/bodies/0001/mesh',vertices=np.zeros((3,3),np.float32),faces=np.array([[0,1,2]],np.uint32),flat_shading=False,**common))
 capture('points',lambda:server.scene.add_point_cloud('/world/overlays/source_motion',points=np.zeros((2,3),np.float32),colors=np.array([[255,0,0],[0,255,0]],np.uint8),point_size=.01,point_shape='circle',point_shading='gradient',precision='float32'))
 capture('markdown',lambda:server.gui.add_markdown('Example markdown'))
 capture('folder',lambda:server.gui.add_folder(None))
 capture('button',lambda:server.gui.add_button('Example button'))
 capture('slider_int',lambda:server.gui.add_slider('Frame',0,119,1,0))
 capture('slider_float',lambda:server.gui.add_slider('Speed',.1,4.,.1,1.))
 capture('checkbox',lambda:server.gui.add_checkbox('Loop',True))
 capture('dropdown',lambda:server.gui.add_dropdown('Motion',options=('a','b'),initial_value='a'))
 capture('html',lambda:server.gui.add_html('<div>Example</div>'))
 out.write_text(json.dumps(dict(version=viser.__version__,templates=result),indent=2))
 if len(sys.argv)>2:
  defaults={}
  for key,template in result.items():
   if key in ('theme','up'):continue
   for message in template['messages']:
    if 'props' in message and not message.get('virtual'):defaults[message['type']]=message['props'];break
  Path(sys.argv[2]).write_text('// Generated from Viser 1.1.1 API defaults; no motion or model data.\nR"UMR('+json.dumps(defaults,separators=(',',':'))+')UMR"\n')
finally:server.stop()
