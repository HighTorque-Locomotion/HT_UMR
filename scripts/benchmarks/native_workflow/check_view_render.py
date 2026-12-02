"""Pixel-exact EGL rendering oracle, capturing original video-writer RGB input."""
import sys,json,subprocess,copy,os
from pathlib import Path
import numpy as np,mujoco,imageio.v2 as imageio
render,data_binary,scene_binary,repo,directory=map(Path,sys.argv[1:]);directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
saved=sys.argv;sys.argv=[saved[0]];defaults=ref.parse_args();sys.argv=saved
ref.ROOT=directory;ref.ELEMENTS_ROOT=directory;rng=np.random.default_rng(1681);reports=[]
class Writer:
 def __init__(self,*a,**k):self.frames=[]
 def __enter__(self):return self
 def __exit__(self,*a):return False
 def append_data(self,rgb):self.frames.append(rgb.copy())
for case in range(4):
 p=directory/str(case);p.mkdir();xml=Path('/home/sunteng/HPXLoco_ht/GMR/assets/unitree_g1/g1_mocap_29dof.xml')
 expected_path,temp=ref.patch_legacy_xml_paths(xml);native_xml=directory/f'native{case}.xml';subprocess.run([str(scene_binary),str(xml),str(directory),str(native_xml)],check=True)
 model=mujoco.MjModel.from_xml_path(str(expected_path));ref.normalize_loaded_model_scene(model)
 args=copy.copy(defaults);args.record_width=320;args.record_height=240;args.record_video=p/'unused.mp4';args.show_source_slots=case>0;args.show_robot_slots=case>0;args.show_ground_contact_map=case>0;args.source_slot_offset=[-1.,0.,0.];args.camera_mode=['root','robot-smpl-midpoint','fixed-robot-smpl-midpoint','root'][case];args.camera_smooth=.85;args.show_collision_geoms=case==3
 ref.configure_collision_geom_rendering(args,model);data=mujoco.MjData(model)
 with np.load('/home/sunteng/HPXLoco_ht/native_full_20261201/template_dispatch_green1/smpl/reference.npz',allow_pickle=True) as f:qpos=f['qpos'][:4].copy()
 n=24;geom=np.array([i for i in range(model.ngeom) if model.geom_type[i]!=mujoco.mjtGeom.mjGEOM_PLANE],np.int32)[:n]
 n=len(geom);result=dict(qpos=qpos,source_points=(rng.normal(0,.1,(len(qpos),n,3))+qpos[:,:3,None].transpose(0,2,1)).astype(np.float32),surface_vector_slot_ids=np.arange(n,dtype=np.int32),robot_contact_geom_ids=geom,robot_contact_local_pos=rng.normal(0,.02,(n,3)).astype(np.float32),source_ground_contact_distances=rng.uniform(0,.1,(len(qpos),n)).astype(np.float32),source_ground_contact_weight_distances=np.zeros((len(qpos),n),np.float32),ground_contact_map_max_points=np.array(7,np.int64))
 frames=np.arange(len(qpos),dtype=np.int32);source=ref.prepare_source_slot_overlay(args,result,frames);robot=ref.prepare_robot_slot_overlay(args,result);ground=ref.prepare_ground_contact_overlay(args,result,frames)
 expected_scenes=[];original_render=mujoco.mjr_render
 def capture_render(viewport,scene,context):
  def floats(g,keys):return np.concatenate([np.asarray(getattr(g,k),np.float32).reshape(-1) for k in keys])
  expected_scenes.append(dict(geom_float=np.array([floats(g,['size','pos','mat','rgba','emission','specular','shininess','reflectance']) for g in scene.geoms[:scene.ngeom]],np.float32),geom_int=np.array([[getattr(g,k) for k in ['type','dataid','objtype','objid','category','matid','texcoord','segid']] for g in scene.geoms[:scene.ngeom]],np.int64),camera_float=np.array([floats(c,['pos','forward','up','frustum_center','frustum_width','frustum_bottom','frustum_top','frustum_near','frustum_far']) for c in scene.camera],np.float32),camera_int=np.array([[c.orthographic] for c in scene.camera],np.int64),light_float=np.array([floats(l,['pos','dir','attenuation','cutoff','exponent','ambient','diffuse','specular','bulbradius','intensity','range']) for l in scene.lights[:scene.nlight]],np.float32),light_int=np.array([[getattr(l,k) for k in ['id','type','texid','headlight','castshadow']] for l in scene.lights[:scene.nlight]],np.int64)))
  original_render(viewport,scene,context)
 mujoco.mjr_render=capture_render
 writer=Writer();imageio.get_writer=lambda *a,**k:writer
 ref.record_video(args,model,data,qpos,30.,source,robot,ground,[])
 mujoco.mjr_render=original_render
 repeat=Writer();imageio.get_writer=lambda *a,**k:repeat
 ref.record_video(args,model,data,qpos,30.,source,robot,ground,[])
 if temp:Path(temp).unlink()
 expected=np.stack(writer.frames);np.save(p/'expected.npy',expected);np.savez(p/'input.npz',**result);np.save(p/'frames.npy',frames)
 options={k:(str(v) if isinstance(v,Path) else v) for k,v in vars(args).items()};(p/'options.json').write_text(json.dumps(options))
 subprocess.run([str(data_binary),str(p/'input.npz'),str(p/'options.json'),str(p/'frames.npy'),str(p/'overlays.npz')],check=True)
 subprocess.run([str(render),str(native_xml),str(p/'input.npz'),str(p/'options.json'),str(p/'overlays.npz'),str(p/'actual.npy')],check=True,env={**os.environ,'UMR_VIEW_SCENE_AUDIT':str(p/'scene')})
 actual=np.load(p/'actual.npy');assert actual.shape==expected.shape and actual.dtype==expected.dtype
 for frame,fields in enumerate(expected_scenes):
  np.savez(p/f'expected_scene{frame}.npz',**fields)
  with np.load(p/'scene'/f'{frame}.npz') as native:
   for key,value in fields.items():
    actual_field=native[key].copy();value=value.copy()
    # mjv_initGeom deliberately leaves objtype/objid/segid unchanged. The
    # original overlay caller never initializes them; inspect defined fields.
    if key=='geom_int':
     decor=value[:,4]==int(mujoco.mjtCatBit.mjCAT_DECOR)
     for col in [2,3,7]:value[decor,col]=0;actual_field[decor,col]=0
    assert value.shape==actual_field.shape and value.dtype==actual_field.dtype and value.tobytes()==actual_field.tobytes(),(case,frame,key,np.max(np.abs(value-actual_field)),[(list(ix),value[tuple(ix)].item(),actual_field[tuple(ix)].item()) for ix in np.argwhere(value!=actual_field)[:12]])
 np.save(p/'repeat.npy',np.stack(repeat.frames))
 reports.append(dict(case=case,frames=len(qpos),width=320,height=240,defined_scene_fields_exact=True,undefined_decor_fields=["objtype","objid","segid"],pixels_exact=actual.tobytes()==expected.tobytes(),pixel_channels_different=int(np.count_nonzero(actual!=expected)),reference_self_different=int(np.count_nonzero(expected!=np.stack(repeat.frames)))));print(json.dumps(reports[-1]),flush=True)
(directory/'report.json').write_text(json.dumps(reports,indent=2))
