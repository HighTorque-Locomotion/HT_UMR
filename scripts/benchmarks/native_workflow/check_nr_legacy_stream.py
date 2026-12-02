"""Legacy NR streaming oracle with raw small-topology FBX and synthetic label map.

The reduced mesh/transfer are correctness fixtures, not useful motion mappings.
Frozen original repo and its missing-model failure remain unchanged.
"""
import sys,json,shutil,subprocess,re,pickle,zipfile,os
from pathlib import Path
import numpy as np
from scipy import sparse
binary,repo,base,directory=map(Path,sys.argv[1:]);binary=binary.resolve();repo=repo.resolve();directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
frames=int(os.environ.get('UMR_NR_TEST_FRAMES','13'));chunk=int(os.environ.get('UMR_NR_TEST_CHUNK','5'));warm=os.environ.get('UMR_NR_TEST_WARM','sequential')
staging=binary.parent.parent
shadow=directory/'oracle_repo';shadow.mkdir();shutil.copytree(repo/'scripts',shadow/'scripts')
for item in repo.iterdir():
 if item.name in ['scripts','smpl','data','output']:continue
 (shadow/item.name).symlink_to(item,target_is_directory=item.is_dir())
(shadow/'smpl').mkdir();(shadow/'smpl/SMPLX_NEUTRAL.pkl').symlink_to(staging/'deps/smplx_pkl/SMPLX_NEUTRAL.pkl')
raw=directory/'raw';raw.mkdir();(raw/'motion_actor_retarget_205_with_ids').mkdir()
original=repo/'sample_data/nr/xuzeyan_seat09'
fbx=raw/'small.fbx'
subprocess.run([sys.executable,str(Path(__file__).parent/'make_nr_ascii_fixture.py'),str(next(original.glob('*.fbx'))),str(fbx)],check=True)
text=fbx.read_text();pattern=r'(PolygonVertexIndex: \*)\d+( \{\n\s*a: )([^\n]+)'
def trim(m):
 values=m[3].split(',');ends=0
 for i,v in enumerate(values):
  ends+=int(v)<0
  if ends==1000:break
 values=values[:i+1]
 return m[1]+str(len(values))+m[2]+','.join(values)
text,n=re.subn(pattern,trim,text);assert n==1,n;fbx.write_text(text)
motion=next((original/'motion_actor_retarget_205_with_ids').glob('*.bvh'))
(raw/'motion_actor_retarget_205_with_ids'/motion.name).symlink_to(motion)
sys.path.insert(0,str(shadow/'scripts'));import nr_source
import retarget_body_segment_surface_hoi_hsi as segment
labels,_=segment.smplx_vertex_part_ids_from_17_segments();representatives=[np.flatnonzero(labels==v)[0] for v in np.unique(labels) if v]
columns=np.asarray(representatives)[np.arange(6890)%len(representatives)]
transfer=sparse.csr_matrix((np.ones(6890),(np.arange(6890),columns)),shape=(6890,10475))
with zipfile.ZipFile(shadow/'model_transfer.zip','w',compression=zipfile.ZIP_DEFLATED) as z:z.writestr('smplx2smpl_deftrafo_setup.pkl',pickle.dumps(dict(mtx=transfer),protocol=4))
sequence=next(iter(nr_source.load_nr_motion_collection(raw)[0].values()))
vertices,joints,faces,names=nr_source.template_vertices_joints_faces(sequence)
assert len(vertices)<=6890,(vertices.shape,faces.shape)
source=vertices[np.linspace(0,len(vertices)-1,64,dtype=int)]
c=json.loads(base.read_text());slotpath=Path(c['correspondence']['train']['out_dir'])/'correspondence_slots_final.npz'
with np.load(slotpath,allow_pickle=True) as data:
 robot=data['reconstructed_slots'][1,::64][:64];robot_name=str(data['names'][1]);robot_center=str(data['center_modes'][1])
slots=directory/'slots.npz';np.savez(slots,names=np.array(['nr_fbx',robot_name]),center_modes=np.array(['model_origin',robot_center]),reconstructed_slots=np.stack([source,robot]),target_points=np.stack([source,robot]))
c['motion'].update(data=str(raw),seq_key='',seq_index=0,start=0,end=-1,stride=1,max_frames=frames)
c['smpl_template']=dict(type='nr_fbx',source='motion',use_betas=False,use_gender=False,name='nr_fbx')
c['correspondence'].update(slots=str(slots),smpl_name='nr_fbx',reuse_across_smplx_betas=False);c['correspondence'].pop('shared_smplx_template',None)
c['retarget'].update(decoupled_source_preprocess=False,stream_chunk_frames=chunk,smplx_device='cpu');c['retarget'].pop('source_feature_cache_root',None)
c['solver']['body_segment'].update(module='retarget_body_segment_surface_hoi_hsi',schema='smplx_55_to_17_body_segments')
c['solver'].update(ground_penetration_hard_constraint=False,trajectory_warm_start_mode=warm,pose_init_iters=2)
config=directory/'config.json';config.write_text(json.dumps(c))
for label,command in [('reference',[sys.executable,str(shadow/'scripts/retarget_smpl_to_humanoid_surface_vector_batch.py')]),('native',[str(binary),'retarget-batch','--root',str(shadow)])]:
 with (directory/(label+'.log')).open('w') as log:subprocess.run(command+['--config',str(config),'--out',str(directory/'result.npz'),'--stream-chunk-frames',str(chunk)],stdout=log,stderr=subprocess.STDOUT,check=True)
 shutil.copy2(directory/'result.npz',directory/(label+'.npz'))
with np.load(directory/'reference.npz',allow_pickle=True) as a,np.load(directory/'native.npz',allow_pickle=True) as b:
 assert a.files==b.files,(a.files,b.files)
 for k in a.files:assert a[k].dtype==b[k].dtype and a[k].shape==b[k].shape and (np.array_equal(a[k],b[k]) if a[k].dtype.hasobject else a[k].tobytes()==b[k].tobytes()),(k,np.max(np.abs(a[k]-b[k])) if a[k].dtype.kind in 'fi' else '')
 report=dict(fields=len(a.files),exact=True,vertices=len(vertices),frames=int(a["qpos"].shape[0]),chunk_frames=chunk,warm_start=warm,synthetic_label_map=True)
 (directory/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
