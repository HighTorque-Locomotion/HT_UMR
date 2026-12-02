"""Exercise configuration-only alignment aliases on the actual full source path."""
import json,sys,tempfile,subprocess
from pathlib import Path
import numpy as np
scripts,binary,base_config,prepared=sys.argv[1:5]
sys.path.insert(0,scripts)
import smpl_surface_retarget_common as common
import retarget_smpl_to_humanoid_surface_vector as rt
from retarget_smpl_to_humanoid_surface_vector_batch import source_slots_and_normals_for_vertices
base=json.loads(Path(base_config).read_text());base['motion']['max_frames']=1;base['retarget']['smplx_device']='cpu'
count=0
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    for mode in ['none','raw','off','false','0','global_foot_joint','global_foot_jont']:
        config=json.loads(json.dumps(base));config['retarget']['source_ground_align']=mode;config['retarget']['out']=str(root/'result.npz');(root/'config.json').write_text(json.dumps(config))
        sys.argv=['oracle','--config',str(root/'config.json'),'--slots',str(Path(prepared)/'constrained_slots.npz')]
        args=rt.parse_args();motions,_=common.load_motion_collection(args.data);key,sequence=common.select_sequence(motions,args.seq_key,args.seq_index)
        v,j,_=common.source_motion_vertices_joints(sequence,np.array([0],np.int32),args.smplx_model_dir,batch_size=args.batch_size,smplx_device='cpu',smplx_batch_size=args.smplx_batch_size,smplx_batch_size_max=args.smplx_batch_size_max,zero_source_finger_pose=args.zero_source_finger_pose)
        v=common.source_points_to_retarget_frame(v,'smplx',sequence.get('output_up','z'));j=common.source_points_to_retarget_frame(j,'smplx',sequence.get('output_up','z'))
        try:v,j,ground=common.preprocess_smplx_ground_for_retarget(v,j,args.mat_height,mode)
        except ValueError:
            got=subprocess.run([binary,str(Path(scripts).parent),str(root/'config.json'),prepared,str(root/'native.npz')],capture_output=True)
            assert got.returncode!=0 and b'Unsupported source_ground_align' in got.stderr
            count+=1;continue
        subprocess.run([binary,str(Path(scripts).parent),str(root/'config.json'),prepared,str(root/'native.npz')],check=True,capture_output=True)
        got=np.load(root/'native.npz');scale=float(got['smpl_scale'][0])
        # Recover the original double scale rather than the exported f32 metadata.
        cfg=rt.smpl_template_config(args.config_data,sequence,key,sequence.get('gender','neutral'))
        tv,tj,faces,_,_=common.source_template_vertices_joints_faces(sequence,cfg,args.smplx_model_dir)
        scale=float(args.robot_height)/max(float(tv[:,1].max()-tv[:,1].min()),1e-8)
        np.testing.assert_array_equal(got['ground_z'],np.array([ground],np.float32))
        expected=(j*scale).astype(np.float32)
        assert expected.tobytes()==got['joints_scaled'].tobytes(),mode
        count+=1
print(json.dumps(dict(exact=True,cases=count)))
