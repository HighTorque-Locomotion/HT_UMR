"""Regression: inserting normalized floor changes saved slot geom IDs."""
import sys,json,subprocess,os
from pathlib import Path
import numpy as np,mujoco
binary,repo,directory=map(Path,sys.argv[1:]);binary=binary.resolve();directory=directory.resolve();directory.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo/'scripts'));import visualize_robot_retarget_result as ref
xml=directory/'robot.xml';xml.write_text('<mujoco><worldbody><body name="robot"><freejoint/><geom name="ball" type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>')
result=directory/'result.npz';np.savez(result,qpos=np.array([[0,0,1,1,0,0,0]],float),robot_xml=str(xml),robot_contact_geom_ids=np.array([0],np.int32),robot_contact_local_pos=np.zeros((1,3),np.float32),robot_all_contact_geom_ids=np.array([0],np.int32),robot_all_contact_local_pos=np.zeros((1,3),np.float32),source_ground_contact_distances=np.zeros((1,1),np.float32))
normalized=directory/'normalized.xml';normalized.write_text(ref.normalize_retarget_scene(xml.read_text()));model=mujoco.MjModel.from_xml_path(str(normalized))
with np.load(result) as data:
 expected=ref.remap_robot_contact_geom_ids(data,xml,model)
 assert expected.tolist()==[1]
out=directory/'overlays.npz'
subprocess.run([str(binary),'view','--root',str(repo),'--result',str(result),'--dry-run'],check=True,env={**os.environ,'UMR_VIEW_WORKFLOW_AUDIT':str(out)})
with np.load(out) as data:
 for key in ['robot.geom_ids','ground.geom_ids']:assert np.array_equal(data[key],expected),(key,data[key])
(directory/'report.json').write_text(json.dumps(dict(saved_ids=[0],expected_ids=[1],robot_and_ground_exact=True)))
