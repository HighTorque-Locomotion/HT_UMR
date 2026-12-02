"""Offline cold Character workflow oracle, never used by the native runtime.

Full bundled 78-frame motion. --full retains 4096 points and 500 epochs; the
smoke case explicitly uses 256 points and two epochs. Identical artifact paths.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("root", type=Path)
p.add_argument("binary", type=Path)
p.add_argument("robot_config", type=Path)
p.add_argument("out", type=Path)
p.add_argument("--full", action="store_true")
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=False)
sys.path[:0] = [str(a.root / "scripts"), str(a.root)]
import humanoid_retarget_pipeline_character as original
from humanoid_retarget_config import load_config, robot_config, resolve_path

base = load_config(a.robot_config)
robot = robot_config(base)
robot["xml"] = str(resolve_path(robot["xml"], base))
robot["to_smpl_frame"] = False
robot["frame_transform"] = {"smpl_to_robot_root_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
out = a.out / "output"
config = {
    "extends": [], "robot": robot,
    "motion": {"data": str(a.root / "sample_data/humanoid_character/humanoid_spinkick.pkl")},
    "source_character": {"xml": str(a.root / "assets/mimickit/humanoid.xml")},
    "correspondence": {"dataset": {"out": str(out / "dataset.npz")}, "train": {"out_dir": str(out / "train")}},
    "retarget": {"out": str(out / "result.npz")}, "view": {"enabled": False},
}
if not a.full:
    config["correspondence"]["dataset"].update(num_points=256)
    config["correspondence"]["train"].update(epochs=2, save_every=1, log_every=1)
file = a.out / "config.json"
file.write_text(json.dumps(config, indent=2))
c = original.load_character_config(file)
expected = {"dataset": original.character_dataset_out(c), "train_dir": original.character_train_out_dir(c),
            "slots": original.character_slots_out(c), "result": original.character_retarget_out(c)}
proc = subprocess.run([str(a.binary), "inspect-character-pipeline", "--root", str(a.root), "--config", str(file)], capture_output=True, text=True, check=True)
assert json.loads(proc.stdout) == {k: str(v) for k, v in expected.items()}
commands = [("reference", [sys.executable, str(a.root / "scripts/humanoid_retarget_pipeline_character.py")]),
            ("native", [str(a.binary), "character-pipeline", "--root", str(a.root)])]
for label, command in commands:
    with (a.out / (label + ".log")).open("w") as log:
        subprocess.run(command + ["--config", str(file), "--stage", "all", "--skip-view"], stdout=log, stderr=subprocess.STDOUT, check=True)
    if label == "reference":
        shutil.copytree(out, a.out / "reference")
        shutil.rmtree(out)
    print(label, "cold workflow finished", flush=True)
checker = Path(__file__).with_name("check_artifact_tree.py")
result = subprocess.run([sys.executable, str(checker), str(a.out / "reference"), str(out)], capture_output=True, text=True)
(a.out / "comparison.log").write_text(result.stdout + result.stderr)
assert result.returncode == 0, result.stdout + result.stderr
report = json.loads(result.stdout)
report.update(full_defaults=a.full, frames=78, points=4096 if a.full else 256, epochs=500 if a.full else 2)
before = {str(f.relative_to(out)): (f.stat().st_mtime_ns, f.read_bytes()) for f in out.rglob("*") if f.is_file()}
for label, command in commands:
    with (a.out / (label + "_reuse.log")).open("w") as log:
        subprocess.run(command + ["--config", str(file), "--stage", "all", "--skip-view"], stdout=log, stderr=subprocess.STDOUT, check=True)
    after = {str(f.relative_to(out)): (f.stat().st_mtime_ns, f.read_bytes()) for f in out.rglob("*") if f.is_file()}
    assert before == after, label + " changed warm artifacts"
report["warm_reuse_exact"] = True
(a.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report), flush=True)
