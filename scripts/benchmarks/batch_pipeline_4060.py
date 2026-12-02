"""Reproduce this machine-specific batch experiment; see docs/batch_pipeline_optimization.md.

Usage: python scripts/benchmarks/batch_pipeline_4060.py candidate_persistent_npy_1
Requires psutil; baseline/ and candidate/ checkouts and licensed SMPL-X assets
must already exist in UMR_BENCH_WORK (paths/config provenance in the report).
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

root = Path(os.environ.get("UMR_BENCH_ROOT", "/home/sunteng/HPXLoco_ht"))
work = Path(os.environ.get("UMR_BENCH_WORK", str(root / "batch_pipeline_20261201")))
work.mkdir(exist_ok=True)
variant = sys.argv[1]
repo = work / ("baseline" if variant.startswith("baseline") else "candidate")
out = work / "runs" / variant
out.mkdir(parents=True, exist_ok=False)
inputs = work / ("inputs_state" if "state" in variant else "inputs")
inputs.mkdir(exist_ok=True)
for name in ["clip_a", "clip_b", "clip_c"]:
    p = inputs / (name + ".npz")
    if not p.exists():
        original = root / "UMR/sample_data/lafan1_smplx/dance1_subject2.npz"
        if "state" in variant:
            with np.load(original, allow_pickle=True) as data:
                sl = slice(200, 337) if name == "clip_b" else slice(0, 120)
                np.savez(
                    p,
                    **{
                        k: (v[sl] if v.ndim and v.shape[0] == 3945 else v)
                        for k in data.files
                        for v in [data[k]]
                    },
                )
        else:
            os.link(original, p)
c = json.loads((root / "lafan-adapters/four_methods/umr_config_cuda.json").read_text())
c["correspondence"] = {
    "train": {
        "device": "cuda",
        "out_dir": str(
            root / "UMR/output/correspondence_unitree_g1_smplx_neutral_betas_c4eb7419e9"
        ),
    }
}
c["retarget"]["smplx_batch_size"] = 120
c["retarget"]["smplx_batch_size_max"] = 120
(out / "robot.json").write_text(json.dumps(c, indent=2))
b = {
    "batch": {
        "motion_folder": str(inputs),
        "patterns": ["*.npz"],
        "workers": 2,
        "correspondence_workers": 1,
        "retarget_cpu_threads": 1,
        "output_root": str(out / "results"),
        "keep_temp_configs": True,
        "temp_config_root": str(out / "configs"),
        "skip_existing": False,
        "progress_bars": False,
    },
    "motion": {"start": 0, "end": -1, "stride": 1, "max_frames": 0},
    "solver": {
        "trajectory_warm_start_mode": "bidirectional",
        "trajectory_warm_start_bidirectional_continuity_cost": 0.1,
        "trajectory_warm_start_bidirectional_switch_cost": 0.01,
    },
    "retarget": {
        "decoupled_source_preprocess": True,
        "source_feature_workers_per_gpu": 1,
        "source_feature_cache_root": str(out / "cache"),
        "source_feature_cache_format": "npz" if "_npz" in variant else "npy",
        "stream_chunk_frames": 300,
    },
}
if "persistent" in variant:
    b["batch"]["persistent_workers"] = True
match = re.search(r"_w(\d+)", variant)
if match:
    b["batch"]["workers"] = int(match.group(1))
if "state" in variant:
    b["batch"]["workers"] = 1
if "candidate" in variant:
    b["batch"]["cache_budget_bytes"] = 4 * 1024**3
    b["batch"]["cache_reservation_bytes"] = 1024**3

(out / "batch.json").write_text(json.dumps(b, indent=2))
env = {
    **os.environ,
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PYTHONUNBUFFERED": "1",
    "UMR_BATCH_PROFILE": "1" if variant.startswith("candidate") else "0",
}
cmd = [
    sys.executable,
    str(repo / "scripts/humanoid_retarget_pipeline_batch.py"),
    "--config",
    str(out / "robot.json"),
    "--batch-config",
    str(out / "batch.json"),
    "--retarget-gpus",
    "0",
]
if "dry" in variant:
    cmd += ["--dry-run"]
source_sha256 = {
    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
    for p in (repo / "scripts").glob("*.py")
}
samples = []
start = time.perf_counter()
with (out / "run.log").open("w") as log:
    proc = subprocess.Popen(
        cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT
    )
    parent = psutil.Process(proc.pid)
    while proc.poll() is None:
        processes = [parent]
        try:
            processes += parent.children(recursive=True)
        except psutil.Error:
            pass
        pss = rss = cpu = 0
        for p in processes:
            try:
                info = p.memory_full_info()
                pss += getattr(info, "pss", 0)
                rss += info.rss
                ct = p.cpu_times()
                cpu += ct.user + ct.system
            except psutil.Error:
                pass
        samples.append(
            {
                "seconds": time.perf_counter() - start,
                "pss": pss,
                "rss": rss,
                "processes": len(processes),
                "cpu_seconds_live_processes": cpu,
                "system_available": psutil.virtual_memory().available,
                "system_swap_used": psutil.swap_memory().used,
            }
        )
        time.sleep(1)
    elapsed = time.perf_counter() - start
report = {
    "source_sha256": source_sha256,
    "workers_requested": b["batch"]["workers"],
    "persistent_workers": b["batch"].get("persistent_workers", False),
    "variant": variant,
    "returncode": proc.returncode,
    "elapsed_seconds": elapsed,
    "input": "3 independent jobs, identical full3945-frame dance data; not three distinct motions",
    "frames": 11835,
    "sampling_interval_s": 1,
    "peak_tree_pss_bytes": max(v["pss"] for v in samples),
    "peak_tree_rss_bytes": max(v["rss"] for v in samples),
    "samples": samples,
}
if "state" in variant:
    report["input"] = (
        "State isolation A(120 first frames), B(137 frames from index200), A(120 first frames), sequential CPU worker"
    )
    report["frames"] = 377
(out / "measurement.json").write_text(json.dumps(report, indent=2) + "\n")
print(
    json.dumps(
        {k: v for k, v in report.items() if k not in {"samples", "source_sha256"}}
    )
)
sys.exit(proc.returncode)
