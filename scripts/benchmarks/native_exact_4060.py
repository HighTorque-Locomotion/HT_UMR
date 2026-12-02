"""Machine-specific experiment reproduction; see docs/native_exact_migration.md.
Phases: short, full, profile_reference, verify_final. Reuses prior batch input/config.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

root = Path(os.environ.get("UMR_BENCH_ROOT", "/home/sunteng/HPXLoco_ht"))
work = Path(os.environ.get("UMR_EXACT_WORK", str(root / "native_exact_20261201")))
repo = work / "repo"
runs = work / "runs"
runs.mkdir(exist_ok=True)
config = (
    root
    / "batch_pipeline_20261201/runs/candidate_persistent_npy_4/configs/unitree_g1/clip_a_unitree_g1.json"
)
slots = (
    root
    / "UMR/output/correspondence_unitree_g1_smplx_neutral_betas_c4eb7419e9/correspondence_slots_final.npz"
)
data = root / "batch_pipeline_20261201/inputs/clip_a.npz"
env = {
    **os.environ,
    "CUDA_VISIBLE_DEVICES": "",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONUNBUFFERED": "1",
    "UMR_BATCH_PROFILE": "0",
}


def argv(out, cache, frames):
    return [
        "--config",
        str(config),
        "--data",
        str(data),
        "--seq-key",
        "clip_a",
        "--seq-index",
        "0",
        "--start",
        "0",
        "--end",
        "-1",
        "--stride",
        "1",
        "--max-frames",
        str(frames),
        "--slots",
        str(slots),
        "--out",
        str(out),
        "--stream-chunk-frames",
        "300",
        "--source-feature-cache",
        str(cache),
    ]


def prepare(label, frames):
    cache = work / (label + ".npycache")
    out = runs / ("prepare_" + label)
    out.mkdir(exist_ok=True)
    if not cache.exists():
        cmd = [
            sys.executable,
            str(repo / "scripts/retarget_smpl_to_humanoid_surface_vector_batch.py"),
            *argv(out / "result.npz", cache, frames),
            "--prepare-source-cache-only",
            "--smplx-device",
            "cuda",
        ]
        with (out / "run.log").open("w") as log:
            subprocess.run(
                cmd,
                cwd=repo,
                env={**env, "CUDA_VISIBLE_DEVICES": "0"},
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    return cache


def run(name, mode, cache, frames, trace):
    out = runs / name
    out.mkdir(exist_ok=False)
    cmd = [
        sys.executable,
        str(repo / "scripts/benchmarks/native_exact_trajectory.py"),
        "--mode",
        mode,
        "--report",
        str(out / "report.json"),
    ]
    if trace:
        cmd += ["--trace", str(out / "trace.jsonl")]
    cmd += ["--", *argv(out / "result.npz", cache, frames)]
    if name.startswith("cprofile"):
        cmd = [
            sys.executable,
            "-m",
            "cProfile",
            "-o",
            str(out / "profile.pstats"),
            *cmd[1:],
        ]
    start = time.perf_counter()
    with (out / "run.log").open("w") as log:
        subprocess.run(
            cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    report = json.loads((out / "report.json").read_text())
    report["process_seconds"] = time.perf_counter() - start
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        name,
        report["main_seconds"],
        report["metrics"],
        report["constraint_metrics"],
        flush=True,
    )
    return out


def compare(a, b):
    if (a / "trace.jsonl").exists() and (b / "trace.jsonl").exists():
        import itertools

        count = 0
        with (a / "trace.jsonl").open() as x, (b / "trace.jsonl").open() as y:
            for count, (left, right) in enumerate(itertools.zip_longest(x, y), 1):
                if left != right:
                    (b / "first_difference.json").write_text(
                        json.dumps(
                            {
                                "event_number": count,
                                "reference": left,
                                "candidate": right,
                            },
                            indent=2,
                        )
                    )
                    raise AssertionError(f"Trace differs at event{count}: {a} vs {b}")
        print("TRACE EXACT", count, flush=True)
    with (
        np.load(a / "result.npz", allow_pickle=True) as x,
        np.load(b / "result.npz", allow_pickle=True) as y,
    ):
        assert set(x.files) == set(y.files)
        for key in x.files:
            assert x[key].shape == y[key].shape and x[key].dtype == y[key].dtype, key
            if x[key].dtype.hasobject:
                assert np.array_equal(x[key], y[key]), key
            else:
                assert x[key].tobytes() == y[key].tobytes(), key
    print("OUTPUT EXACT", len(x.files), flush=True)


phase = sys.argv[1]
if phase == "short":
    cache = prepare("short", 120)
    base = run("short_original", "original", cache, 120, True)
    for mode in ["reference", "shadow", "cpp"]:
        compare(base, run("short_" + mode, mode, cache, 120, True))
elif phase == "full":
    cache = prepare("full", 0)
    base = run("full_original_trace", "original", cache, 0, True)
    for mode in ["shadow", "cpp"]:
        compare(base, run("full_" + mode + "_trace", mode, cache, 0, True))
    for i in range(3):
        for mode in ["original", "cpp"]:
            result = run(f"perf_{i}_{mode}", mode, cache, 0, False)
            compare(base, result)
elif phase == "profile_reference":
    run("full_reference_profile", "reference", work / "full.npycache", 0, False)

elif phase == "verify_final":
    cache = work / "full.npycache"
    base = runs / "full_original_trace"
    compare(base, run("full_shadow_final_trace", "shadow", cache, 0, True))
    for i in [3, 4]:
        for mode in ["original", "cpp"]:
            compare(base, run(f"perf_{i}_{mode}", mode, cache, 0, False))
    compare(
        runs / "short_original",
        run("cprofile_short", "original", work / "short.npycache", 120, False),
    )
