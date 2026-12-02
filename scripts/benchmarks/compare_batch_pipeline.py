"""Summarize recorded batch runs and compare every published array with baseline."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(runs):
    cases = []
    for measurement in sorted(runs.glob("*/measurement.json")):
        raw = json.loads(measurement.read_text())
        name = measurement.parent.name
        case = {k: v for k, v in raw.items() if k not in {"samples", "source_sha256"}}
        case["code_sha256"] = {
            k: v
            for k, v in raw.get("source_sha256", {}).items()
            if k
            in {
                "humanoid_retarget_pipeline_batch.py",
                "retarget_smpl_to_humanoid_surface_vector_batch.py",
                "source_feature_storage.py",
                "batch_dispatch.py",
                "batch_cpu_worker.py",
                "batch_observability.py",
            }
        }
        case["peak_pss_gib"] = raw["peak_tree_pss_bytes"] / 2**30
        case["peak_rss_gib"] = raw["peak_tree_rss_bytes"] / 2**30
        case["max_system_swap_used_bytes"] = max(
            s["system_swap_used"] for s in raw["samples"]
        )
        case["source_frames_per_second"] = (
            raw["frames"] / raw["elapsed_seconds"] if raw["returncode"] == 0 else None
        )
        case["trajectories_per_hour"] = (
            3 * 3600 / raw["elapsed_seconds"] if raw["returncode"] == 0 else None
        )
        output = measurement.parent / "results/unitree_g1"
        summary = output / "batch_summary.json"
        if summary.exists():
            summary = json.loads(summary.read_text())
            case["batch_settings"] = {
                k: v
                for k, v in summary.items()
                if k not in {"results", "event_log", "motion_folder"}
            }
            case["task_results"] = summary["results"]
            wall = [
                x["wall_seconds"] for x in summary["results"] if "wall_seconds" in x
            ]
            if wall:
                case["cpu_task_wall_percentiles_seconds"] = {
                    "p50": float(np.percentile(wall, 50)),
                    "p95": float(np.percentile(wall, 95)),
                    "n": len(wall),
                }
        reference = (
            runs
            / ("baseline_state_1" if "state" in name else "baseline_npz_1")
            / "results/unitree_g1"
        )
        checks = []
        for file in sorted(output.glob("*.npz")):
            with (
                np.load(file, allow_pickle=True) as actual,
                np.load(reference / file.name, allow_pickle=True) as expected,
            ):
                keys = set(expected.files) | set(actual.files)
                differences = []
                for key in sorted(keys):
                    if key not in actual.files or key not in expected.files:
                        differences.append(key)
                        continue
                    a, b = actual[key], expected[key]
                    if (
                        a.shape != b.shape
                        or a.dtype != b.dtype
                        or not np.array_equal(a, b)
                    ):
                        differences.append(key)
                checks.append(
                    {
                        "file": file.name,
                        "frames": len(actual["qpos"]),
                        "fields_checked": len(keys),
                        "differing_fields": differences,
                        "max_abs_qpos_difference": float(
                            np.max(np.abs(actual["qpos"] - expected["qpos"]))
                        ),
                    }
                )
        case["array_comparisons"] = checks
        case["all_three_outputs_exact"] = len(checks) == 3 and all(
            not c["differing_fields"] for c in checks
        )
        cases.append(case)
    groups = {}
    for group, names in {
        "baseline_npy_workers2": ["baseline_npy_1", "baseline_npy_2", "baseline_npy_3"],
        "candidate_npy_persistent_workers2": [
            "candidate_p2_persistent_npy_2",
            "candidate_persistent_npy_3",
            "candidate_persistent_npy_4",
        ],
    }.items():
        selected = [c for c in cases if c["variant"] in names and c["returncode"] == 0]
        times = [c["elapsed_seconds"] for c in selected]
        if times:
            groups[group] = {
                "n": len(times),
                "variants": [c["variant"] for c in selected],
                "median_seconds": float(np.median(times)),
                "min_seconds": min(times),
                "max_seconds": max(times),
                "pss_gib": [c["peak_pss_gib"] for c in selected],
                "all_outputs_exact": all(
                    c["all_three_outputs_exact"] for c in selected
                ),
            }
    return {
        "baseline_commit": "92a1432",
        "cases": cases,
        "repeat_groups": groups,
        "notes": [
            "Native backend; no rendering; 3 copies of one full3945-frame motion, except A-B-A state cases.",
            "Profiles enabled for candidates only. One-second process-tree PSS sampling; wall includes up to1s polling lag.",
            "Full batch timing includes load/preprocess/solve/filter/save/startup/shutdown; not pure retarget kernel.",
            "Development failure candidate_p2_persistent_npy_1 retained, not included in timing aggregates.",
            "The first persistent repeat precedes only lifecycle/reliability fixes; later repeats record source hashes.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.runs)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["repeat_groups"], indent=2))
    print(
        "mismatches:",
        [
            c["variant"]
            for c in report["cases"]
            if c["returncode"] == 0 and not c["all_three_outputs_exact"]
        ],
    )
