"""Validate frozen experiment artifacts and summarize matched timing rounds."""

import argparse
import hashlib
import itertools
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np


def summarize(work):
    runs = work / "runs"
    source = work / "repo/scripts/native_exact"
    current = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source.glob("*")
        if p.suffix in [".cpp", ".py"]
    }
    cases = []
    for path in sorted(runs.glob("*/report.json")):
        d = json.loads(path.read_text())
        name = path.parent.name
        reference = runs / (
            "short_original" if ("short" in name) else "full_original_trace"
        )
        assert d["status"] == "ok", (name, d["status"])
        with (
            np.load(reference / "result.npz", allow_pickle=True) as a,
            np.load(path.parent / "result.npz", allow_pickle=True) as b,
        ):
            assert set(a.files) == set(b.files)
            for key in a.files:
                assert a[key].shape == b[key].shape and a[key].dtype == b[key].dtype, (
                    name,
                    key,
                )
                assert (
                    np.array_equal(a[key], b[key])
                    if a[key].dtype.hasobject
                    else a[key].tobytes() == b[key].tobytes()
                ), (name, key)
            d["array_fields_exact"] = len(a.files)
            d["output_frames"] = len(a["qpos"])
        trace = path.parent / "trace.jsonl"
        counts = Counter()
        if trace.exists():
            with (reference / "trace.jsonl").open() as a, trace.open() as b:
                for index, (x, y) in enumerate(itertools.zip_longest(a, b), 1):
                    assert x == y, (name, "trace_event", index)
                    counts[json.loads(x)["event"]] += 1
            d["trace_events_exact"] = dict(counts)
            d["trace_sha256"] = hashlib.sha256(trace.read_bytes()).hexdigest()
        d["source_matches_final"] = {
            k: v == current.get(k) for k, v in d["source_sha256"].items()
        }
        cases.append({"case": name, **d})
    lookup = {c["case"]: c for c in cases}
    groups = {}
    for mode in ["original", "cpp"]:
        names = [f"perf_{i}_{mode}" for i in [2, 3, 4]]
        selected = [lookup[n] for n in names]
        if mode == "cpp":
            assert all(all(c["source_matches_final"].values()) for c in selected)
        groups[mode] = {
            "cases": names,
            "main_seconds": [c["main_seconds"] for c in selected],
            "median_main_seconds": statistics.median(
                c["main_seconds"] for c in selected
            ),
            "median_process_seconds": statistics.median(
                c["process_seconds"] for c in selected
            ),
            "median_metrics": {
                k: statistics.median(c["metrics"][k] for c in selected)
                for k in selected[0]["metrics"]
            },
            "median_constraint_pack_seconds": statistics.median(
                c["constraint_metrics"].get("constraint_pack_seconds", 0)
                for c in selected
            )
            if mode == "cpp"
            else None,
        }
    assert all(lookup["full_shadow_final_trace"]["source_matches_final"].values())
    ratio = (
        groups["original"]["median_main_seconds"] / groups["cpp"]["median_main_seconds"]
    )
    return {
        "baseline_commit": "66441b7",
        "primary_rounds": [2, 3, 4],
        "cases": cases,
        "groups": groups,
        "main_speedup": ratio,
        "main_time_reduction": 1 - 1 / ratio,
        "build": json.loads((source / "build.json").read_text()),
        "final_source_sha256": current,
        "notes": [
            "Same complete3945-frame G1 input, forward+reverse, native original math, threads1.",
            "Source preprocessing cached once and excluded. Main includes consumer loading/binding/retarget/filter/save; process adds startup/import.",
            "Trace/shadow excluded from primary timing; all modes use identical timing wrappers.",
            "Development timing rounds0/1 are retained but excluded from primary medians.",
            "QP solver implementation/settings/reinitialization unchanged; no per-internal-iteration callback.",
            "Not an end-to-end PiPlus validation or complete native workflow migration.",
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = summarize(args.work)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["groups"], indent=2))
    print("speedup", report["main_speedup"], "cases", len(report["cases"]))
