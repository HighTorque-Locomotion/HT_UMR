"""Synthetic source-cache I/O benchmark, not an end-to-end retarget benchmark."""

import sys, time, json, resource, hashlib, subprocess, argparse, platform
from pathlib import Path
import numpy as np

r = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(r / "scripts"))
from source_feature_storage import save_cache, load_cache

if len(sys.argv) > 1 and sys.argv[1] == "--read-cache":
    t = time.perf_counter()
    cache = load_cache(sys.argv[2])
    opened = time.perf_counter()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    h = hashlib.sha256()
    for start in range(0, 1200, 300):
        for k in ["positions", "normals", "rotations"]:
            block = cache[k][np.arange(start, start + 300)]
            h.update(block.tobytes())
    end = time.perf_counter()
    print(
        json.dumps(
            {
                "format": Path(sys.argv[2]).suffix,
                "load_seconds": opened - t,
                "load_and_all_chunks_seconds": end - t,
                "load_peak_rss_mb": rss
                / (1024**2 if platform.system() == "Darwin" else 1024),
                "end_peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / (1024**2 if platform.system() == "Darwin" else 1024),
                "checksum": h.hexdigest(),
            }
        )
    )
    sys.exit()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=False)
rng = np.random.default_rng(12)
payload = {
    "positions": rng.normal(size=(1200, 4096, 3)).astype("float32"),
    "normals": rng.normal(size=(1200, 4096, 3)).astype("float32"),
    "rotations": rng.normal(size=(1200, 4096, 3, 3)).astype("float32"),
}
write = {}
for suffix in ["npz", "npycache"]:
    p = out / ("features." + suffix)
    t = time.perf_counter()
    save_cache(p, payload)
    write[suffix] = time.perf_counter() - t
del payload
results = []
for i in range(3):
    for suffix in ["npz", "npycache"] if i % 2 == 0 else ["npycache", "npz"]:
        result = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    __file__,
                    "--read-cache",
                    str(out / ("features." + suffix)),
                ],
                text=True,
            )
        )
        results.append(result)
assert len({v["checksum"] for v in results}) == 1
(out / "io_results.json").write_text(
    json.dumps(
        {
            "synthetic": True,
            "frames": 1200,
            "slots": 4096,
            "chunk": 300,
            "write_seconds_single_run": write,
            "results": results,
        },
        indent=2,
    )
    + "\n"
)
print(json.dumps(results, indent=2))
