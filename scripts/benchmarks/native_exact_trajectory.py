"""Independent-process experiment; ordinary user entrypoints remain unchanged."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import retarget_smpl_to_humanoid_surface_vector_batch as retarget
from native_exact import install
from native_exact.audit import Audit

p = argparse.ArgumentParser()
p.add_argument(
    "--mode", choices=["original", "reference", "cpp", "shadow"], required=True
)
p.add_argument("--trace", type=Path)
p.add_argument("--report", type=Path, required=True)
args, argv = p.parse_known_args()
argv = argv[1:] if argv and argv[0] == "--" else argv
metrics = {}
audit = Audit(args.trace)
if args.mode != "original":
    install(retarget.common, args.mode, metrics)
audit.install(retarget)
source_snapshot = {
    f.name: hashlib.sha256(f.read_bytes()).hexdigest()
    for f in (SCRIPTS / "native_exact").glob("*")
    if f.suffix in [".py", ".cpp"]
}
start = time.perf_counter()
status = "ok"
try:
    retarget.main(argv)
except BaseException:
    status = "failed"
    raise
finally:
    elapsed = time.perf_counter() - start
    audit.close()
    report = {
        "mode": args.mode,
        "status": status,
        "trace_enabled": bool(args.trace),
        "events": audit.events,
        "main_seconds": elapsed,
        "constraint_metrics": metrics,
        "metrics": audit.metrics,
        "argv": argv,
        "source_sha256": source_snapshot,
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
