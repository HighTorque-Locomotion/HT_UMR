"""Offline developer-only generator; never invoked by the native runtime."""
import argparse, hashlib, importlib.metadata, json, shutil, tempfile
from pathlib import Path
import warp as wp
parser=argparse.ArgumentParser();parser.add_argument('output',type=Path);args=parser.parse_args()
assert importlib.metadata.version('warp-lang')=='1.19.0'
assert importlib.metadata.version('py-soma-x')=='0.3.6'
with tempfile.TemporaryDirectory() as temp:
    wp.config.kernel_cache_dir=temp
    import soma.geometry.align_vectors_warp as alignment
    wp.init()
    for device in ['cpu','cuda:0']:
        wp.load_module(module='soma.geometry.align_vectors_warp',device=device)
    args.output.mkdir(parents=True,exist_ok=True)
    manifest={}
    for extension in ['cpp','cu']:
        sources=list(Path(temp).rglob('*.'+extension))
        sources=[p for p in sources if 'soma.geometry.align_vectors_warp' in str(p)]
        assert len(sources)==1,sources
        destination=args.output/('alignment.'+extension)
        shutil.copyfile(sources[0],destination)
        manifest[destination.name]=hashlib.sha256(destination.read_bytes()).hexdigest()
    print(json.dumps(manifest,indent=2))
