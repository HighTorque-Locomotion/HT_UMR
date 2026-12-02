import sys,json,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[1])
from source_feature_storage import load_cache
reference=load_cache(Path(sys.argv[2]));native=load_cache(Path(sys.argv[3]));report={'fields':{},'scope':sys.argv[5] if len(sys.argv)>5 else 'native body/template/binding/features/contact pass; segmentation and selected IDs supplied as fixture'}
for key,value in native.items():
 expected=reference[key]
 exact=value.shape==expected.shape and value.dtype==expected.dtype and value.tobytes()==expected.tobytes()
 report['fields'][key]={'shape':list(value.shape),'dtype':str(value.dtype),'exact':exact,'max_abs':float(np.max(np.abs(value.astype(np.float64)-expected.astype(np.float64)))) if value.size and value.shape==expected.shape and value.dtype.kind in "fiub" else None}
report['exact']=all(x['exact'] for x in report['fields'].values());Path(sys.argv[4]).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report));assert report['exact']
