"""Offline Viser 1.1.1 message lifecycle metadata generation."""
import sys,json
from pathlib import Path
from viser import _messages as m
schema={}
for cls in m.Message.get_subclasses():
 schema[cls.__name__]=dict(entity=cls.entity_type,phase=cls.lifecycle_phase,id_field=cls.entity_id_field,override=cls.redundancy_key is not m.Message.redundancy_key)
Path(sys.argv[1]).write_text('// Generated from Viser 1.1.1 message lifecycle metadata.\nR"UMR('+json.dumps(schema,separators=(',',':'))+')UMR"\n')
