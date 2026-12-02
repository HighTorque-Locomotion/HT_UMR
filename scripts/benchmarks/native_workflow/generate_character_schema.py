"""Offline reviewed declarations only; generated data has no runtime Python."""
import ast,json
from pathlib import Path
root=Path(__file__).resolve().parents[3]
tree=ast.parse((root/'scripts/retarget_character_to_humanoid_surface_vector.py').read_text())
functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
flags=[]
for st in functions['parse_args'].body:
 if not isinstance(st,ast.Expr) or not isinstance(st.value,ast.Call):continue
 c=st.value;none=isinstance(c.func,ast.Name) and c.func.id=='none_default'
 if not none and not(isinstance(c.func,ast.Attribute) and c.func.attr=='add_argument'):continue
 names=[ast.literal_eval(x) for x in c.args[1:] if none] if none else [ast.literal_eval(x) for x in c.args]
 kw={k.arg:k.value for k in c.keywords}
 get=lambda k,d=None:ast.literal_eval(kw[k]) if k in kw else d
 typ=kw.get('type');action=get('action','store')
 flags.append(dict(flags=names,dest=get('dest',names[0][2:].replace('-','_')),type=typ.id if isinstance(typ,ast.Name) else 'str',action=action,default=get('default',False if action=='store_true' else True if action=='store_false' else None),choices=get('choices'),required=get('required',False)))
def expr(n):
 if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='get':return dict(section=n.func.value.id,key=ast.literal_eval(n.args[0]),fallback=expr(n.args[1]) if len(n.args)>1 else None)
 return ast.literal_eval(n)
defaults=[];special=[]
for st in functions['fill_args_from_config'].body:
 if not isinstance(st,ast.Expr) or not isinstance(st.value,ast.Call) or not isinstance(st.value.func,ast.Name) or st.value.func.id!='set_default':continue
 c=st.value;dest=ast.literal_eval(c.args[1])
 try:defaults.append(dict(dest=dest,value=expr(c.args[2])))
 except (ValueError,TypeError,AttributeError):special.append(dest)
assert set(special)=={'data','source_xml','robot_xml','slots','out','source_height_axis','robot_height_axis'},special
schema=dict(flags=flags,defaults=defaults)
(root/'native/include/umr/character_argument_schema.inc').write_text('// Generated offline by generate_character_schema.py\nR"UMR_SCHEMA('+json.dumps(schema,separators=(',',':'))+')UMR_SCHEMA"\n')
print(len(flags),len(defaults),special)
