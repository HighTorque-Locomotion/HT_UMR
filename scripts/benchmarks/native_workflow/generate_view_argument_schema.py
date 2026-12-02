"""Offline-only schema generation; native production never invokes this tool."""
import ast,json
from pathlib import Path
root=Path(__file__).resolve().parents[3]
module=ast.parse((root/'scripts/visualize_robot_retarget_result.py').read_text())
parse=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='parse_args')
def literal(node):
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='Path':return ast.literal_eval(node.args[0])
    if isinstance(node,ast.Name) and node.id=="DEFAULT_RESULT":return "output/pipluspro_retarget/smpl_motion_pipluspro.npz"
    return ast.literal_eval(node)
flags=[]
for statement in parse.body:
    if not isinstance(statement,ast.Expr) or not isinstance(statement.value,ast.Call):continue
    call=statement.value
    if not isinstance(call.func,ast.Attribute) or call.func.attr!='add_argument':continue
    names=[literal(a) for a in call.args];kw={k.arg:k.value for k in call.keywords}
    get=lambda name,default=None:literal(kw[name]) if name in kw else default
    action=get('action','store');kind=kw.get('type')
    flags.append(dict(flags=names,dest=get('dest',names[0][2:].replace('-','_')),type=kind.id if isinstance(kind,ast.Name) else 'str',action=action,default=get('default',False if action=='store_true' else True if action=='store_false' else None),choices=get('choices'),nargs=get('nargs'),required=get('required',False)))
schema=json.dumps(dict(flags=flags),ensure_ascii=False,separators=(',',':'))
(root/'native/include/umr/view_argument_schema.inc').write_text('// Generated offline by generate_view_argument_schema.py\nR"UMR_SCHEMA('+schema+')UMR_SCHEMA"\n')
print(len(flags))
