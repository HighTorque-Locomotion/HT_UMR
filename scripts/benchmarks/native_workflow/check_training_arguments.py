import json,subprocess,sys
sys.path.insert(0,sys.argv[2])
import train_correspondence_template_residual_ae as train
binary=sys.argv[1];count=0
for args in [[],['--epochs','7','--device','cpu','--fixed-template'],['--noise-std=.03','--no-zero-init-residual','--template-sort','none'],['--data','/tmp/data.npz','--out-dir','/tmp/result','--normalize','none','--resample-every','2']]:
    sys.argv=['oracle',*args];expected=json.loads(json.dumps(vars(train.parse_args()),default=str))
    actual=json.loads(subprocess.check_output([binary,'inspect-training-args',*args],text=True))
    assert expected==actual,(expected,actual);count+=1
print(json.dumps(dict(exact=True,cases=count)))
