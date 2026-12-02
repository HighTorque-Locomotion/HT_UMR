"""Offline exact initialization, forward, loss, backward and buffer oracle."""
import json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,sys.argv[2])
import train_correspondence_template_residual_ae as train
torch.set_num_threads(1)
rng=np.random.default_rng(9031);count=0
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)
    for device in ['cpu','cuda']:
        for n,latent,hidden in [(64,32,24),(512,128,128),(4096,1024,512)]:
            for zero in [False,True]:
                if n==4096 and not zero:continue
                template=rng.normal(size=(n,3)).astype(np.float32)
                source=rng.normal(size=(2,n,3)).astype(np.float32)
                target=rng.normal(size=(2,n,3)).astype(np.float32)
                edges=rng.integers(0,n,size=(n*2,2),dtype=np.int64)
                np.savez(p/'input.npz',template=template,source=source,target=target,edges=edges)
                torch.manual_seed(71)
                model=train.PointNetTemplateResidualAE(template,latent,hidden,zero).to(device)
                expected={'initial.'+k:v.detach().cpu().numpy().copy() for k,v in model.named_parameters()}
                recon,residual,code=model(torch.from_numpy(source).to(device))
                chamfer=train.chamfer_l2(recon,torch.from_numpy(target).to(device))
                repulsion=train.point_repulsion_loss(recon,8,.04)
                regular=train.residual_regularization_loss(residual)
                smooth=train.residual_edge_smoothness_loss(residual,torch.from_numpy(edges).to(device))
                loss=1.*chamfer+.01*repulsion+.001*regular+.01*smooth
                loss.backward()
                expected.update({k:v.detach().cpu().numpy().copy() for k,v in dict(recon=recon,residual=residual,latent=code,chamfer=chamfer,repulsion=repulsion,regular=regular,smooth=smooth,loss=loss).items()})
                expected.update({'grad.'+k:v.grad.detach().cpu().numpy().copy() for k,v in model.named_parameters()})
                expected.update({'buffer.'+k:v.detach().cpu().numpy().copy() for k,v in model.named_buffers()})
                optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
                for iteration in range(3):
                    if iteration:
                        optimizer.zero_grad(set_to_none=True)
                        r,s,l=model(torch.from_numpy(source).to(device))
                        value=1.*train.chamfer_l2(r,torch.from_numpy(target).to(device))+.01*train.point_repulsion_loss(r,8,.04)+.001*train.residual_regularization_loss(s)+.01*train.residual_edge_smoothness_loss(s,torch.from_numpy(edges).to(device))
                        value.backward()
                    optimizer.param_groups[0]['lr']=.001*(iteration+1)
                    optimizer.step()
                    for key,param in model.named_parameters():
                        prefix=f'step{iteration}.{key}'
                        expected[prefix]=param.detach().cpu().numpy().copy()
                        for label,field in [('average','exp_avg'),('square','exp_avg_sq'),('counter','step')]:expected[prefix+'.'+label]=optimizer.state[param][field].detach().cpu().numpy().copy()
                if device=="cuda":torch.cuda.empty_cache()
                subprocess.run([sys.argv[1],str(p/'input.npz'),str(p/'output.npz'),device,str(latent),str(hidden),str(int(zero))],check=True)
                checkpoint=torch.load(str(p/'output.npz')+'.pt',weights_only=False)
                state=model.state_dict()
                assert checkpoint['model']._metadata==state._metadata
                assert list(checkpoint['model'])==list(state)
                for key,value in state.items():assert torch.equal(checkpoint['model'][key].cpu(),value.cpu()),('checkpoint',key)
                assert checkpoint['optimizer']['param_groups']==optimizer.state_dict()['param_groups']
                for index,fields in optimizer.state_dict()['state'].items():
                    for key,value in fields.items():assert torch.equal(checkpoint['optimizer']['state'][index][key].cpu(),value.cpu()),('optimizer checkpoint',index,key)
                assert isinstance(checkpoint['args']['data'],Path)
                assert checkpoint['template_sort_index'].dtype==np.int32
                np.testing.assert_array_equal(checkpoint['template_edge_index'],edges)
                actual=np.load(p/'output.npz');bad=[]
                for key,value in expected.items():
                    got=actual[key]
                    if value.shape!=got.shape or value.dtype!=got.dtype or value.tobytes()!=got.tobytes():bad.append((key,float(np.max(np.abs(value-got)))))
                assert not bad,(device,n,zero,bad)
                count+=1
                print('EXACT',device,n,zero,flush=True)
print(json.dumps(dict(exact=True,cases=count)))
