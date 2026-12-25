"""Train and calibrate a corridor-specific ST-GNN on isolated scenario splits."""
import copy
import json
import numpy as np
import torch
from .contracts import Movement,Forecast
from .stgnn import STGNN
from .synthetic_corridor import OUTPUT,STEP,WINDOW,HORIZONS,dataset,observed_features,targets,fingerprint


def samples(days,resources):
    xs=[];ys=[];masks=[];day_ids=[]
    for day in days:
        planned=[Movement.model_validate(m) for m in day['timetable']['movements']]
        actual=[Movement.model_validate(m) for m in day['actual']]
        x=observed_features(planned,actual,resources);y,mask=targets(planned,actual,resources)
        for k in range(WINDOW-1,int((24-max(HORIZONS))/STEP)+1):
            xs.append(x[k-WINDOW+1:k+1]);ys.append(y[k]);masks.append(mask[k]);day_ids.append(day['id'])
    return np.array(xs),np.array(ys),np.array(masks),day_ids


def fit(x,y,mask,vx,vy,vm,a,epochs,graph):
    torch.manual_seed(73)
    model=STGNN(graph=graph);optimizer=torch.optim.Adam(model.parameters(),lr=.003)
    best=float('inf');state=None;chosen_epoch=0
    for epoch in range(epochs):
        model.train()
        for ix in torch.randperm(len(x)).split(64):
            mean,upper=model(x[ix],a);error=y[ix]-upper
            point=torch.nn.functional.smooth_l1_loss(mean,y[ix],reduction='none')
            loss=((point+torch.maximum(.9*error,-.1*error))*mask[ix]).sum()/mask[ix].sum().clamp(min=1)
            optimizer.zero_grad();loss.backward();optimizer.step()
        model.eval()
        with torch.no_grad():
            mean,_=model(vx,a);score=((mean-vy).abs()*vm).sum()/vm.sum().clamp(min=1)
        if score.item()<best:
            best=score.item();state=copy.deepcopy(model.state_dict());chosen_epoch=epoch+1
    model.load_state_dict(state);model.eval()
    return model,chosen_epoch


def metrics(pred,upper,truth,mask):
    active=mask&(truth>0)
    return {'mae_minutes':float(np.abs(pred-truth)[mask].mean()),
        'active_passage_mae_minutes':float(np.abs(pred-truth)[active].mean()),
        'upper_coverage':float((truth<=upper)[mask].mean()),
        'active_passage_upper_coverage':float((truth<=upper)[active].mean()),
        'mean_upper_minutes':float(upper[active].mean()),
        'by_horizon_mae_minutes':[float(np.abs(pred-truth)[:,:,h][mask[:,:,h]].mean()) for h in range(len(HORIZONS))]}


def train(epochs=40,corridor_id='walajabad_palur'):
    from .registry import output_directory
    output=output_directory(corridor_id)
    torch.set_num_threads(2)
    resources,a,audit,days=dataset(corridor_id)
    arrays={split:samples([d for d in days if d['split']==split],resources)
            for split in ('train','validation','calibration','test','stress_test')}
    x,y,m,_=arrays['train']
    scale=np.maximum(x.std(axis=(0,1,2)),[1,1,1,1]).astype(np.float32)
    target_scale=max(float(y[m].std()),1.)
    tensors={key:(torch.tensor(v[0]/scale),torch.tensor(v[1]/target_scale),torch.tensor(v[2],dtype=torch.float32)) for key,v in arrays.items()}
    at=torch.tensor(a)
    model,epoch=fit(*tensors['train'],*tensors['validation'],at,epochs,True)
    nongraph,ng_epoch=fit(*tensors['train'],*tensors['validation'],at,epochs,False)
    with torch.no_grad():
        _,cal_upper=model(tensors['calibration'][0],at)
    _,cal_truth,cal_mask,_=arrays['calibration']
    residual=cal_truth-cal_upper.numpy()*target_scale
    corrections=[]
    for h in range(len(HORIZONS)):
        active=cal_mask[:,:,h]&(cal_truth[:,:,h]>0)
        corrections.append(max(0.,float(np.quantile(residual[:,:,h][active],.9,method='higher'))))
    reports={}
    for split in ('test','stress_test'):
        tx,ty,mask,_=arrays[split]
        with torch.no_grad():
            mean,upper=model(tensors[split][0],at);nonmean,_=nongraph(tensors[split][0],at)
        mean=mean.numpy()*target_scale;upper=upper.numpy()*target_scale
        persistence=np.repeat(tx[:,-1,:,0,None],len(HORIZONS),axis=-1)
        reports[split]={'stgnn_raw':metrics(mean,upper,ty,mask),
            'stgnn_calibrated':metrics(mean,upper+np.array(corrections),ty,mask),
            'timetable_mae_minutes':float(np.abs(ty)[mask].mean()),
            'persistence_mae_minutes':float(np.abs(persistence-ty)[mask].mean()),
            'non_graph_gru_mae_minutes':float(np.abs(nonmean.numpy()*target_scale-ty)[mask].mean()),
            'samples':len(tx),'scenario_ids':sorted(set(arrays[split][3]))}
    output.mkdir(parents=True,exist_ok=True)
    saved={'state':model.state_dict(),'resource_ids':[r.id for r in resources],
        'resource_fingerprint':fingerprint(resources),'adjacency':a.tolist(),'scale':scale.tolist(),
        'target_scale':target_scale,'calibration_minutes':corrections,'horizons':list(HORIZONS),'window':WINDOW,'step':STEP,
        'version':f'synthetic-{corridor_id}-stgnn-v1','corridor_id':corridor_id,'synthetic_only':True}
    torch.save(saved,output/'stgnn.pt')
    torch.save({**saved,'state':nongraph.state_dict(),'graph':False},output/'non_graph_gru.pt')
    (output/'scenarios.json').write_text(json.dumps(days,indent=2),encoding='utf-8')
    (output/'network.json').write_text(json.dumps({'resources':[r.model_dump() for r in resources],
        'adjacency':a.tolist(),'track_provenance':audit},indent=2),encoding='utf-8')
    (output/'example_timetable.json').write_text(json.dumps(days[0]['timetable'],indent=2),encoding='utf-8')
    report={'label':'SYNTHETIC BENCHMARK, not operational validation','seed':73,'epochs_requested':epochs,
        'selected_epoch':epoch,'non_graph_selected_epoch':ng_epoch,'step_minutes':STEP*60,'history_minutes':WINDOW*STEP*60,
        'horizons_minutes':[h*60 for h in HORIZONS],'target':'Maximum positive clearance delay among planned passages in each future horizon; empty horizons have target zero',
        'features':['last completed observed clearance delay minutes','published synthetic traffic count in next 30 minutes','time sine','time cosine'],
        'splits':{s:[d['id'] for d in days if d['split']==s] for s in arrays},
        'calibration_corrections_minutes':corrections,
        'calibration_note':'Empirical 90th-percentile positive residual correction on separate calibration scenarios with upcoming passages. Correlated windows are not an independent-sample coverage guarantee.',
        'evaluation':reports,'resource_fingerprint':fingerprint(resources),'graph_note':'Three spatial cells retain one exclusive single-line corridor; not three signalling blocks',
        'generation':{'scenarios':len(days),'total_deferred_services':sum(len(d['timetable']['deferred_services']) for d in days),
            'max_adjustment_minutes':max(r['adjustment_from_request_minutes'] for d in days for r in d['timetable']['records']),
            'realized_censored_services':sum(len(d['delay_scenario']['censored_services']) for d in days)},
        'runtime':{'torch':str(torch.__version__),'numpy':np.__version__}}
    report['corridor_id']=corridor_id
    (output/'training_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'generation':report['generation'],'evaluation':reports},indent=2),flush=True)
    return report


def predict(planned,observed,resources,cutoff,checkpoint=None):
    """The caller may pass a full trace; no future outcome enters features."""
    saved=torch.load(checkpoint or OUTPUT/'stgnn.pt',map_location='cpu',weights_only=True)
    if saved['resource_fingerprint']!=fingerprint(resources):raise ValueError('Synthetic corridor network mismatch')
    if saved['window']!=WINDOW or saved['horizons']!=list(HORIZONS) or saved['step']!=STEP:raise ValueError('Temporal configuration mismatch')
    x=observed_features(planned,observed,resources,cutoff)[-WINDOW:]
    if len(x)<WINDOW:x=np.concatenate([np.repeat(x[:1],WINDOW-len(x),axis=0),x])
    torch.set_num_threads(2)
    model=STGNN();model.load_state_dict(saved['state']);model.eval()
    with torch.no_grad():
        mean,upper=model(torch.tensor(x[None]/np.array(saved['scale'],dtype=np.float32)),torch.tensor(saved['adjacency']))
    mean=mean.numpy()[0]*saved['target_scale']/60
    upper=(upper.numpy()[0]*saved['target_scale']+np.array(saved['calibration_minutes']))/60
    if not np.isfinite(upper).all():raise ValueError('Invalid forecast')
    return [Forecast(resource_id=r.id,origin_hrs=cutoff,horizon_hrs=h,expected_delay_hrs=float(mean[n,k]),
        upper_delay_hrs=float(max(mean[n,k],upper[n,k]))) for n,r in enumerate(resources) for k,h in enumerate(HORIZONS)]


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=40)
    parser.add_argument('--corridor',default='walajabad_palur')
    args=parser.parse_args();train(args.epochs,args.corridor)
