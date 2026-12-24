"""Small graph convolution + GRU forecasting model, trained on scenario days."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .contracts import Forecast
from .network import build_network
from .timetable import load_movements, DATA
from .scenarios import dispatch_passengers, history

WINDOW=8
HORIZONS=(4,16,32)  # 1, 4, 8 hours within the daily planning window
CHECKPOINT=DATA/"stgnn.pt"


def adjacency(resources,routes):
    ids=[r.id for r in resources]; index={rid:i for i,rid in enumerate(ids)}
    a=np.eye(len(ids),dtype=np.float32)
    for route in routes:
        for x,y in zip(route,route[1:]):
            i,j=index[x],index[y]; a[i,j]=a[j,i]=1
    for i,r in enumerate(resources):
        for j,s in enumerate(resources):
            if set(r.conflict_groups)&set(s.conflict_groups): a[i,j]=1
    return a/a.sum(1,keepdims=True)


class STGNN(nn.Module):
    def __init__(self,hidden=16,graph=True):
        super().__init__()
        self.graph=graph
        self.spatial=nn.Linear(8 if graph else 4,hidden)
        self.temporal=nn.GRU(hidden,hidden,batch_first=True)
        self.head=nn.Linear(hidden,len(HORIZONS)*2)

    def forward(self,x,a):
        if self.graph:
            neighbors=torch.einsum('ij,btjf->btif',a,x)
            x=torch.cat((x,neighbors),dim=-1)
        x=torch.relu(self.spatial(x))
        batch,steps,nodes,features=x.shape
        x=x.permute(0,2,1,3).reshape(batch*nodes,steps,features)
        _,state=self.temporal(x)
        out=self.head(state[-1]).reshape(batch,nodes,len(HORIZONS),2)
        mean=torch.nn.functional.softplus(out[...,0])
        upper=mean+torch.nn.functional.softplus(out[...,1])
        return mean,upper


def windows(days):
    xs,ys=[],[]
    for day in days:
        for t in range(WINDOW-1,len(day)-max(HORIZONS)):
            xs.append(day[t-WINDOW+1:t+1])
            ys.append(np.stack([day[t+h,:,0] for h in HORIZONS],axis=-1))
    return np.asarray(xs),np.asarray(ys)


def train(epochs=25,days=24,output=DATA):
    torch.set_num_threads(2); torch.manual_seed(73)
    network=build_network()
    raw,manifest,gaps=load_movements(network)
    base,base_shifts=dispatch_passengers(raw,network[3])
    ids=[r.id for r in network[3]]
    grouped={}
    for m in base: grouped.setdefault(m.train_id,[]).append(m.resource_id)
    a=adjacency(network[3],grouped.values())
    all_days=[]
    for seed in range(1,days+1):
        actual,_=dispatch_passengers(base,network[3],seed,disrupted=seed>days*0.8)
        all_days.append(history(base,actual,ids))
    train_end=int(days*.6); validation_end=int(days*.8)
    splits=[windows(all_days[:train_end]),windows(all_days[train_end:validation_end]),windows(all_days[validation_end:])]
    scale=np.maximum(splits[0][0].std(axis=(0,1,2)),[1,1,1,1]).astype(np.float32)
    target_scale=max(float(splits[0][1].std()),1.0)
    tensors=[(torch.tensor(x/scale),torch.tensor(y/target_scale)) for x,y in splits]
    at=torch.tensor(a)
    model=STGNN(); opt=torch.optim.Adam(model.parameters(),lr=.003)
    best=float('inf'); best_state=None
    x,y=tensors[0]
    for epoch in range(epochs):
        model.train()
        for indices in torch.randperm(len(x)).split(32):
            mean,upper=model(x[indices],at)
            error=y[indices]-upper
            loss=nn.functional.smooth_l1_loss(mean,y[indices])+torch.maximum(.9*error,-.1*error).mean()
            opt.zero_grad();loss.backward();opt.step()
        model.eval()
        with torch.no_grad():
            mean,_=model(tensors[1][0],at)
            score=(mean-tensors[1][1]).abs().mean().item()
        if score<best:
            best=score;best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state);model.eval()
    with torch.no_grad(): mean,upper=model(tensors[2][0],at)
    pred=mean.numpy()*target_scale; upper=upper.numpy()*target_scale
    test_x,test_y=splits[2]
    persistence=np.repeat(test_x[:,-1,:,0,None],len(HORIZONS),axis=-1)
    # Non-graph baseline: a fitted per-resource affine persistence predictor.
    tx,ty=splits[0]; last=tx[:,-1,:,0]
    non_graph=np.zeros_like(test_y)
    for n in range(len(ids)):
        design=np.column_stack((last[:,n],np.ones(len(last))))
        weights=np.linalg.lstsq(design,ty[:,n,:],rcond=None)[0]
        non_graph[:,n,:]=np.maximum(0,np.column_stack((test_x[:,-1,n,0],np.ones(len(test_x))))@weights)
    report={"training":"published timetable + synthetic passenger histories; not real observations",
        "train_seeds":list(range(1,train_end+1)),"validation_seeds":list(range(train_end+1,validation_end+1)),
        "test_seeds":list(range(validation_end+1,days+1)),"held_out":"longer and more severe disruption family",
        "epochs":epochs,"resources":len(ids),"horizons_minutes":[h*15 for h in HORIZONS],
        "test_mae_minutes":{"stgnn":float(np.abs(pred-test_y).mean()),"timetable":float(np.abs(test_y).mean()),
                            "persistence":float(np.abs(persistence-test_y).mean()),"non_graph":float(np.abs(non_graph-test_y).mean())},
        "upper_90_coverage":float((test_y<=upper).mean()),"coverage":"incomplete", "gaps":gaps,
        "base_reconciliation":{"services":len(base_shifts),"max_origin_shift_hrs":max(base_shifts.values(),default=0)},
        "source_manifest":manifest}
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    torch.save({"state":best_state,"resource_ids":ids,"adjacency":a.tolist(),"scale":scale.tolist(),
                "target_scale":target_scale,"version":"stgnn-v1-seed73","window":WINDOW,"horizons":HORIZONS},output/"stgnn.pt")
    (output/"training_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    np.savez_compressed(output/"history_sample.npz",history=all_days[0],adjacency=a)
    return report


def predict(observations,resources,cutoff_hrs,checkpoint=CHECKPOINT):
    torch.set_num_threads(2)
    saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
    if saved["resource_ids"]!=[r.id for r in resources]: raise ValueError("Model/resource ordering mismatch")
    if tuple(saved["horizons"])!=HORIZONS or saved["window"]!=WINDOW:
        raise ValueError("Checkpoint temporal configuration mismatch")
    end=int(cutoff_hrs/.25)+1
    if len(observations)<end: raise ValueError("History does not reach cutoff")
    observed=observations[:end][-WINDOW:]
    if len(observed)<WINDOW: observed=np.concatenate([np.repeat(observed[:1],WINDOW-len(observed),axis=0),observed])
    model=STGNN();model.load_state_dict(saved["state"]);model.eval()
    with torch.no_grad():
        mean,upper=model(torch.tensor(observed[None]/np.asarray(saved["scale"],dtype=np.float32)),torch.tensor(saved["adjacency"]))
    mean=mean.numpy()[0]*saved["target_scale"]/60
    upper=upper.numpy()[0]*saved["target_scale"]/60
    if not np.isfinite(mean).all() or not np.isfinite(upper).all(): raise ValueError("Nonfinite model output")
    return [Forecast(resource_id=r.id,origin_hrs=cutoff_hrs,horizon_hrs=h*.25,
                     expected_delay_hrs=float(mean[n,k]),upper_delay_hrs=float(upper[n,k]))
            for n,r in enumerate(resources) for k,h in enumerate(HORIZONS)],saved["version"]


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--epochs",type=int,default=25);parser.add_argument("--days",type=int,default=24)
    args=parser.parse_args();print(json.dumps(train(args.epochs,args.days)["test_mae_minutes"],indent=2))
