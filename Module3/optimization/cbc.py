"""Sparse CBC formulation. Keep the constant 0.5 outside CBC for bound translation."""
import re
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
from itertools import combinations
from collections import defaultdict
import pulp as lp
from .search import Decoder
from .problem import Plan, validate

def solve(p,deadline,log):
    decoder = Decoder(p)
    start = decoder.greedy()
    metrics = validate(p,start)
    info = dict(first=perf_counter(),status='greedy only',bound=0.,fallback=True)
    if not p.cargos or not any(decoder.options):
        return start,dict(info,status='trivial optimum',fallback=False,proven=True)
    model = lp.LpProblem('dispatch',lp.LpMinimize)
    def var(name,value,upper=1,binary=True,lower=0):
        v = lp.LpVariable(name,lower,upper,cat='Binary' if binary else 'Continuous')
        v.setInitialValue(min(upper,max(lower,value)))
        return v
    H = p.horizon
    C,T = p.cargos,p.trains
    active,entries,loads = {},{},defaultdict(list)
    conflicts = defaultdict(list)
    twins = {}
    cost = []
    for i,t in enumerate(T):
        end = sum(d for s,d in t.route)
        if t.ready+end>H:
            continue
        on = active[i] = var(f'u{i}',int(bool(start.entries[i])))
        previous = twins.get(t)
        if previous is not None:
            model += on<=active[previous]
        twins[t] = i
        lo = t.ready
        for k,(s,d) in enumerate(t.route):
            hi = H-end
            value = start.entries[i][k] if start.entries[i] else lo
            v = entries[i,k] = var(f'e{i}_{k}',value,hi,False,lo)
            if k:
                model += v>=entries[i,k-1]+t.route[k-1][1]
            conflicts[s].append((i,v,lo,hi,value))
            lo += d
            end -= d
    for j,(c,opts) in enumerate(zip(C,decoder.options)):
        if not opts:
            continue
        if j%50==0 and perf_counter()>=deadline:
            return start,info
        chosen = start.allocation[j]
        arr = start.entries[chosen][-1]+T[chosen].route[-1][1] if chosen>=0 else c.due
        late = var(f'l{j}',max(0,arr-c.due),max(0,H-c.due),False)
        xs = []
        for i in opts:
            x = var(f'x{j}_{i}',int(chosen==i))
            xs.append(x)
            loads[i].append((x,c.weight))
            model += x<=active[i]
            if c.release>T[i].ready:
                model += entries[i,0]>=T[i].ready+(c.release-T[i].ready)*x
            route = T[i].route
            model += late>=entries[i,len(route)-1]+route[-1][1]-c.due-max(0,H-c.due)*(1-x)
        model += lp.lpSum(xs)<=1
        cost.append(c.priority*((1/48)*late-lp.lpSum(xs)))
    for i,on in active.items():
        cap = T[i].cap
        load = lp.lpSum(x*w for x,w in loads[i])
        model += on<=lp.lpSum(x for x,w in loads[i])
        model += load<=cap*on
        slack = 0
        if p.policy=='soft':
            slack = var(f's{i}',max(0,metrics['remaining'][i]/cap-.4) if start.entries[i] else 0,.6,False)
            cost.append(decoder.total*slack)
        model += load>=cap*(.6*on-slack)
    count = 0
    for events in conflicts.values():
        for (i,a,l,h,av),(j,b,m,n,bv) in combinations(events,2):
            if i==j or h+p.gap<=m or n+p.gap<=l:
                continue
            z = var(f'z{count}',int(av<=bv))
            count += 1
            off = 2-active[i]-active[j]
            model += b-a>=p.gap-(h+p.gap-m)*(1-z+off)
            model += a-b>=p.gap-(n+p.gap-l)*(z+off)
    model += lp.lpSum(cost)
    seconds = deadline-perf_counter()
    if seconds<=0:
        return start,info
    solver = lp.PULP_CBC_CMD(msg=False)
    # CBC serial mode (zero additional worker threads). Bound the child even
    # during presolve, when CBC's internal clock may not be checked.
    with TemporaryDirectory() as temp:
        mps,mst,sol = [str(Path(temp)/('case.'+ext)) for ext in ('mps','mst','sol')]
        vs,names,cons,_ = model.writeMPS(mps,rename=1)
        solver.writesol(mst,model,vs,names,cons)
        left = deadline-perf_counter()
        if left<=0:
            return start,info
        args = [solver.path,'case.mps','-mips','case.mst','-threads','0','-ratio','0','-timeMode','elapsed',
                '-sec',str(max(.001,left-min(.25,left*.1))),'-solve','-printingOptions','all','-solution',sol]
        with log.open('w') as stream:
            try:
                subprocess.run(args,cwd=temp,stdout=stream,stderr=subprocess.STDOUT,timeout=left,check=True,
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            except subprocess.TimeoutExpired:
                return start,dict(info,status='external cutoff')
        status,values,_,_,_,solution = solver.readsol_MPS(sol,model,vs,names,cons)
        model.assignVarsVals(values)
        model.assignStatus(status,solution)
    trace = log.read_text(errors='replace')
    info['start_read'] = 'mipstart values read' in trace.lower()
    info['start_used'] = 'mipstart provided solution' in trace.lower()
    info.update(pulp_status=lp.LpStatus[model.status],solution_status=lp.LpSolution[model.sol_status])
    match = re.search(r'Lower bound:\s+([-+.\deE]+)',trace)
    if match:
        info['bound'] = max(0,.5+.5*(float(match[1])-.001)/decoder.total)
    if model.sol_status not in (lp.LpSolutionOptimal,lp.LpSolutionIntegerFeasible) or 'No feasible solution found' in trace:
        return start,dict(info,status='no CBC incumbent')
    proven = 'Result - Optimal solution found' in trace and model.sol_status==lp.LpSolutionOptimal
    allocation = [-1]*len(C)
    for i,pairs in loads.items():
        for x,_ in pairs:
            if x.value()>.5:
                j = int(x.name[1:].split('_')[0])
                if allocation[j]!=-1:
                    raise ValueError('duplicate assignment')
                allocation[j] = i
    times = tuple(tuple(entries[i,k].value() for k in range(len(t.route))) if i in active and active[i].value()>.5
                  else () for i,t in enumerate(T))
    result = Plan(tuple(allocation),times,.5+.5*lp.value(model.objective)/decoder.total)
    score = validate(p,result)['objective']
    if proven and score>start.objective+1e-6:
        raise ValueError('CBC optimum worse than warm start')
    if proven:
        info['bound'] = score
    info.update(status='optimal' if proven else ('time limit' if 'Stopped on time' in trace else 'feasible'),
                proven=proven,fallback=score>start.objective+1e-6)
    return (start if info['fallback'] else result),info
