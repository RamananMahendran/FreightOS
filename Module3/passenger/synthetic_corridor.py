"""Bounded, data-grounded synthetic passenger scenarios, independent of GA.

Three spatial observation cells retain one exclusive corridor conflict group.
They are not invented signalling blocks or additional operating capacity.
"""
from datetime import date,timedelta
from hashlib import sha256
import json
import numpy as np
from .contracts import Resource,Movement
from .corridor import mainline,load_timetable,DIRECTORY
from .network import distance

OUTPUT=DIRECTORY.parent/'synthetic_wj_palr'
STEP=1/12  # five minutes
WINDOW=12
HORIZONS=(.5,2.,6.)
GROUP='WJ_PALR_EXCLUSIVE_CORRIDOR'


def spatial_network():
    whole,audit=mainline()
    path=whole.path
    cuts=[0,len(path)//3,2*len(path)//3,len(path)-1]
    resources=[]
    for i,(a,b) in enumerate(zip(cuts,cuts[1:])):
        points=path[a:b+1]
        resources.append(Resource(id=f'WJ_PALR_CELL_{i+1}',length_km=sum(distance(x,y) for x,y in zip(points,points[1:])),
            path=points,clearance_hrs=whole.clearance_hrs,conflict_groups=[GROUP]))
    adjacency=np.array([[1,1,0],[1,1,1],[0,1,1]],dtype=np.float32)
    adjacency/=adjacency.sum(axis=1,keepdims=True)
    return resources,adjacency,audit


def fingerprint(resources):
    return sha256(json.dumps([r.model_dump() for r in resources],sort_keys=True).encode()).hexdigest()


def split_movement(tid,start,duration,direction,resources,stretch=None):
    route=resources if direction==1 else list(reversed(resources))
    total=sum(r.length_km for r in route)
    rows=[];cursor=start
    for r in route:
        travel=duration*r.length_km/total*(stretch or {}).get(r.id,1)
        rows.append(Movement(train_id=tid,resource_id=r.id,enter_hrs=cursor,exit_hrs=cursor+travel,
            direction=direction,service_type='passenger'))
        cursor+=travel
    return rows


def generate_timetable(seed,weekday,resources=None,service_window=(5.,23.),max_adjustment_minutes=30,patterns=None):
    resources=resources or spatial_network()[0]
    patterns=patterns or load_timetable()
    rng=np.random.default_rng(seed)
    records=[];movements=[];deferred=[]
    candidates=[]
    empirical=[(s['arrive_hrs']-s['depart_hrs'])*60 for s in patterns['services']]
    for source in patterns['services']+patterns['nonstop_envelopes']:
        if weekday not in source['weekdays']:continue
        nonstop=source['timing_basis']!='published_endpoint_times'
        duration=float(rng.choice(empirical)) if nonstop else (source['arrive_hrs']-source['depart_hrs'])*60
        duration=max(patterns.get('minimum_duration_minutes',8.),duration+float(rng.uniform(-.5,.5)))/60
        reference=(source['depart_hrs']+source['arrive_hrs'])/2-duration/2 if nonstop else source['depart_hrs']
        requested=max(service_window[0],reference+float(rng.uniform(-3,3))/60)
        candidates.append((requested,source['train_id'],duration,source,reference))
    available=service_window[0]
    for requested,tid,duration,source,reference in sorted(candidates):
        departure=max(requested,available)
        adjustment=(departure-requested)*60
        info={'source_train_id':tid,'source_url':source['source_url'],'direction':source.get('direction',1 if source['origin']=='WJ' else -1),
            'source_timing_basis':source['timing_basis'],'source_start_hrs':source['depart_hrs'],
            'source_end_hrs':source['arrive_hrs'],'reference_departure_hrs':reference,'requested_departure_hrs':requested,
            'generated_departure_hrs':departure,'generated_arrival_hrs':departure+duration,
            'adjustment_from_request_minutes':adjustment,'difference_from_reference_minutes':(departure-reference)*60}
        if adjustment>max_adjustment_minutes or departure+duration>service_window[1]:
            deferred.append({**info,'reason':'daily window or maximum adjustment exceeded'});continue
        records.append(info)
        movements.extend(split_movement('SYN_'+tid,departure,duration,info['direction'],resources))
        available=departure+duration+max(r.clearance_hrs for r in resources)
    return {'seed':seed,'weekday':weekday,'service_window_hrs':list(service_window),'records':records,'deferred_services':deferred,
        'movements':[m.model_dump() for m in movements],
        'label':'SYNTHETIC passenger timetable derived from published patterns; not published operating times',
        'unknown_specials_excluded':patterns['unresolved_inventory_services'],
        'max_adjustment_minutes':max_adjustment_minutes,'resource_fingerprint':fingerprint(resources)}


def realize(timetable,seed,resources,stress=False):
    """Exogenous delay/speed scenarios. No freight plan or model is accepted."""
    rng=np.random.default_rng(seed)
    congestion=float(rng.uniform(0,6))/60
    available=0.;actual=[];censored=[];events=[]
    incident=float(rng.uniform(6.5,18.5))
    incident_duration=3 if stress else 1.2
    for row in timetable['records']:
        planned=row['generated_departure_hrs']
        congestion=.75*congestion+float(rng.gamma(1.2,1.5))/60
        extra=float(rng.gamma(1.2,1))/60
        if incident<=planned<incident+incident_duration:
            extra+=float(rng.uniform(12,35) if stress else rng.uniform(4,12))/60
        start=max(planned+congestion+extra,available)
        stretch={r.id:float(rng.uniform(1,1.35 if stress else 1.12)) for r in resources}
        rows=split_movement('SYN_'+row['source_train_id'],start,row['generated_arrival_hrs']-planned,
                            row['direction'],resources,stretch)
        if rows[-1].exit_hrs>24:
            censored.append(row['source_train_id']);continue
        actual.extend(rows)
        available=rows[-1].exit_hrs+max(r.clearance_hrs for r in resources)
        events.append({'train_id':rows[0].train_id,'departure_delay_minutes':(start-planned)*60})
    return actual,{'seed':seed,'family':'long_disruption' if stress else 'ordinary','censored_services':censored,
        'delays':events,'incident_start_hrs':incident,'incident_duration_hrs':incident_duration}


def observed_features(planned,actual,resources,cutoff=24.):
    """Only completed actual passages at/before each observation timestamp."""
    ids={r.id:i for i,r in enumerate(resources)}
    expected={(m.train_id,m.resource_id):m for m in planned}
    x=np.zeros((int(np.floor(cutoff/STEP+1e-8))+1,len(resources),4),dtype=np.float32)
    observations=[m for m in actual if m.exit_hrs<=cutoff]
    for k in range(len(x)):
        t=k*STEP
        if k:x[k,:,0]=x[k-1,:,0]
        for rid,n in ids.items():
            done=[m for m in observations if m.resource_id==rid and m.exit_hrs<=t+1e-9]
            if done:
                latest=max(done,key=lambda m:m.exit_hrs)
                x[k,n,0]=max(0,latest.exit_hrs-expected[(latest.train_id,rid)].exit_hrs)*60
            x[k,n,1]=sum(m.resource_id==rid and t<m.enter_hrs<=t+.5 for m in planned)
        x[k,:,2]=np.sin(2*np.pi*t/24);x[k,:,3]=np.cos(2*np.pi*t/24)
    return x


def targets(planned,actual,resources):
    actual_lookup={(m.train_id,m.resource_id):m for m in actual}
    y=np.zeros((289,len(resources),len(HORIZONS)),dtype=np.float32)
    mask=np.zeros_like(y,dtype=bool)
    for k in range(len(y)):
        t=k*STEP
        for n,r in enumerate(resources):
            for h,horizon in enumerate(HORIZONS):
                upcoming=[m for m in planned if m.resource_id==r.id and t<m.enter_hrs<=t+horizon]
                # Censored outcomes are not mislabeled as zero-delay examples.
                mask[k,n,h]=all((m.train_id,m.resource_id) in actual_lookup for m in upcoming)
                values=[max(0,actual_lookup[(m.train_id,m.resource_id)].exit_hrs-m.exit_hrs)*60 for m in upcoming
                        if (m.train_id,m.resource_id) in actual_lookup]
                y[k,n,h]=max(values,default=0)
    return y,mask


def dataset(corridor_id='walajabad_palur'):
    from .registry import build_inputs
    resources,a,audit,patterns=build_inputs(corridor_id)
    definitions=[('train',range(0,32),False),('validation',range(32,40),False),
                 ('calibration',range(40,48),False),('test',range(48,64),False),('stress_test',range(64,72),True)]
    days=[]
    for split,indices,stress in definitions:
        for i in indices:
            timetable=generate_timetable(1000+i,i%7,resources,patterns=patterns)
            planned=[Movement.model_validate(m) for m in timetable['movements']]
            actual,delay_info=realize(timetable,2000+i,resources,stress)
            days.append({'id':i,'split':split,'timetable':timetable,'actual':[m.model_dump() for m in actual],
                         'delay_scenario':delay_info})
    return resources,a,audit,days
