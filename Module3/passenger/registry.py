"""Configured corridor packs. Never reuse a checkpoint across network identities."""
import copy
import json
from pathlib import Path
import numpy as np
from .timetable import DATA
from .contracts import Resource
from .network import distance

REGISTRY=DATA/'benchmark_corridors.json'
DEFAULT='walajabad_palur'


def definitions():
    rows=json.loads(REGISTRY.read_text(encoding='utf-8'))
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate corridor IDs')
    for row in rows:
        if Path(row['artifact_directory']).name!=row['artifact_directory']:raise ValueError('Invalid artifact directory')
    return rows


def configuration(corridor_id=DEFAULT):
    try:return next(r for r in definitions() if r['id']==corridor_id)
    except StopIteration:raise ValueError(f'Unknown benchmark corridor: {corridor_id}') from None


def output_directory(corridor_id=DEFAULT):
    return DATA/configuration(corridor_id)['artifact_directory']


def build_inputs(corridor_id=DEFAULT):
    from .synthetic_corridor import spatial_network
    from .corridor import mainline,load_timetable,DIRECTORY
    config=configuration(corridor_id)
    if corridor_id==DEFAULT:
        patterns=load_timetable()
        resources,adjacency,audit=spatial_network()
        return resources,adjacency,{**audit,'corridor':config},patterns
    # A custom pack can supply a documented resource graph and source-pattern
    # schema directly, without adding a special case to training or scheduling.
    if 'input_network' in config:
        root=output_directory(corridor_id)
        data=json.loads((root/'input_network.json').read_text())
        patterns=json.loads((root/'input_patterns.json').read_text())
        resources=[Resource.model_validate(r) for r in data['resources']]
        if not resources or len({r.id for r in resources})!=len(resources):
            raise ValueError('Corridor requires unique resource IDs')
        if any(len(r.path)<2 or r.length_km<=0 for r in resources):
            raise ValueError('Corridor requires positive lengths and mapped paths')
        if any(a.path[-1]!=b.path[0] for a,b in zip(resources,resources[1:])):
            raise ValueError('Resources must form a continuous ordered corridor')
        if not patterns.get('services') or any(s.get('direction') not in (-1,1)
                for s in patterns['services']+patterns.get('nonstop_envelopes',[])):
            raise ValueError('Custom passenger patterns require explicit direction +1 or -1')
        a=np.asarray(data['adjacency'],dtype=np.float32)
        if a.shape!=(len(resources),len(resources)) or not np.isfinite(a).all() or (a<0).any() or (a.sum(1)<=0).any():
            raise ValueError('Invalid corridor adjacency')
        return resources,a/a.sum(1,keepdims=True),{**data['provenance'],'corridor':config},patterns
    patterns=load_timetable()
    whole,audit=mainline();path=whole.path
    graph=json.loads((DIRECTORY/'live_network.json').read_text())
    def anchor(which,default):
        sid=config.get(which+'_station_id')
        if not sid:return default
        p=next(n['properties'] for n in graph['nodes'] if n['properties'].get('id')==sid)
        coord=[p['longitude'],p['latitude']]
        i=min(range(len(path)),key=lambda i:distance(path[i],coord))
        if distance(path[i],coord)>.3:raise ValueError('Station too far from audited main line')
        return i
    start,end=anchor('start',0),anchor('end',len(path)-1)
    if end-start<3:raise ValueError('Corridor must contain at least three geometry edges')
    cumulative=[0.]
    for a,b in zip(path,path[1:]):cumulative.append(cumulative[-1]+distance(a,b))
    fractions=(cumulative[start]/cumulative[-1],cumulative[end]/cumulative[-1])
    crop=path[start:end+1];cuts=[0,len(crop)//3,2*len(crop)//3,len(crop)-1]
    resources=[]
    for i,(a,b) in enumerate(zip(cuts,cuts[1:])):
        points=crop[a:b+1]
        resources.append(Resource(id=f'{corridor_id}_CELL_{i+1}',length_km=sum(distance(x,y) for x,y in zip(points,points[1:])),
            path=points,clearance_hrs=whole.clearance_hrs,conflict_groups=[f'{corridor_id}_EXCLUSIVE']))
    patterns=copy.deepcopy(patterns);patterns['minimum_duration_minutes']=1.
    for s in patterns['services']+patterns['nonstop_envelopes']:
        a,b=fractions if s['origin']=='WJ' else (1-fractions[1],1-fractions[0])
        t0,t1=s['depart_hrs'],s['arrive_hrs']
        s['parent_depart_hrs']=t0;s['parent_arrive_hrs']=t1
        s['depart_hrs']=t0+(t1-t0)*a;s['arrive_hrs']=t0+(t1-t0)*b
    adjacency=np.array([[1,1,0],[1,1,1],[0,1,1]],dtype=np.float32)
    adjacency/=adjacency.sum(1,keepdims=True)
    return resources,adjacency,{**audit,'corridor':config,'subsection_fractions':list(fractions),
        'track_edge_ids':audit['track_edge_ids'][start:end],'track_segment_ids':audit['track_segment_ids'][start:end],
        'length_km':sum(r.length_km for r in resources)},patterns


def catalog():
    result=[]
    for config in definitions():
        directory=output_directory(config['id'])
        ready=all((directory/f).exists() for f in ('network.json','scenarios.json'))
        trained=ready and (directory/'stgnn.pt').exists()
        rows=[]
        if ready:
            scenarios=json.loads((directory/'scenarios.json').read_text())
            rows=[{'id':d['id'],'family':d['split'],'label':f"{'Severe disruption' if d['split']=='stress_test' else 'Ordinary'} · {d['id']}"}
                  for d in scenarios if d['split'] in ('test','stress_test')]
        result.append({**config,'ready':ready,'model_available':trained,'scenarios':rows,
            'status':'synthetic benchmark' if ready else 'prepare corridor pack first'})
    return result
