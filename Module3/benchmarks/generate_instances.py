import argparse, json, random, hashlib, math
from pathlib import Path
from collections import defaultdict
from itertools import groupby
from datetime import date
from Module3.optimization.problem import Cargo, Train, Problem

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'output/module3_benchmark'
CFG = json.loads(Path(__file__).with_name('config.json').read_text())
def digest(data):
    return hashlib.sha256(data).hexdigest()

def routes(net):
    # Collapse contiguous edges with the same corridor membership.
    owners = defaultdict(set)
    edges = {}
    for od,v in net.items():
        ids = v['node_ids']
        edges[od] = [tuple(sorted(pair)) for pair in zip(ids,ids[1:])]
        for pair in edges[od]:
            owners[pair].add(od)
    result = {}
    for od,v in net.items():
        points = v['path']
        lengths = [math.hypot((a[0]-b[0])*.974,a[1]-b[1]) for a,b in zip(points,points[1:])]
        legs = []
        for _,group in groupby(enumerate(edges[od]),lambda x: owners[x[1]]):
            block = list(group)
            resource = str(min(edge for i,edge in block))
            duration = sum(lengths[i] for i,_ in block)/sum(lengths)*v['distance_km']/80
            legs.append((resource,duration))
        result[od] = tuple(legs)
    return result

def generate(source,paths,size,ratio,traffic,seed):
    n,m,k = size
    rng = random.Random(f'{n}-{seed}')
    ods = rng.sample(sorted(source),k)
    trains,cargos = [],[]
    caps = [2600,2800,2400]
    for i in range(n):
        od = ods[i%k]
        route = paths[od]
        if traffic=='congested':
            half = sum(d for _,d in route)/2
            route = ((od,half),('synthetic-'+str((i%k)//2),half))
        trains.append(Train(od,caps[(i//k)%3],rng.uniform(0,12),route))
    cumulative = 0
    for od in ods:
        fleet = [t for t in trains if t.od==od]
        cap = sum(t.cap for t in fleet)
        cumulative += cap
        count = round(m*cumulative/sum(t.cap for t in trains))-len(cargos)
        for attempt in range(1000):
            weights = [rng.lognormvariate(0,.55) for _ in range(count)]
            scale = cap*ratio/sum(weights)
            units = [round(w*scale) for w in weights]
            units[-1] += cap*ratio-sum(units)
            if min(units)>0 and max(units)<=100*max(t.cap for t in fleet):
                break
        else:
            raise ValueError('shipment resampling failed')
        for w in units:
            row = rng.choices(source[od],weights=[v['weight'] for v in source[od]])[0]
            release = rng.uniform(0,12)
            start = max(min(t.ready for t in fleet if t.cap>=w/100),release)
            slack = rng.uniform(4,12) if traffic=='normal' else rng.uniform(.25,3)
            due = start+sum(d for _,d in fleet[0].route)+slack
            cargos.append(Cargo(od,w/100,row['priority'],release,due))
    return Problem(tuple(cargos),tuple(trains))

def load_case(key,meta,policy):
    raw = (OUT/'instances'/f'{key}.json').read_bytes()
    if digest(raw)!=meta['hash']:
        raise ValueError('Input hash mismatch')
    c,t,_,h,g = json.loads(raw)
    return Problem(tuple(Cargo(*x) for x in c),tuple(Train(*x[:3],tuple(map(tuple,x[3]))) for x in t),policy,h,g)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite',choices=['chennai'],default='chennai')
    parser.parse_args()
    raw = (ROOT/'Module2/data/forecasted_cargos.json').read_bytes()
    network = (ROOT/'Module4/data/chennai_freight_network.json').read_bytes()
    source = defaultdict(list)
    for c in json.loads(raw):
        source[c['origin']+'->'+c['destination']].append(c)
    paths = routes(json.loads(network)['corridors'])
    folder = OUT/'instances'
    folder.mkdir(parents=True,exist_ok=True)
    manifest = {}
    def save(key,p,split,ratio,traffic):
        data = json.dumps(p, separators=(',',':')).encode()
        file = folder/(key+'.json')
        if file.exists() and file.read_bytes()!=data:
            raise ValueError(f'Existing input differs: {file}')
        file.write_bytes(data)
        manifest[key] = dict(split=split,ratio=ratio,traffic=traffic,fleet=len(p.trains),
                             cargos=len(p.cargos),hash=digest(data))
    first = min(date.fromisoformat(c['due_date'][:10]) for c in json.loads(raw))
    cargos = tuple(Cargo(od,c['weight'],c['priority'],0,max(24,24*(date.fromisoformat(c['due_date'][:10])-first).days))
                   for od,rows in source.items() for c in rows)
    trains = tuple(Train(od,cap,r,paths[od]) for od in source for cap,r in [(2600,1),(2800,1.8)])
    save('forecast',Problem(cargos,trains,horizon=336),'forecast',0,'snapshot')
    for size in CFG['sizes']:
        for ratio in CFG['ratios']:
            for traffic in ['normal','congested']:
                for seed in range(1000,1010):
                    key = f'{size[0]:03}-{ratio}-{traffic}-{seed}'
                    save(key,generate(source,paths,size,ratio,traffic,seed),
                         'development' if seed<1003 else 'evaluation',ratio,traffic)
    (OUT/'manifest.json').write_text(json.dumps(dict(forecast=digest(raw),network=digest(network),
        config=CFG,cases=manifest),indent=2))
    print(len(manifest),'cases including forecast',len(cargos),sum(c.weight for c in cargos),'tonnes')
if __name__=='__main__':
    main()
