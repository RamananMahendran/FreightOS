"""Unshifted Walajabad--Palur audit using an explicit live AGE export.

No dispatch_passengers/capacity reconciliation, station substitutions or fallback
network are permitted here. A failed validation remains a failed validation.
"""
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import networkx as nx
from bs4 import BeautifulSoup
from .contracts import Resource, RouteLeg, Movement, PassengerContext
from .network import distance
from .timetable import DATA

DIRECTORY=DATA/'corridor'
SOURCES=DIRECTORY/'sources'
RESOURCE='WJ_PALR_SINGLE_LINE'
STATION_IDS={'WJ':'OSM_NODE_261716087','PALR':'OSM_NODE_3725756379'}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def clock(value):
    if not re.fullmatch(r'\d{2}[:.]\d{2}',value): raise ValueError(f'Invalid clock {value}')
    hour,minute=map(int,re.split('[:.]',value))
    if hour>23 or minute>59: raise ValueError(f'Invalid clock {value}')
    return hour+minute/60


def mainline():
    source=DIRECTORY/'live_network.json'
    data=json.loads(source.read_text(encoding='utf-8'))
    if data.get('source')!='postgresql_apache_age' or data.get('fallback_used') is not False:
        raise ValueError('A successful explicit live database export is required')
    nodes={n['graph_id']:n for n in data['nodes']}
    tags={str(w['id']):w.get('tags',{}) for w in json.loads((SOURCES/'osm_ways.json').read_text())['elements']}
    graph=nx.MultiGraph()
    for edge in data['edges']:
        match=re.fullmatch(r'OSM_WAY_(\d+)_\d+',edge['properties'].get('segment_id',''))
        if edge['label']!='TrackSegment' or not match: continue
        way=match[1]
        if tags.get(way,{}).get('usage')!='main' or tags[way].get('service') in ('siding','yard','spur'): continue
        a,b=nodes[edge['source']]['properties'],nodes[edge['target']]['properties']
        points=[[n['longitude'],n['latitude']] for n in (a,b)]
        graph.add_edge(edge['source'],edge['target'],key=edge['graph_id'],edge=edge,weight=distance(*points))
    if not graph: raise ValueError('No database main-line edges corroborated by OSM metadata')
    points={n:[nodes[n]['properties']['longitude'],nodes[n]['properties']['latitude']] for n in graph}
    endpoints={};offsets={}
    for code,sid in STATION_IDS.items():
        station=next(n['properties'] for n in data['nodes'] if n['properties'].get('id')==sid)
        coord=[station['longitude'],station['latitude']]
        anchor=min(points,key=lambda n:distance(coord,points[n]))
        offsets[code]=distance(coord,points[anchor])
        if offsets[code]>.3: raise ValueError(f'{code} station-to-main-line projection exceeds 300 m')
        endpoints[code]=anchor
    path=nx.shortest_path(graph,endpoints['WJ'],endpoints['PALR'],weight='weight')
    selected=[min(graph[a][b].values(),key=lambda x:(x['weight'],x['edge']['graph_id'])) for a,b in zip(path,path[1:])]
    resource=Resource(id=RESOURCE,length_km=sum(e['weight'] for e in selected),clearance_hrs=2.4/60,path=[points[n] for n in path])
    audit={'source':'postgresql_apache_age_export','exported_at':data['retrieved_at'],'fallback_used':False,
        'database_nodes':len(data['nodes']),'database_edges':len(data['edges']),
        'database_sha256':digest(source),'osm_metadata_sha256':digest(SOURCES/'osm_ways.json'),
        'station_ids':STATION_IDS,'station_projection_km':offsets,'length_km':resource.length_km,
        'track_edge_ids':[e['edge']['graph_id'] for e in selected],
        'track_segment_ids':[e['edge']['properties']['segment_id'] for e in selected],
        'excluded_siding_way_ids':[k for k,v in tags.items() if v.get('service')=='siding'],
        'geometry_length_basis':'geodesic sum of live database coordinates; database lacks length and speed on these edges',
        'operational_boundary_status':'station coordinate projected to main line; signal/block boundary not certified',
        'parent_freight_corridor':'Walajabad to Ennore (selected validation scope is WJ--PALR only)',
        'single_line_source':'https://www.pib.gov.in/PressReleasePage.aspx?PRID=2262619&lang=1&reg=1'}
    return resource,audit


def soup(name):
    return BeautifulSoup((SOURCES/name).read_text(encoding='utf-8'),'html.parser')


def service_days(value):
    if value=='Daily': return list(range(7))
    if value=='Sun': return [6]
    # Some publisher responses contain a replacement character in the range dash.
    if re.fullmatch(r'Mon.Sat',value): return list(range(6))
    raise ValueError(f'Unrecognized operating days: {value!r}')


def load_timetable():
    urls=json.loads((SOURCES/'urls.json').read_text())
    services=[];cross_checks=[]
    station_rows={}
    for code,filename in [('WJ','wj_station.html'),('PALR','palr_station.html')]:
        station_rows[code]={}
        for row in soup(filename).select('table tr'):
            cells=[td.get_text(' ',strip=True) for td in row.select('td')]
            if len(cells)<7 or not re.match(r'^\d{5}\b',cells[0]): continue
            station_rows[code][cells[0][:5]]={'arrival':cells[1],'departure':cells[2],'days':cells[5]}
    for origin,destination,filename in [('WJ','PALR','wj_palr.html'),('PALR','WJ','palr_wj.html')]:
        for row in soup(filename).select('table tr'):
            cells=[td.get_text(' ',strip=True) for td in row.select('td')]
            if not cells: continue
            if len(cells)!=5 or not re.match(r'^\d{5}\b',cells[0]): raise ValueError('Unexpected timetable row')
            tid=cells[0][:5];depart,arrive=clock(cells[1]),clock(cells[2])
            if arrive<=depart: arrive+=24
            item=dict(train_id=tid,origin=origin,destination=destination,depart_hrs=depart,arrive_hrs=arrive,
                weekdays=service_days(cells[4]),timing_basis='published_endpoint_times',source_url=urls[filename],
                source_file=filename,source_sha256=digest(SOURCES/filename),source_departure=cells[1],source_arrival=cells[2])
            services.append(item)
            a=station_rows[origin].get(tid);b=station_rows[destination].get(tid)
            cross_checks.append({'train_id':tid,'endpoint_times_agree':bool(a and b and a['departure']==cells[1] and b['arrival']==cells[2])})
    if len({s['train_id'] for s in services})!=len(services): raise ValueError('Duplicate train ID')
    # Nonstop times on consumer sites are approximate. Preserve their published
    # bounding stops instead of inventing WJ/PALR passage times.
    tokens={'M':0,'Tu':1,'W':2,'Th':3,'F':4,'Sa':5,'Su':6}
    envelopes=[]
    for tid in ('16351','16352','16367','16368','22101','22102'):
        filename=f'train_{tid}.html';document=soup(filename)
        match=re.search(r' runs ([^,]+),',document.get_text(' ',strip=True))
        if not match: raise ValueError(f'No calendar for {tid}')
        origin_days=[tokens[t] for t in match.group(1).split()]
        stops=[];day=0;last=-1
        for row in document.select('tr'):
            cells=[td.get_text(' ',strip=True) for td in row.select('td')]
            if len(cells)!=6 or not cells[0].isdigit():continue
            arrival=None if cells[2]=='First' else clock(cells[2])
            departure=None if cells[3]=='Last' else clock(cells[3])
            first=arrival if arrival is not None else departure
            if first<last:day+=1
            absolute_arrival=None if arrival is None else arrival+24*day
            if departure is not None and arrival is not None and departure<arrival:day+=1
            absolute_departure=None if departure is None else departure+24*day
            last=departure if departure is not None else arrival
            stops.append((cells[1],absolute_arrival,absolute_departure))
        bounds=[(i,s) for i,s in enumerate(stops) if s[0] in ('Kanchipuram','Chengalpattu Jn')]
        if len(bounds)!=2 or bounds[1][0]!=bounds[0][0]+1:raise ValueError(f'Unexpected bracketing stops for {tid}')
        a,b=[s for _,s in bounds];start=a[2];end=b[1]
        if start is None or end is None or end<=start:raise ValueError('Invalid express envelope')
        offset=int(start//24)
        envelopes.append(dict(train_id=tid,origin='WJ' if a[0]=='Kanchipuram' else 'PALR',
            destination='PALR' if a[0]=='Kanchipuram' else 'WJ',depart_hrs=start%24,arrive_hrs=end-24*offset,
            weekdays=[(d+offset)%7 for d in origin_days],origin_weekdays=origin_days,passage_day_offset=offset,
            timing_basis='conservative_bracketing_stop_envelope',source_url=urls[filename],
            bounding_stops=[a[0],b[0]],source_file=filename,source_sha256=digest(SOURCES/filename)))
    inventory=[]
    for row in soup('pyv_passing.html').select('table tr'):
        cells=[td.get_text(' ',strip=True) for td in row.select('td')]
        if not cells: continue
        match=re.match(r'^(\d{5})\b',cells[0])
        if match: inventory.append(match.group(1))
    represented={s['train_id'] for s in services+envelopes}
    unmatched=sorted(set(inventory)-represented)
    return {'services':services,'nonstop_envelopes':envelopes,'endpoint_cross_checks':cross_checks,
        'intermediate_station_inventory':sorted(set(inventory)),
        'unresolved_inventory_services':unmatched,'inventory_source':urls['pyv_passing.html'],
        'effective_date':None,'source_status':'retrieved public secondary schedules; no certified same-edition service manifest',
        'artificial_shift_seconds':0}


def movements_for_day(timetable,day,include_envelopes=True):
    rows=timetable['services']+(timetable['nonstop_envelopes'] if include_envelopes else [])
    return [Movement(train_id='P_'+s['train_id'],resource_id=RESOURCE,enter_hrs=s['depart_hrs'],exit_hrs=s['arrive_hrs'],
        direction=1 if s['origin']=='WJ' else -1,service_type='passenger') for s in rows if day.weekday() in s['weekdays']]


def validate(start_date='2026-12-21'):
    from Module3.optimizer import FreightHeuristicSolverImproved
    from Module4.adapters import plan_from_solver_result,save_plan,load_plan
    from Module4.physics import build_profile
    from Module4.params import LOCOS
    from Module4.cosim import simulate_plan
    from Module4.resource_validation import conflicts,verify_run
    resource,track_audit=mainline(); timetable=load_timetable()
    (DIRECTORY/'track_audit.json').write_text(json.dumps(track_audit,indent=2),encoding='utf-8')
    (DIRECTORY/'timetable.json').write_text(json.dumps(timetable,indent=2),encoding='utf-8')
    gaps=['No certified same-edition passenger manifest or special/diverted-service coverage',
        'Nonstop services use conservative bounding-stop windows, not exact passage times',
        'Station main-line projections are not validated signal/block boundaries or platform routes',
        'Release clearance of 2.4 minutes and freight speed cap of 50 km/h are declared model assumptions',
        'ST-GNN checkpoint from the synthetic network is incompatible and is not used for this corridor']
    if timetable['unresolved_inventory_services']:
        gaps.append('Unresolved through-service inventory: '+', '.join(timetable['unresolved_inventory_services']))
    days=[]
    for offset in range(7):
        day=date.fromisoformat(start_date)+timedelta(days=offset)
        known=movements_for_day(timetable,day,False);all_reservations=movements_for_day(timetable,day)
        trains=[];cargos=[];routes={}
        duration=build_profile(resource.length_km*1000,50/3.6,1600*1000,LOCOS['WAG_9']).total_time_s/3600
        for i,ready in enumerate([5.5,7.5,9.75,11.5,18.3,20.65]):
            origin,destination=('WJ','PALR') if i%2==0 else ('PALR','WJ')
            tid=f'F_{i+1}'
            trains.append(dict(id=tid,origin=origin,destination=destination,ready_time_hrs=ready,
                max_capacity_tons=1000,priority=1,segment_id=RESOURCE))
            cargos.append(dict(id=f'C_{i+1}',origin=origin,destination=destination,weight=100,priority=1,due_date_offset_hrs=24))
            routes[tid]=[RouteLeg(resource_id=RESOURCE,duration_hrs=duration,direction=1 if origin=='WJ' else -1)]
        ctx=PassengerContext(epoch=f'{day.isoformat()}T00:00:00+05:30',resources=[resource],routes=routes,
            reservations=all_reservations,gaps=gaps,provenance={**track_audit,'passenger_times_shifted':False,
                'nonstop_envelope_train_ids':['P_'+s['train_id'] for s in timetable['nonstop_envelopes']],
                'freight_workload':'six explicit validation trains; not a Module2 cargo forecast'},forecast_status='timetable_only_unshifted_corridor')
        segments=[dict(id=RESOURCE,traversing_time_hrs=duration,safe_headway_hrs=.04,distance_km=resource.length_km,speed_limit_kmh=50)]
        solver=FreightHeuristicSolverImproved(trains,cargos,segments,passenger_context=ctx,seed=73,max_iterations=8,population_size=12)
        result=solver.solve();result['passenger_actual']=[m.model_dump() for m in all_reservations]
        plan=plan_from_solver_result(result,trains,cargos,segments)
        report=verify_run(plan,simulate_plan(plan))
        freight_conflicts=[c for c in report['conflicts'] if c['kind']!='PASSENGER_INPUT_CONFLICT']
        zero=resource.model_copy(update={'clearance_hrs':0})
        days.append({'date':day.isoformat(),'published_services':len(known),'nonstop_envelopes':len(all_reservations)-len(known),
            'published_overlap_without_clearance':conflicts(known,[zero]),
            'published_overlap_with_clearance':conflicts(known,[resource]),
            'envelope_or_passenger_overlaps':len([c for c in report['conflicts'] if c['kind']=='PASSENGER_INPUT_CONFLICT']),
            'scheduled_freight':len(plan.resource_schedule),'freight_conflicts':freight_conflicts,
            'schedule_deviations':report['schedule_deviations'],'submitted_errors':report['submitted_errors'],
            'artificial_shift_seconds':0,'passenger_input_unchanged':plan.passenger_context.reservations==all_reservations})
        if offset==0:
            save_plan(plan,DIRECTORY/'unshifted_plan.json')
            assert verify_run(load_plan(DIRECTORY/'unshifted_plan.json'),simulate_plan(load_plan(DIRECTORY/'unshifted_plan.json')))==report
            (DIRECTORY/'simulation_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
            # Negative control: an independently injected freight intrusion must fail.
            intrusion=known[0].model_copy(update={'train_id':'INJECTED_FREIGHT','service_type':'freight'})
            assert any(c['kind']=='FREIGHT_PASSENGER_CONFLICT' for c in conflicts([*known,intrusion],[resource]))
    audit={'corridor':'Walajabad (WJ) -- Palur (PALR)','scope':'10 km section of existing Walajabad--Ennore corridor, not the entire parent corridor',
        'created_at':datetime.now(timezone.utc).isoformat(),'database_access':'confirmed read-only','fallback_used':False,
        'status':'NOT_OPERATIONALLY_VALIDATED','track_audit':track_audit,'timetable_sha256':digest(DIRECTORY/'timetable.json'),
        'artificial_passenger_shift_seconds':0,'days':days,'gaps':gaps,
        'endpoint_cross_check_mismatches':[r for r in timetable['endpoint_cross_checks'] if not r['endpoint_times_agree']],
        'saved_plan_replay_equal':True,'injected_freight_conflict_detected':True}
    (DIRECTORY/'validation_report.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    return audit


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--start-date',default='2026-12-21')
    report=validate(parser.parse_args().start_date)
    print(json.dumps({k:v for k,v in report.items() if k not in ('track_audit','gaps')},indent=2))
