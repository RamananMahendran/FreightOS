"""Exact replay geometry from a plan's frozen resources, never fallback routing."""
from .geo import FreightNetworkGeo,TrackGeometry,_cumulative_distances_m


def from_resource_plan(plan):
    ctx=plan.passenger_context
    resources={r.id:r for r in ctx.resources}
    names=ctx.provenance.get('station_names',{})
    stations={};corridors={};geometries={}
    for train in plan.trains:
        route=ctx.routes.get(train.id,[]);path=[]
        for leg in route:
            r=resources[leg.resource_id]
            coords=r.path if leg.direction>=0 else list(reversed(r.path))
            if len(coords)<2:raise ValueError(f'Missing replay geometry for {r.id}')
            if path and path[-1]!=tuple(coords[0]):
                # Never draw an invented connector between disconnected tracks.
                raise ValueError(f'Disconnected replay path for {train.id}')
            path.extend(tuple(p) for p in (coords[1:] if path else coords))
        if not path:continue
        cum=_cumulative_distances_m(path)
        geom=TrackGeometry(train.segment_id,train.origin,train.destination,path,cum,cum[-1],path[0],path[-1],
                           '', 'Origin queue',path[0])
        geometries[(train.origin,train.destination,train.segment_id)]=geom
        corridors[f'{train.origin}->{train.destination}']={'path':path}
        for sid,coord in ((train.origin,path[0]),(train.destination,path[-1])):
            stations[sid]={'id':sid,'name':names.get(sid,sid),'lon':coord[0],'lat':coord[1],'kind':'station'}
    net=FreightNetworkGeo(source='frozen_passenger_resource_graph',stations=list(stations.values()),sidings=[],
        track_lines=[{'way_id':r.id,'railway':'rail','coords':r.path} for r in resources.values() if len(r.path)>1],corridors=corridors)
    net._resolved_cache.update(geometries)
    return net
