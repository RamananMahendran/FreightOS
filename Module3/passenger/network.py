"""Compress shared OSM geometry into reproducible, exclusive simulation sections."""
from __future__ import annotations
import json
import math
from pathlib import Path
import networkx as nx
from .contracts import Resource, RouteLeg

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "Module4/data/chennai_freight_network.json"


def distance(a, b):
    lon1, lat1, lon2, lat2 = map(math.radians, (*a, *b))
    d = math.sin((lat2-lat1)/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
    return 6371 * 2 * math.asin(min(1, math.sqrt(d)))


def build_network(path=SNAPSHOT):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    graph, coords = nx.Graph(), {}
    for route in data["corridors"].values():
        nodes = list(map(str, route["node_ids"]))
        coords.update(zip(nodes, route["path"]))
        for a,b in zip(nodes,nodes[1:]):
            if a != b:
                graph.add_edge(a,b,weight=max(distance(coords[a],coords[b]),1e-6))
    station_nodes = {}
    for station in data["stations"]:
        point = [station["lon"], station["lat"]]
        nearest = min(coords, key=lambda n: distance(point,coords[n]))
        if distance(point,coords[nearest]) <= 0.75:
            station_nodes[station["id"]] = nearest
    anchors = {n for n in graph if graph.degree(n) != 2} | set(station_nodes.values())
    for route in data["corridors"].values():
        anchors.update([str(route["node_ids"][0]),str(route["node_ids"][-1])])
    chains, visited = [], set()
    for start in sorted(anchors):
        for second in sorted(graph[start]):
            if tuple(sorted((start,second))) in visited:
                continue
            chain=[start,second]
            visited.add(tuple(sorted((start,second))))
            while chain[-1] not in anchors:
                following=next(n for n in graph[chain[-1]] if n != chain[-2])
                visited.add(tuple(sorted((chain[-1],following))))
                chain.append(following)
            chains.append(min(tuple(chain),tuple(reversed(chain))))
    resources, edge_map = [], {}
    for i,chain in enumerate(sorted(set(chains))):
        rid=f"CHN_SECTION_{i:04d}"
        length=sum(graph[a][b]["weight"] for a,b in zip(chain,chain[1:]))
        # Branch nodes are explicit conservative junction conflict groups.
        groups=[f"JUNCTION_{n}" for n in (chain[0],chain[-1]) if graph.degree(n)>2]
        resources.append(Resource(id=rid,length_km=length,path=[coords[n] for n in chain],conflict_groups=groups))
        for a,b in zip(chain,chain[1:]):
            edge_map[(a,b)]=(rid,1)
            edge_map[(b,a)]=(rid,-1)
    return data,graph,station_nodes,resources,edge_map


def path_legs(nodes, edge_map, resources, speed_kmh=50.0):
    lookup={r.id:r for r in resources}
    result=[]
    for a,b in zip(map(str,nodes),map(str,nodes[1:])):
        if a==b:
            continue
        rid,direction=edge_map[(a,b)]
        if not result or result[-1].resource_id != rid:
            result.append(RouteLeg(resource_id=rid,direction=direction,duration_hrs=lookup[rid].length_km/speed_kmh))
    return result


def freight_routes(trains, network):
    data,graph,stations,resources,edge_map=network
    routes={}
    for train in trains:
        key=f"{train['origin']}->{train['destination']}"
        reverse=f"{train['destination']}->{train['origin']}"
        if key in data["corridors"]:
            nodes=data["corridors"][key]["node_ids"]
        elif reverse in data["corridors"]:
            nodes=list(reversed(data["corridors"][reverse]["node_ids"]))
        else:
            nodes=nx.shortest_path(graph,stations[train["origin"]],stations[train["destination"]],weight="weight")
        routes[train["id"]]=path_legs(nodes,edge_map,resources)
    return routes
