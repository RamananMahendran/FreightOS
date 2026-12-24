"""Map published timing points into explicitly synthetic boundary projections."""
import json
from datetime import datetime, timedelta
from pathlib import Path
import networkx as nx
from .contracts import Movement
from .network import path_legs

DATA=Path(__file__).resolve().parents[1]/"data/passenger"
# Boundary proxies retain the source times but project the endpoint spatially.
# These are deliberately disclosed demo assumptions, not station equivalences.
STATIONS={"MMC":"OSM_NODE_2481969291","TBM":"OSM_NODE_5286945822",
          "MS":"OSM_NODE_5275790188","ENR":"OSM_NODE_5274094702",
          "PON":"OSM_NODE_5311732624","KOK":"OSM_NODE_5274761658",
          "MSB":"OSM_NODE_2481258999","CGL":"OSM_NODE_5311775875",
          "GPD":"OSM_NODE_5311732624","CJ":"OSM_NODE_261716087"}
PROXIES={"MSB":"Chennai Park","CGL":"Paranur","GPD":"Ponneri","CJ":"Walajabad"}


def load_movements(network, epoch="2023-07-17T00:00:00+05:30",horizon=24):
    data=json.loads((DATA/"timetable.json").read_text(encoding="utf-8"))
    express=json.loads((DATA/"express_sample.json").read_text(encoding="utf-8"))
    data["services"].extend(express["services"])
    _,graph,stations,resources,edge_map=network
    manifest={"source_url":data["source_url"],"effective_from":data["effective_from"],
              "source_services":len(data["services"]),"excluded_pdf_cells":len(data["skipped_cells"]),
              "boundary_proxies":PROXIES,"mapped_services":[],"excluded_services":[],
              "inferred":"Distances interpolate passage times between published timing points on the snapshot graph"}
    movements=[]
    manifest["express_sources"]=[s["source_url"] for s in express["services"]]
    manifest["scenario_type"]="synthetic mixed-edition demonstration, not historical replay"
    start=datetime.fromisoformat(epoch)
    gaps=list(data["gaps"])+["Physical track/parallel-line assignments and junctions are not operationally validated",
        express["note"],
        "Boundary stations are spatial proxies: "+str(PROXIES),"Intermediate passage times are interpolated, not published observations"]
    if start.date().isoformat()<data["effective_from"]:
        raise ValueError("Scenario precedes timetable effective date")
    for offset in range(-1,int(horizon//24)+1):
        date=start+timedelta(days=offset)
        for service in data["services"]:
            if date.weekday() not in service["weekdays"]: continue
            tid=f"P_{service['train_id']}_{date.date().isoformat()}"
            count=0
            for a,b in zip(service["stops"],service["stops"][1:]):
                if a["code"] not in STATIONS or b["code"] not in STATIONS: continue
                src,dst=STATIONS[a["code"]],STATIONS[b["code"]]
                if src not in stations or dst not in stations or src==dst: continue
                try: nodes=nx.shortest_path(graph,stations[src],stations[dst],weight="weight")
                except nx.NetworkXNoPath: continue
                legs=path_legs(nodes,edge_map,resources)
                t0=a["time_hrs"]+24*offset
                t1=b["time_hrs"]+24*offset
                if t1<=t0: raise ValueError(f"Invalid published order {tid}")
                if t1<0 or t0>horizon: continue
                total=sum(x.duration_hrs for x in legs)
                if total<=0: continue
                for leg in legs:
                    end=t0+(t1-(a['time_hrs']+24*offset))*leg.duration_hrs/total
                    movements.append(Movement(train_id=tid,resource_id=leg.resource_id,enter_hrs=t0,exit_hrs=end,
                                              direction=leg.direction,service_type="passenger"))
                    t0=end
                    count+=1
            (manifest["mapped_services"] if count else manifest["excluded_services"]).append(tid)
    manifest["mapped_services"]=sorted(set(manifest["mapped_services"]))
    manifest["excluded_services"]=sorted(set(manifest["excluded_services"]))
    gaps.append(f"{len(manifest['excluded_services'])} dated services have no mapped leg; mapped services may be partial")
    return movements,manifest,gaps
