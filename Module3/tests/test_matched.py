from itertools import product,permutations
from time import perf_counter
import pytest
from Module3.optimization.problem import Cargo,Train,Problem,Plan,validate
from Module3.optimization import cbc,search

def instance(weights,policy='hard'):
    return Problem(tuple(Cargo('a',w,1,j,1+j*.25) for j,w in enumerate(weights)),
                   tuple(Train('a',100,i*.25,(('s',1),)) for i in range(2)),policy)

def enumerate_cost(p):
    best = float('inf')
    for assignment in product(range(-1,len(p.trains)),repeat=len(p.cargos)):
        for order in permutations(range(len(p.trains))):
            free = cost = 0
            for i in order:
                group = [c for c,x in zip(p.cargos,assignment) if x==i]
                if not group:
                    continue
                load = sum(c.weight for c in group)
                if load>100 or (p.policy=='hard' and load<60):
                    break
                dep = max(free,p.trains[i].ready,max(c.release for c in group))
                free = dep+p.gap
                cost += sum(max(0,dep+1-c.due)/48 for c in group)
                cost += len(assignment)*max(0,.6-load/100)
            else:
                best = min(best,.5*(cost+assignment.count(-1))/(len(assignment) or 1))
    return best

@pytest.mark.parametrize('policy',['hard','soft'])
@pytest.mark.parametrize('weights',[[],[59],[60],[100],[45,35,60,35],[101]])
def test_optimum(weights,policy,tmp_path):
    p = instance(weights,policy)
    plan,meta = cbc.solve(p,perf_counter()+3,tmp_path/'proof.log')
    assert meta.get('proven'),meta
    assert validate(p,plan)['objective']==pytest.approx(enumerate_cost(p),abs=1e-6)
    runs = [search.solve(p,'M3',21,perf_counter()+2,8,3)[0] for _ in range(2)]
    assert runs[0]==runs[1]
    assert validate(p,runs[0])['objective']>=plan.objective-1e-6
    d = search.Decoder(p)
    assert d.greedy()==d.build([[],[]],d.order,d.priority,incremental=False)

def test_invalid():
    p = instance([70,80])
    for a,e in [((0,0),((1,),())),((0,1),((1,),(1,))),((0,1),((0,),(.25,))),
                ((0,1,1),((0,),(1,))),((0,1),((0,),(48,)))]:
        with pytest.raises(ValueError):
            validate(p,Plan(a,e,0))
    with pytest.raises(ValueError,match='route'):
        validate(p._replace(cargos=(Cargo('b',70,1,0,1),)),Plan((0,),((0,),()),0))
    with pytest.raises(ValueError,match='objective'):
        validate(p,Plan((-1,-1),((),()),0))

def test_timeout_and_empty_fleet(tmp_path):
    p = instance([70])
    plan,meta = cbc.solve(p,0,tmp_path/'timeout.log')
    assert meta['fallback'] and not meta.get('proven')
    validate(p,plan)
    for case in (p,p._replace(trains=())):
        validate(case,search.solve(case,'M3',0,0)[0])
