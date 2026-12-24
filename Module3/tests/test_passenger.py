import json
import numpy as np
import pytest
from pydantic import ValidationError
from Module3.passenger.contracts import Resource, RouteLeg, Movement, PassengerContext, Forecast
from Module3.passenger.scheduler import ReservationScheduler
from Module3.passenger.scenarios import history
from Module3.optimizer import FreightHeuristicSolverImproved
from Module4.adapters import plan_from_solver_result
from Module4.resource_validation import conflicts,check_submitted,verify_run
from Module4.tier1_checker import check_plan
from Module4.cosim import simulate_plan


def fixture(horizon=10,forecasts=None,ready=0):
    resources=[Resource(id="shared",length_km=1,clearance_hrs=.1,path=[[80,13],[80.01,13]])]
    passenger=Movement(train_id="P",resource_id="shared",enter_hrs=0,exit_hrs=1,service_type="passenger")
    ctx=PassengerContext(resources=resources,routes={"T":[RouteLeg(resource_id="shared",duration_hrs=.2)]},
        reservations=[passenger],horizon_hrs=horizon,forecasts=forecasts or [],gaps=["test scenario"])
    train={"id":"T","origin":"A","destination":"B","ready_time_hrs":ready,"max_capacity_tons":100,"priority":1,"segment_id":"AB"}
    cargo={"id":"C","origin":"A","destination":"B","weight":50,"priority":1,"due_date_offset_hrs":8}
    segment={"id":"AB","traversing_time_hrs":.2,"safe_headway_hrs":.1,"distance_km":1,"speed_limit_kmh":50}
    return ctx,train,cargo,segment


def solver_plan(ctx,t,c,s):
    solver=FreightHeuristicSolverImproved([t],[c],[s],passenger_context=ctx,seed=1,max_iterations=2,population_size=6)
    result=solver.solve()
    return solver,plan_from_solver_result(result,[t],[c],[s])


def test_reservation_forecast_and_independent_verification():
    ctx,t,c,s=fixture()
    solver,p=solver_plan(ctx,t,c,s)
    assert p.resource_schedule['T'][0].enter_hrs==pytest.approx(1.1)
    assert check_plan(p).passed
    assert check_plan(p).recomputed_arrivals['T']==pytest.approx(1.3)
    assert not check_submitted(p)
    run=simulate_plan(p,loco='IDEAL')
    assert run.trains['T'].depart_hrs==pytest.approx(1.1)
    assert not verify_run(p,run)['conflicts']
    delayed=ctx.reservations[0].model_copy(update={'exit_hrs':1.5})
    p=p.model_copy(update={'passenger_actual':[delayed]})
    report=verify_run(p,run)
    assert report['conflicts'][0]['kind']=='FREIGHT_PASSENGER_CONFLICT'
    assert not report['included_movements_passed']
    f=Forecast(resource_id='shared',origin_hrs=0,horizon_hrs=4,expected_delay_hrs=.2,upper_delay_hrs=.4)
    buffered=ctx.model_copy(update={'forecasts':[f]})
    _,p2=solver_plan(buffered,t,c,s)
    assert p2.resource_schedule['T'][0].enter_hrs==pytest.approx(1.5)


def test_no_slot_does_not_ship_cargo_or_emit_movement():
    ctx,t,c,s=fixture(horizon=1)
    _,p=solver_plan(ctx,t,c,s)
    assert 'T' in p.unscheduled_trains
    assert p.allocation['C'] is None
    assert p.remaining_capacity['T']==100
    assert not p.resource_schedule
    assert not simulate_plan(p).trains
    assert check_plan(p).passed


def test_full_incremental_local_search_and_snapshot_isolation():
    ctx,t,c,s=fixture()
    second={**t,'id':'T2','segment_id':'OTHER'}
    ctx.routes['T2']=ctx.routes['T']
    solver=FreightHeuristicSolverImproved([t,second],[c],[s],passenger_context=ctx,seed=4,max_iterations=2,population_size=6)
    solution=solver.generate_initial_solution()
    before=solver.evaluate_schedule(solution)
    ctx.reservations.clear()  # caller mutations cannot alter the frozen solver snapshot
    assert solver.evaluate_schedule(solution)==before
    assert solver._evaluate_schedule_incremental(solution,1,{})==before
    result=solver.opt_local_search(solution)
    assert result['_fitness']==pytest.approx(solver.fitness_function(result,use_cache=False))


def test_opposing_junction_parallel_and_capacity_checks():
    r=[Resource(id='a',length_km=1,clearance_hrs=0,conflict_groups=['j']),
       Resource(id='b',length_km=1,clearance_hrs=0,conflict_groups=['j']),
       Resource(id='parallel',length_km=1,clearance_hrs=0)]
    a=Movement(train_id='A',resource_id='a',enter_hrs=0,exit_hrs=1)
    b=Movement(train_id='B',resource_id='a',enter_hrs=.5,exit_hrs=1.5,direction=-1)
    assert conflicts([a,b],r)
    assert conflicts([a,b.model_copy(update={'resource_id':'b'})],r)[0]['resource_id']=='j'
    assert not conflicts([a,b.model_copy(update={'resource_id':'parallel'})],r)
    assert not conflicts([a,b.model_copy(update={'enter_hrs':1,'exit_hrs':2})],r)


def test_holding_resource_is_reserved_and_validated():
    ctx,t,c,s=fixture()
    ctx.resources.extend([Resource(id='next',length_km=1,clearance_hrs=0),Resource(id='loop',length_km=1,kind='holding',clearance_hrs=0)])
    ctx.reservations=[Movement(train_id='P',resource_id='next',enter_hrs=0,exit_hrs=2,service_type='passenger')]
    ctx.routes['T']=[RouteLeg(resource_id='shared',duration_hrs=.2,holding_after='loop'),RouteLeg(resource_id='next',duration_hrs=.2)]
    _,p=solver_plan(ctx,t,c,s)
    assert [m.resource_id for m in p.resource_schedule['T']]==['shared','loop','next']
    assert not check_submitted(p)
    replay=verify_run(p,simulate_plan(p,loco='IDEAL'))
    assert not replay['conflicts']
    assert any(m['resource_id']=='loop' for m in replay['freight_actual'])
    p.resource_schedule['T'][1].resource_id='shared'
    assert check_submitted(p)


def test_invalid_times_resources_and_future_forecasts_rejected():
    with pytest.raises(ValidationError): Movement(train_id='x',resource_id='a',enter_hrs=1,exit_hrs=0)
    with pytest.raises(ValidationError): Movement(train_id='x',resource_id='a',enter_hrs=0,exit_hrs=float('nan'))
    ctx,*_=fixture()
    with pytest.raises(ValidationError): PassengerContext.model_validate({**ctx.model_dump(),'epoch':'2023-07-17T00:00:00'})
    with pytest.raises(ValidationError): PassengerContext.model_validate({**ctx.model_dump(),'forecasts':[dict(resource_id='shared',origin_hrs=1,horizon_hrs=1,expected_delay_hrs=0,upper_delay_hrs=0)]})


def test_histories_do_not_reveal_future_outcomes_and_midnight():
    base=[Movement(train_id='P',resource_id='a',enter_hrs=-.5,exit_hrs=.25,service_type='passenger')]
    one=[base[0].model_copy(update={'exit_hrs':1})]
    two=[base[0].model_copy(update={'exit_hrs':2})]
    x=history(base,one,['a']);y=history(base,two,['a'])
    np.testing.assert_array_equal(x[:4],y[:4])
    assert x[4,0,0]==pytest.approx(45)
    assert y[4,0,0]==0


def test_real_network_and_published_import_are_provenanced():
    from Module3.passenger.network import build_network,freight_routes
    from Module3.passenger.timetable import load_movements,DATA
    network=build_network();raw=json.loads((DATA/'timetable.json').read_text())
    assert len(raw['services'])>500 and raw['skipped_cells']
    assert raw['effective_from']=='2023-07-14'
    movements,manifest,gaps=load_movements(network)
    assert movements and manifest['mapped_services'] and gaps
    routes=[]
    for i,key in enumerate(network[0]['corridors']):
        a,b=key.split('->');routes.append({'id':str(i),'origin':a,'destination':b})
    mapped=freight_routes(routes,network)
    assert all(mapped.values())
    assert set(x.resource_id for x in mapped['0'])&set(x.resource_id for x in mapped['1'])


def test_checkpoint_reload_and_future_history_ignored():
    from Module3.passenger.stgnn import predict
    from Module3.passenger.network import build_network
    resources=build_network()[3]
    obs=np.zeros((97,len(resources),4),dtype=np.float32)
    a,version=predict(obs,resources,2)
    obs[9:,:,0]=99999
    b,_=predict(obs,resources,2)
    assert a==b and version
    assert all(f.upper_delay_hrs>=f.expected_delay_hrs>=0 for f in a)


def test_api_replay_labels_demo_and_never_repairs_passenger_conflicts():
    from fastapi.testclient import TestClient
    from Module4.api import app
    ctx,t,c,s=fixture()
    _,plan=solver_plan(ctx,t,c,s)
    plan.passenger_actual=[ctx.reservations[0].model_copy(update={'exit_hrs':1.5})]
    client=TestClient(app)
    response=client.post('/api/v1/sim/plan',json={
        'plan':plan.model_dump(),'simulate_yard':False,'mitigated':True,'dt_sample_s':300})
    assert response.status_code==200, response.text
    payload=response.json()
    assert payload['verdict']=='REJECT'
    assert not payload['mitigated']
    assert payload['passenger']['coverage_status']=='incomplete'
    assert payload['passenger']['conflicts']
    assert any(trip.get('service_type')=='passenger' for trip in payload['trips'])
    assert client.get('/api/v1/sim/runs/'+payload['run_id']).json()==payload
    context=client.get('/api/v1/sim/runs/'+payload['run_id']+'/context').json()
    assert context['passenger']['coverage_status']=='incomplete'
