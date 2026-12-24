import json
from datetime import date
import numpy as np
import pytest
from Module3.passenger.contracts import Movement
from Module3.passenger.synthetic_corridor import (OUTPUT,spatial_network,generate_timetable,realize,observed_features,fingerprint)
from Module3.passenger.synthetic_training import predict
from Module3.passenger.corridor import DIRECTORY,digest
from Module4.resource_validation import conflicts


def test_generator_is_bounded_reproducible_and_preserves_published_audit():
    before={str(p):digest(p) for p in DIRECTORY.rglob('*') if p.is_file()}
    resources,_,_=spatial_network()
    generated=generate_timetable(1000,0,resources)
    assert generated==generate_timetable(1000,0,resources)
    rows=[Movement.model_validate(m) for m in generated['movements']]
    assert not conflicts(rows,resources)
    assert all(5<=r['generated_departure_hrs']<r['generated_arrival_hrs']<=23 for r in generated['records'])
    assert all(r['adjustment_from_request_minutes']<=30 for r in generated['records'])
    assert before=={str(p):digest(p) for p in DIRECTORY.rglob('*') if p.is_file()}
    restricted=generate_timetable(1000,0,resources,service_window=(5,5.1))
    assert restricted['deferred_services'] and not restricted['records']


def test_cells_do_not_add_parallel_capacity_and_realizations_are_exogenous():
    resources,_,_=spatial_network()
    a=Movement(train_id='F1',resource_id=resources[0].id,enter_hrs=1,exit_hrs=2)
    b=Movement(train_id='F2',resource_id=resources[2].id,enter_hrs=1.5,exit_hrs=2.5,direction=-1)
    assert conflicts([a,b],resources)
    timetable=generate_timetable(1000,0,resources)
    actual,meta=realize(timetable,2000,resources)
    assert actual==realize(timetable,2000,resources)[0]
    assert not conflicts(actual,resources)


def test_features_and_checkpoint_inference_ignore_future_outcomes():
    resources,_,_=spatial_network()
    day=json.loads((OUTPUT/'scenarios.json').read_text())[48]
    planned=[Movement.model_validate(m) for m in day['timetable']['movements']]
    actual=[Movement.model_validate(m) for m in day['actual']]
    changed=[m.model_copy(update={'exit_hrs':m.exit_hrs+100}) if m.exit_hrs>8 else m for m in actual]
    np.testing.assert_array_equal(observed_features(planned,actual,resources,8),observed_features(planned,changed,resources,8))
    assert predict(planned,actual,resources,8)==predict(planned,changed,resources,8)
    wrong=[r.model_copy(deep=True) for r in resources];wrong[0].length_km+=.1
    with pytest.raises(ValueError,match='network mismatch'):predict(planned,actual,wrong,8)


def test_split_isolation_and_benchmark_integrity():
    training=json.loads((OUTPUT/'training_report.json').read_text())
    splits=list(training['splits'].values())
    assert sum(map(len,splits))==len(set(i for split in splits for i in split))==72
    evaluation=json.loads((OUTPUT/'evaluation_report.json').read_text())
    assert evaluation['published_audit_unchanged'] and evaluation['saved_plan_replay_equal']
    rows=evaluation['runs'];assert len(rows)==96
    assert all(r['passenger_snapshot_identical'] and r['passenger_input_conflicts']==0 and r['submitted_errors']==0 for r in rows)
    for scenario in range(48,72):
        paired=[r for r in rows if r['scenario_id']==scenario]
        assert {r['mode'] for r in paired}=={'timetable','stgnn'}
        assert {r['ga_seed'] for r in paired}=={73,97}
        assert len({r['iterations'] for r in paired})==1


def test_synthetic_replay_remains_unverified_in_api():
    from fastapi.testclient import TestClient
    from Module4.api import app
    plan=json.loads((OUTPUT/'example_stgnn_plan.json').read_text())
    response=TestClient(app).post('/api/v1/sim/plan',json={'plan':plan,'simulate_yard':False,'dt_sample_s':300})
    assert response.status_code==200,response.text
    payload=response.json()
    assert payload['verdict'] in ('DEGRADED','REJECT')
    assert payload['passenger']['coverage_status']=='incomplete'
    assert payload['passenger']['provenance']['scenario_type']=='synthetic_wj_palr_benchmark'
