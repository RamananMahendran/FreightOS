"""Evidence checks for the unshifted live-database corridor workflow."""
import json
from datetime import date
import pytest
from Module3.passenger.corridor import mainline,load_timetable,movements_for_day,DIRECTORY
from Module4.adapters import load_plan
from Module4.resource_validation import conflicts,verify_run
from Module4.cosim import simulate_plan


def test_database_track_identity_and_no_siding_shortcut():
    resource,audit=mainline()
    assert audit['fallback_used'] is False
    assert 10<resource.length_km<11
    assert len(audit['track_edge_ids'])==41
    assert all(s.startswith('OSM_WAY_24161894_') for s in audit['track_segment_ids'])
    assert max(audit['station_projection_km'].values())<.05


def test_exact_published_endpoints_calendars_and_unresolved_inventory():
    timetable=load_timetable()
    assert len(timetable['services'])==38
    assert all(row['endpoint_times_agree'] for row in timetable['endpoint_cross_checks'])
    assert '06902' in timetable['unresolved_inventory_services']
    express=next(s for s in timetable['nonstop_envelopes'] if s['train_id']=='22101')
    assert express['origin_weekdays']==[2] and express['passage_day_offset']==1 and express['weekdays']==[3]
    known=movements_for_day(timetable,date(2026,12,21),False)
    assert len(known)==22
    train=next(m for m in known if m.train_id=='P_40701')
    assert train.enter_hrs==pytest.approx(7+34/60)
    assert train.exit_hrs==pytest.approx(7+43/60)


def test_contradictory_timetable_is_reported_without_repair():
    resource,_=mainline()
    original=movements_for_day(load_timetable(),date(2026,12,21),False)
    before=[m.model_dump() for m in original]
    found=conflicts(original,[resource.model_copy(update={'clearance_hrs':0})])
    assert any(set(c['trains'])=={'P_40701','P_40802'} for c in found)
    assert before==[m.model_dump() for m in original]
    plan=load_plan(DIRECTORY/'unshifted_plan.json')
    report=verify_run(plan,simulate_plan(plan))
    assert report['submitted_errors'] and not report['included_movements_passed']
    assert not [c for c in report['conflicts'] if c['kind']=='FREIGHT_PASSENGER_CONFLICT']


def test_unshifted_plan_api_rejects_and_preserves_provenance():
    from fastapi.testclient import TestClient
    from Module4.api import app
    plan=load_plan(DIRECTORY/'unshifted_plan.json')
    result=TestClient(app).post('/api/v1/sim/plan',json={'plan':plan.model_dump(),'simulate_yard':False,'dt_sample_s':300})
    assert result.status_code==200,result.text
    payload=result.json()
    assert payload['verdict']=='REJECT'
    assert payload['passenger']['provenance']['fallback_used'] is False
    assert payload['passenger']['provenance']['passenger_times_shifted'] is False
    assert payload['passenger']['submitted_errors']
